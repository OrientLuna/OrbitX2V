"""Dual-mode Stage-1 text/vision encoder for MiniMini-H3 (`fidelity_32b` & `lightweight_plato`)."""

from __future__ import annotations

import gc
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import torch
import torch.nn.functional as F

from ..encoder_runtime import (
    EncoderQuantMode,
    QuantBackendStatus,
    TightVramEncoderStreamer,
    build_bnb_nf4_kwargs,
    quantize_module_int8_weight_only,
    resolve_encoder_quant_mode,
)
from ..plugins.hardware_probe import HardwareSnapshot, probe_hardware
from ..runtime_primitives import (
    AdmissionDecision,
    OrbitBudgetExceededError,
    StageFootprint,
    WorkloadBudgetContract,
    evaluate_pipeline_admission,
)

logger = logging.getLogger(__name__)

TextEncoderMode = Literal["fidelity_32b", "lightweight_plato"]

MINIMAX_EXTRA_TOKENS: dict[str, int] = {
    "<d>": 151669,
    "</d>": 151670,
    "<|cutoff|>": 151671,
    "<|lyrics_start|>": 151672,
    "<|lyrics_end|>": 151673,
    "<|caption_start|>": 151674,
    "<|caption_end|>": 151675,
}
VISION_START_TOKEN_ID = 151652
VISION_END_TOKEN_ID = 151653
H3_TEXT_DIM = 5120


@dataclass(frozen=True)
class Stage1EncodeConfig:
    """Configuration & policy contract for Stage-1 MiniMax-H3 prompt/vision encoding."""

    mode: TextEncoderMode = "fidelity_32b"
    preserve_fidelity: bool = True
    clip_path: str | Path | None = None
    donor_model_path: str | Path | None = None
    projection_path: str | Path | None = None
    mlp_act: Literal["gelu", "silu", "relu"] = "gelu"
    weight_quant: EncoderQuantMode = "auto"
    tap_layer: int | None = None
    replace_sink_token0: bool = True
    strength: float = 1.0
    vram_budget_gib: float = 16.0
    ram_budget_gib: float | None = None
    device: str | torch.device = "cuda:0"


@dataclass(frozen=True)
class LoadedProjection:
    """Validated projection artifact mapping donor hidden states into H3 5120-d space."""

    kind: Literal["platos_key", "clip_proj_ridge", "clip_proj_mlp"]
    path: Path
    d_in: int
    d_out: int
    tap_layer: int
    tensors: dict[str, torch.Tensor]
    metadata: dict[str, str]
    vision_kind: Literal["none", "clip_proj_ridge", "clip_proj_mlp", "platos_key_ridge"] = "none"
    tap_layers: tuple[int, ...] = ()

    @property
    def has_vision_head(self) -> bool:
        return self.vision_kind != "none"

    @property
    def has_donor_lora(self) -> bool:
        return any(k.startswith(("te_lora.", "vis_lora.")) for k in self.tensors)


def _parse_int_meta(raw: str | None) -> int | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _parse_int_tuple_meta(raw: str | None) -> tuple[int, ...]:
    if raw is None:
        return ()
    s = str(raw).strip()
    if not s:
        return ()
    if s.startswith("[") and s.endswith("]"):
        import json

        try:
            vals = json.loads(s)
            if isinstance(vals, list):
                return tuple(int(v) for v in vals)
        except Exception:
            return ()
    parts = [p.strip() for p in s.split(",") if p.strip()]
    out: list[int] = []
    for part in parts:
        parsed = _parse_int_meta(part)
        if parsed is None:
            return ()
        out.append(parsed)
    return tuple(out)


@dataclass(frozen=True)
class Stage1EncodeMetrics:
    """Telemetry captured for a Stage-1 dual-mode encode invocation."""

    mode: TextEncoderMode
    preserve_fidelity: bool
    latency_s: float
    peak_vram_gib: float
    rss_gib: float
    output_shape: tuple[int, ...]
    tap_layer: int | None = None
    projection_kind: str | None = None
    quant_bits: int | None = None
    weight_quant: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_projection_artifact(path: str | Path) -> LoadedProjection:
    """Load and validate a single-head or dual-head (text + vision) projection checkpoint."""
    from safetensors import safe_open

    in_path = Path(path).resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Projection artifact not found: {in_path}")

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(in_path), framework="pt", device="cpu") as sf:
        meta = {str(k): str(v) for k, v in (sf.metadata() or {}).items()}
        for k in sf.keys():
            t = sf.get_tensor(k)
            if not torch.all(torch.isfinite(t.float())):
                raise ValueError(f"Projection tensor '{k}' in {in_path} contains NaN/Inf.")
            tensors[k] = t

    keys = set(tensors.keys())
    if {"R", "scale", "donor_mean", "target_mean"}.issubset(keys):
        kind: Literal["platos_key", "clip_proj_ridge", "clip_proj_mlp"] = "platos_key"
        d_in = int(tensors["R"].shape[0])
        d_out = int(tensors["R"].shape[1])
    elif {"mlp.0.weight", "mlp.2.weight", "mean_in", "std_in", "mean_out", "std_out"}.issubset(keys):
        kind = "clip_proj_mlp"
        d_in = int(tensors["mlp.0.weight"].shape[1])
        d_out = int(tensors["mlp.2.weight"].shape[0])
    elif {"W", "mean_in", "std_in", "mean_out", "std_out"}.issubset(keys):
        kind = "clip_proj_ridge"
        d_in = int(tensors["W"].shape[0])
        d_out = int(tensors["W"].shape[1])
    else:
        raise ValueError(f"Unrecognized projection tensor schema in {in_path}: keys={sorted(keys)}")

    if d_out != H3_TEXT_DIM:
        raise ValueError(f"Projection output dim {d_out} != required H3 text dim {H3_TEXT_DIM} ({in_path})")

    if "std_in" in tensors and torch.any(tensors["std_in"].abs() < 1e-12):
        raise ValueError(f"Projection 'std_in' contains near-zero values in {in_path}")

    vision_kind: Literal["none", "clip_proj_ridge", "clip_proj_mlp", "platos_key_ridge"] = "none"
    if {"vision_mlp.0.weight", "vision_mlp.2.weight"}.issubset(keys):
        vision_kind = "clip_proj_mlp"
        vd_in = int(tensors["vision_mlp.0.weight"].shape[1])
        vd_out = int(tensors["vision_mlp.2.weight"].shape[0])
    elif "vision_W" in keys:
        vision_kind = "clip_proj_ridge"
        vd_in = int(tensors["vision_W"].shape[0])
        vd_out = int(tensors["vision_W"].shape[1])
    elif {"vision_R", "vision_donor_mean", "vision_target_mean"}.issubset(keys):
        vision_kind = "platos_key_ridge"
        vd_in = int(tensors["vision_R"].shape[0])
        vd_out = int(tensors["vision_R"].shape[1])
    else:
        vd_in, vd_out = d_in, d_out

    if vision_kind != "none":
        if vd_in != d_in or vd_out != H3_TEXT_DIM:
            raise ValueError(
                f"Vision head shape mismatch ({vd_in}->{vd_out}) vs expected ({d_in}->{H3_TEXT_DIM}) in {in_path}"
            )
        if "vision_std_in" in tensors and torch.any(tensors["vision_std_in"].abs() < 1e-12):
            raise ValueError(f"Projection 'vision_std_in' contains near-zero values in {in_path}")

    tap_layers = _parse_int_tuple_meta(meta.get("donor_layers") or meta.get("tap_layers"))
    tap: int | None = None
    for key in ("tap", "tap_layer", "donor_layer"):
        tap = _parse_int_meta(meta.get(key))
        if tap is not None:
            break
    if tap is None:
        tap = tap_layers[-1] if tap_layers else 24
    return LoadedProjection(
        kind=kind,
        path=in_path,
        d_in=d_in,
        d_out=d_out,
        tap_layer=tap,
        tensors=tensors,
        metadata=meta,
        vision_kind=vision_kind,
        tap_layers=tap_layers,
    )


def _apply_clip_proj_head(
    x: torch.Tensor,
    *,
    prefix: str,
    head_kind: Literal["clip_proj_ridge", "clip_proj_mlp"],
    ts: dict[str, torch.Tensor],
    mlp_act: Literal["gelu", "silu", "relu"],
    strength: float,
) -> torch.Tensor:
    mean_in = ts.get(f"{prefix}mean_in", ts["mean_in"])
    std_in = ts.get(f"{prefix}std_in", ts["std_in"]).clamp_min(1e-6)
    mean_out = ts.get(f"{prefix}mean_out", ts["mean_out"])
    std_out = ts.get(f"{prefix}std_out", ts["std_out"])
    x_norm = (x - mean_in) / std_in
    if head_kind == "clip_proj_ridge":
        y = x_norm @ ts[f"{prefix}W"]
    else:
        h = F.linear(x_norm, ts[f"{prefix}mlp.0.weight"], ts.get(f"{prefix}mlp.0.bias"))
        if mlp_act == "silu":
            h = F.silu(h)
        elif mlp_act == "relu":
            h = F.relu(h)
        else:
            h = F.gelu(h)
        y = F.linear(h, ts[f"{prefix}mlp.2.weight"], ts.get(f"{prefix}mlp.2.bias"))
    mapped = mean_out + y * std_out
    if float(strength) != 1.0:
        mapped = mean_out + float(strength) * (mapped - mean_out)
    return mapped


def project_donor_hidden_states(
    donor_hidden: torch.Tensor,
    proj: LoadedProjection,
    *,
    mlp_act: Literal["gelu", "silu", "relu"] = "gelu",
    replace_sink_token0: bool = True,
    strength: float = 1.0,
    token_tags: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project donor hidden states `[..., d_in]` -> `[..., 5120]`, routing vision tokens if present."""
    if donor_hidden.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D donor hidden states, got shape {tuple(donor_hidden.shape)}")
    if int(donor_hidden.shape[-1]) != proj.d_in:
        raise ValueError(
            f"Donor hidden dim {int(donor_hidden.shape[-1])} != projection d_in={proj.d_in} ({proj.path.name})"
        )
    if not torch.all(torch.isfinite(donor_hidden)):
        raise ValueError("Donor hidden states contain NaN/Inf prior to projection.")

    dev = donor_hidden.device
    x = donor_hidden.float()
    ts = {
        k: v.to(device=dev, dtype=torch.float32)
        for k, v in proj.tensors.items()
        if not k.startswith(("te_lora.", "vis_lora."))
    }

    if proj.kind == "platos_key":
        mapped = ((x - ts["donor_mean"]) @ ts["R"]) * ts["scale"].reshape(1) + ts["target_mean"]
        if float(strength) != 1.0:
            mapped = ts["target_mean"] + float(strength) * (mapped - ts["target_mean"])
    else:
        mapped = _apply_clip_proj_head(
            x,
            prefix="",
            head_kind=proj.kind,
            ts=ts,
            mlp_act=mlp_act,
            strength=strength,
        )

    vis_mask: torch.Tensor | None = None
    first_is_vision = False
    if token_tags is not None and mapped.shape[-2] > 0:
        tags = token_tags.to(device=dev)
        if mapped.ndim == 2:
            tags_aligned = tags.reshape(-1)[: mapped.shape[0]]
            vis_mask = tags_aligned == 0
            first_is_vision = bool(vis_mask[0].item())
            vis_mask = vis_mask.unsqueeze(-1)
        else:
            tags_2d = tags.unsqueeze(0) if tags.ndim == 1 else tags
            if tags_2d.shape[0] == 1 and mapped.shape[0] > 1:
                tags_2d = tags_2d.expand(mapped.shape[0], -1)
            tags_2d = tags_2d[:, : mapped.shape[1]]
            vis_mask = tags_2d == 0
            first_is_vision = bool(vis_mask[:, 0].any().item())
            vis_mask = vis_mask.unsqueeze(-1)

    if proj.has_vision_head and vis_mask is not None and bool(vis_mask.any().item()):
        if proj.vision_kind == "platos_key_ridge":
            v_scale = ts["vision_scale"].reshape(1) if "vision_scale" in ts else ts["scale"].reshape(1)
            vis_mapped = ((x - ts["vision_donor_mean"]) @ ts["vision_R"]) * v_scale + ts["vision_target_mean"]
            if float(strength) != 1.0:
                vis_mapped = ts["vision_target_mean"] + float(strength) * (vis_mapped - ts["vision_target_mean"])
        else:
            vis_mapped = _apply_clip_proj_head(
                x,
                prefix="vision_",
                head_kind=proj.vision_kind,  # type: ignore[arg-type]
                ts=ts,
                mlp_act=mlp_act,
                strength=strength,
            )
        mapped = torch.where(vis_mask, vis_mapped, mapped)

    if replace_sink_token0 and "sink_out" in ts and mapped.shape[-2] > 0 and not first_is_vision:
        sink = ts["sink_out"]
        if mapped.ndim == 2:
            mapped[0] = sink
        else:
            mapped[:, 0, :] = sink.unsqueeze(0)

    if int(mapped.shape[-1]) != H3_TEXT_DIM or not torch.all(torch.isfinite(mapped)):
        raise ValueError("Projected Stage-1 embedding failed finite/shape validation.")
    return mapped.to(dtype=torch.bfloat16)


def evaluate_modality_alignment(
    pred_5120: torch.Tensor,
    ref_5120: torch.Tensor,
    token_tags: torch.Tensor,
) -> dict[str, float | int]:
    """Compute separate cosine alignment metrics for vision tokens (`tag==0`) and text tokens (`tag==1`)."""
    p = pred_5120.detach().float().reshape(-1, H3_TEXT_DIM)
    r = ref_5120.detach().float().reshape(-1, H3_TEXT_DIM)
    tags = token_tags.detach().reshape(-1).to(device=p.device)
    n = min(p.shape[0], r.shape[0], tags.shape[0])
    p, r, tags = p[:n], r[:n], tags[:n]

    cos_all = F.cosine_similarity(p, r, dim=-1)
    vis_mask = tags == 0
    txt_mask = tags == 1

    out: dict[str, float | int] = {
        "total_tokens": int(n),
        "vision_tokens": int(vis_mask.sum().item()),
        "text_tokens": int(txt_mask.sum().item()),
        "cos_all_mean": round(float(cos_all.mean().item()), 4) if n > 0 else 0.0,
        "cos_vision_mean": round(float(cos_all[vis_mask].mean().item()), 4) if bool(vis_mask.any()) else 0.0,
        "cos_text_mean": round(float(cos_all[txt_mask].mean().item()), 4) if bool(txt_mask.any()) else 0.0,
    }
    if n > 1 and bool(txt_mask[1:].any()):
        out["cos_text_tail_mean"] = round(float(cos_all[1:][txt_mask[1:]].mean().item()), 4)
    return out


def fit_vision_ridge_projector(
    donor_vision_h: torch.Tensor,
    target_vision_h: torch.Tensor,
    *,
    reg_lambda: float = 1e-2,
) -> dict[str, torch.Tensor]:
    """Fit a regularized Ridge projection `(mean_in/std_in/W/mean_out/std_out)` on `tag==0` tokens."""
    x = donor_vision_h.detach().float().reshape(-1, donor_vision_h.shape[-1])
    y = target_vision_h.detach().float().reshape(-1, H3_TEXT_DIM)
    if x.shape[0] != y.shape[0] or x.shape[0] == 0:
        raise ValueError(f"Mismatched or empty samples for vision Ridge fit: {tuple(x.shape)} vs {tuple(y.shape)}")

    mean_in = x.mean(dim=0)
    std_in = x.std(dim=0, unbiased=False).clamp_min(1e-5)
    mean_out = y.mean(dim=0)
    std_out = y.std(dim=0, unbiased=False).clamp_min(1e-5)

    xn = (x - mean_in) / std_in
    yn = (y - mean_out) / std_out
    gram = xn.t() @ xn + float(reg_lambda) * torch.eye(xn.shape[1], dtype=torch.float32, device=x.device)
    rhs = xn.t() @ yn
    w = torch.linalg.solve(gram, rhs)

    return {
        "vision_W": w.to(dtype=torch.float16).cpu(),
        "vision_mean_in": mean_in.to(dtype=torch.float16).cpu(),
        "vision_std_in": std_in.to(dtype=torch.float16).cpu(),
        "vision_mean_out": mean_out.to(dtype=torch.float16).cpu(),
        "vision_std_out": std_out.to(dtype=torch.float16).cpu(),
    }


def save_dual_head_projection_artifact(
    base_projection_path: str | Path,
    vision_tensors: dict[str, torch.Tensor],
    output_path: str | Path,
    *,
    extra_metadata: dict[str, str] | None = None,
) -> Path:
    """Merge an existing text projection checkpoint with trained `vision_*` head weights cleanly."""
    from safetensors.torch import save_file

    base = load_projection_artifact(base_projection_path)
    merged: dict[str, torch.Tensor] = {k: v.detach().cpu().contiguous() for k, v in base.tensors.items()}
    for k, v in vision_tensors.items():
        key = k if k.startswith("vision_") else f"vision_{k}"
        merged[key] = v.detach().cpu().contiguous()

    meta = dict(base.metadata)
    if extra_metadata:
        meta.update({str(k): str(v) for k, v in extra_metadata.items()})
    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(out_p), metadata=meta)
    load_projection_artifact(out_p)
    return out_p


def _stage1_footprint_for_config(cfg: Stage1EncodeConfig) -> StageFootprint:
    if cfg.mode == "fidelity_32b":
        # ComfyUI lowvram streaming keeps active shard + KV workspace inside ~4.5-6.0 GiB VRAM
        w_gib = 15.0
        if cfg.clip_path is not None and Path(cfg.clip_path).is_file():
            w_gib = max(1.0, Path(cfg.clip_path).stat().st_size / (1024.0**3))
        return StageFootprint(
            name="stage1_fidelity_32b",
            weights_gib=round(w_gib, 3),
            activations_gib=0.9,
            scratch_gib=0.4,
            min_resident_vram_gib=5.5,
            streamable=True,
            supports_tier3_disk=False,
        )
    # lightweight_plato (e.g. Qwen3-VL-8B truncated to tap=24 streamed/4bit): fits inside ~4.2-6.5 GiB
    return StageFootprint(
        name="stage1_lightweight_plato",
        weights_gib=6.0,
        activations_gib=0.8,
        scratch_gib=0.3,
        min_resident_vram_gib=4.2,
        streamable=True,
        supports_tier3_disk=False,
    )


def enforce_stage1_mode_policy(
    cfg: Stage1EncodeConfig,
    hw: HardwareSnapshot | None = None,
    *,
    contract: WorkloadBudgetContract | None = None,
) -> AdmissionDecision:
    """Admit Stage-1 config cleanly; NEVER silently downgrade `fidelity_32b` when `preserve_fidelity=True`."""
    hw_snap = hw if hw is not None else probe_hardware()
    eff_contract = contract if contract is not None else WorkloadBudgetContract(
        vram_budget_gib=cfg.vram_budget_gib,
        ram_budget_gib=cfg.ram_budget_gib,
        allow_tier3_disk=False,
        preserve_fidelity=cfg.preserve_fidelity,
        stage_isolated=True,
    )
    footprint = _stage1_footprint_for_config(cfg)
    dec = evaluate_pipeline_admission(hw_snap, [footprint], eff_contract, fail_fast=False)
    if not dec.feasible:
        if cfg.mode == "fidelity_32b" and cfg.preserve_fidelity:
            raise OrbitBudgetExceededError(
                dec,
                "fidelity_32b Stage-1 text encoding failed budget admission with preserve_fidelity=True; "
                "refusing silent downgrade to lightweight_plato. Explicitly pass "
                "text_encoder_mode='lightweight_plato' and preserve_fidelity=False to opt into lightweight donor projection.",
            )
        raise OrbitBudgetExceededError(dec)
    return dec


def recommend_stage1_encoder(hw: HardwareSnapshot | None = None) -> dict[str, Any]:
    """Recommend Stage-1 MiniMax-H3 encoder mode for detected VRAM/UMA hardware."""
    hw_snap = hw if hw is not None else probe_hardware(measure_bandwidth=False)
    is_uma = getattr(hw_snap, "topology_kind", "") == "single_uma" or any(
        bool(getattr(d, "is_unified_memory", False)) for d in getattr(hw_snap, "devices", ())
    )
    devs = getattr(hw_snap, "devices", ()) or ()
    max_vram_gib = max((float(d.vram_total_gib) for d in devs), default=0.0)
    avail_ram_gib = float(getattr(getattr(hw_snap, "host", None), "effective_available_gib", 0.0) or 0.0)

    if not is_uma and 0.0 < max_vram_gib <= 12.5:
        return {
            "recommended_mode": "lightweight_plato",
            "preserve_fidelity": False,
            "recommended_encoder": (
                "Plato's Key (Qwen3.5-9B + pk_lora_vision INT8 streaming, 8.55-8.90 GiB; "
                "or Qwen3.5-2B BF16, 3.53-4.18 GiB)"
            ),
            "comfyui_workflow": "example_workflows/ui/minimini_h3_platos_key_qwen35_9b_12g.json",
            "max_vram_gib": round(max_vram_gib, 2),
            "available_ram_gib": round(avail_ram_gib, 2),
            "reason": (
                "Qwen3-VL-32B NVFP4-AWQ (~14.61 GiB) exceeds <=12 GB discrete VRAM. "
                "In ComfyUI `OrbitX2VLoadTextEncoder`, set mode='lightweight_plato' and preserve_fidelity=False "
                "(leaving donor_model_path/projection_path blank for auto-discovery under ComfyUI/models/text_encoders/), "
                "or drag `minimini_h3_platos_key_qwen35_9b_12g.json` directly into ComfyUI. "
                "/ <=12 GB 独显无法装入 14.6 GiB 32B 编码器，请在 OrbitX2VLoadTextEncoder 将 mode 设为 lightweight_plato "
                "且 preserve_fidelity=False（路径留空可自动扫描），或直接拖入 minimini_h3_platos_key_qwen35_9b_12g.json。"
            ),
        }

    return {
        "recommended_mode": "fidelity_32b",
        "preserve_fidelity": True,
        "recommended_encoder": "Qwen3-VL-32B NVFP4-AWQ (unload_after_encode='auto')",
        "comfyui_workflow": "example_workflows/ui/minimini_h3_fl2va_16g.json",
        "max_vram_gib": round(max_vram_gib, 2),
        "available_ram_gib": round(avail_ram_gib, 2),
        "reason": (
            "16 GB+ / UMA hardware supports full-fidelity Qwen3-VL-32B Stage-1 encoding with "
            "automatic Stage-2 anti-overlap admission. "
            "/ 16 GB+ 或 UMA 环境可直接运行保真 32B 编码器并由 Stage-2 动态准入防重叠。"
        ),
    }


def format_untemplated_h3_prompt(prompt: str, *, num_images: int = 0) -> str:
    """Format MiniMax-H3 prompt without chat template, splicing `<Picture i>: ` placeholders."""
    if num_images <= 0:
        return str(prompt)
    prefix = "".join(f"<Picture {i + 1}>: <|vision_start|><|image_pad|><|vision_end|>" for i in range(num_images))
    return f"{prefix}{prompt}"


def compute_h3_token_tags(
    input_ids: torch.Tensor,
    *,
    vision_start_id: int = VISION_START_TOKEN_ID,
    vision_end_id: int = VISION_END_TOKEN_ID,
) -> torch.Tensor:
    """Produce MiniMax-H3 `minimax_token_tags` (0 inside vision spans including markers, 1 elsewhere)."""
    ids = input_ids.detach().cpu()
    if ids.ndim == 2:
        ids_1d = ids[0]
    else:
        ids_1d = ids.reshape(-1)
    tags = torch.ones_like(ids_1d, dtype=torch.long)
    in_vision = False
    for idx, tok in enumerate(ids_1d.tolist()):
        if tok == int(vision_start_id):
            in_vision = True
            tags[idx] = 0
        elif tok == int(vision_end_id):
            tags[idx] = 0
            in_vision = False
        elif in_vision:
            tags[idx] = 0
    return tags


def _resolve_donor_submodule(roots: Sequence[Any], rel_path: str) -> torch.nn.Module | None:
    parts = rel_path.split(".")
    for root in roots:
        if root is None:
            continue
        cur: Any = root
        ok = True
        for p in parts:
            if cur is None:
                ok = False
                break
            if p.isdigit() and hasattr(cur, "__getitem__"):
                try:
                    cur = cur[int(p)]
                    continue
                except Exception:
                    pass
            if hasattr(cur, p):
                cur = getattr(cur, p)
            else:
                ok = False
                break
        if ok and isinstance(cur, torch.nn.Module):
            return cur
    return None


def apply_platos_key_donor_lora(model: torch.nn.Module, proj: LoadedProjection) -> dict[str, int]:
    """Merge ``te_lora.*`` and ``vis_lora.*`` weights bundled in a Plato's Key artifact into a donor model."""
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for key, tensor in proj.tensors.items():
        if key.startswith("te_lora."):
            kind, rest = "te", key[len("te_lora.") :]
        elif key.startswith("vis_lora."):
            kind, rest = "vis", key[len("vis_lora.") :]
        else:
            continue
        for suf, role in (
            (".lora_A.weight", "A"),
            (".lora_B.weight", "B"),
            (".lora_A", "A"),
            (".lora_B", "B"),
            (".alpha", "alpha"),
        ):
            if rest.endswith(suf):
                grouped.setdefault((kind, rest[: -len(suf)]), {})[role] = tensor
                break

    if not grouped:
        return {"te_merged": 0, "vis_merged": 0, "unmatched": 0}

    inner = getattr(model, "model", model)
    lm = getattr(inner, "language_model", inner)
    te_roots = (lm, inner, model)
    vis_roots = (inner, model)

    te_alpha = float(proj.metadata.get("lora_alpha", 0) or 0)
    vis_alpha = float(proj.metadata.get("vis_lora_alpha", 0) or 0)
    te_merged = 0
    vis_merged = 0
    unmatched = 0

    with torch.no_grad():
        for (kind, sub_path), pair in grouped.items():
            a = pair.get("A")
            b = pair.get("B")
            if a is None or b is None:
                unmatched += 1
                continue
            mod = _resolve_donor_submodule(te_roots if kind == "te" else vis_roots, sub_path)
            w = getattr(mod, "weight", None) if mod is not None else None
            if not torch.is_tensor(w) or w.ndim != 2:
                unmatched += 1
                continue
            rank = max(int(a.shape[0]), 1)
            if "alpha" in pair:
                scale = float(pair["alpha"].item()) / float(rank)
            elif kind == "te" and te_alpha > 0:
                scale = te_alpha / float(rank)
            elif kind == "vis" and vis_alpha > 0:
                scale = vis_alpha / float(rank)
            else:
                scale = 1.0
            if int(b.shape[0]) != int(w.shape[0]) or int(a.shape[1]) != int(w.shape[1]):
                unmatched += 1
                continue
            delta = (b.to(device=w.device, dtype=torch.float32) @ a.to(device=w.device, dtype=torch.float32)) * scale
            w.data.add_(delta.to(device=w.device, dtype=w.dtype))
            if kind == "te":
                te_merged += 1
            else:
                vis_merged += 1

    return {"te_merged": te_merged, "vis_merged": vis_merged, "unmatched": unmatched}


def _compute_stream_keep_layers(vram_budget_gib: float, num_layers: int) -> int:
    """Compute resident BF16 Qwen3-VL decoder layer count that fits inside `vram_budget_gib`."""
    # Reserve ~3.6 GiB for embed_tokens (~1.16G), temporary visual encoder (~0.6G), activations, and CUDA overhead.
    # Each 8B Qwen3VLDecoderLayer in bf16 is ~0.43 GiB.
    reserve_gib = 3.6
    per_layer_gib = 0.45
    keep = int((float(vram_budget_gib) - reserve_gib) / per_layer_gib)
    return max(2 if num_layers >= 2 else 0, min(num_layers, keep))


def _resolve_module_device(mod: torch.nn.Module, fallback: torch.device) -> torch.device:
    for p in mod.parameters():
        return p.device
    for b in mod.buffers():
        return b.device
    return fallback


class LightweightDonorSession:
    """Reusable local Qwen3-VL donor loader backed by unified TightVramEncoderStreamer + INT8/NF4 rescue."""

    def __init__(
        self,
        config: Stage1EncodeConfig,
        *,
        tap_layer: int | None = None,
        quantize_4bit_if_tight: bool = True,
    ) -> None:
        self.config = config
        self.quantize_4bit_if_tight = bool(quantize_4bit_if_tight)
        self._proj: LoadedProjection | None = (
            load_projection_artifact(config.projection_path) if config.projection_path else None
        )
        self.tap_layers: tuple[int, ...] = (
            () if tap_layer is not None or config.tap_layer is not None else (self._proj.tap_layers if self._proj else ())
        )
        self.tap_layer = int(
            tap_layer if tap_layer is not None else (config.tap_layer if config.tap_layer is not None else (self._proj.tap_layer if self._proj else 24))
        )
        self.dev = torch.device(config.device)
        self.model: Any = None
        self.tokenizer: Any = None
        self.processor: Any = None
        self.quant_bits: int | None = 16
        self.resolved_quant_mode: str = "bf16"
        self._streamer: TightVramEncoderStreamer | None = None
        self._load_time_s = 0.0
        self.donor_lora_stats: dict[str, int] | None = None

    def __enter__(self) -> "LightweightDonorSession":
        self.open()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def open(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoConfig, AutoModelForImageTextToText, Qwen3VLForConditionalGeneration

        if not self.config.donor_model_path:
            raise ValueError("lightweight_plato mode requires donor_model_path (e.g. Qwen3-VL-8B-Instruct).")
        donor_dir = Path(self.config.donor_model_path).resolve()
        if not donor_dir.is_dir():
            raise FileNotFoundError(f"Donor model directory not found: {donor_dir}")

        t0 = time.perf_counter()
        cfg = AutoConfig.from_pretrained(str(donor_dir), local_files_only=True)
        has_donor_lora = bool(self._proj and self._proj.has_donor_lora)
        if not has_donor_lora and hasattr(cfg, "text_config") and hasattr(cfg.text_config, "num_hidden_layers"):
            req_taps = self.tap_layers if self.tap_layers else (self.tap_layer,)
            if all(t >= 0 for t in req_taps):
                cfg.text_config.num_hidden_layers = max(max(req_taps), 1)

        override_status = (
            QuantBackendStatus(bnb_available=False, accelerate_available=False, reason="nf4 disabled by caller")
            if (not self.quantize_4bit_if_tight and str(self.config.weight_quant).lower() == "auto")
            else None
        )
        eff_quant, quant_note = resolve_encoder_quant_mode(
            self.config.weight_quant,
            vram_budget_gib=float(self.config.vram_budget_gib),
            ram_budget_gib=self.config.ram_budget_gib,
            device_type=self.dev.type,
            status=override_status,
        )
        if has_donor_lora and eff_quant == "nf4":
            eff_quant = "int8"

        model_cls = (
            Qwen3VLForConditionalGeneration
            if getattr(cfg, "model_type", "") == "qwen3_vl"
            else AutoModelForImageTextToText
        )
        model = None
        if eff_quant == "nf4":
            try:
                bnb_kw = build_bnb_nf4_kwargs(
                    self.dev.index or 0,
                    vram_budget_gib=float(self.config.vram_budget_gib),
                    ram_budget_gib=self.config.ram_budget_gib,
                )
                model = model_cls.from_pretrained(
                    str(donor_dir),
                    config=cfg,
                    local_files_only=True,
                    **bnb_kw,
                )
                self.quant_bits = 4
                self.resolved_quant_mode = "nf4"
            except (ImportError, RuntimeError, OSError, ValueError) as exc:
                logger.warning(
                    "bitsandbytes NF4 load failed (%s); falling back transparently to zero-dependency INT8 streaming.",
                    exc,
                )
                eff_quant = "int8"

        if model is None:
            model = model_cls.from_pretrained(
                str(donor_dir),
                config=cfg,
                local_files_only=True,
                dtype=torch.bfloat16,
            )
            if hasattr(model, "lm_head"):
                model.lm_head = None
            if has_donor_lora and self._proj is not None:
                lora_stats = apply_platos_key_donor_lora(model, self._proj)
                self.donor_lora_stats = lora_stats
                logger.info(
                    "Merged Plato's Key donor LoRAs (te=%d, vis=%d, unmatched=%d) from %s.",
                    lora_stats["te_merged"],
                    lora_stats["vis_merged"],
                    lora_stats["unmatched"],
                    self._proj.path.name,
                )
            if eff_quant == "int8":
                replaced, saved_b = quantize_module_int8_weight_only(model)
                logger.info(
                    "Quantized %d donor linear layers to INT8 (%+.2f GiB RAM saved; %s).",
                    replaced,
                    saved_b / (1024.0**3),
                    quant_note,
                )
                self.quant_bits = 8
                self.resolved_quant_mode = "int8"
            else:
                self.quant_bits = 16
                self.resolved_quant_mode = "bf16"
            gc.collect()
            self._streamer = TightVramEncoderStreamer(
                model,
                device=self.dev,
                vram_budget_gib=float(self.config.vram_budget_gib),
                reserve_gib=3.4,
            )
            self._streamer.attach()

        model.eval()
        self.model = model
        self._load_time_s = time.perf_counter() - t0

    def close(self) -> None:
        if self._streamer is not None:
            self._streamer.close()
            self._streamer = None
        if self.model is not None:
            del self.model
            self.model = None
        self.tokenizer = None
        self.processor = None
        gc.collect()
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

    def extract_hidden(
        self,
        prompt: str,
        *,
        images: Sequence[Any] | None = None,
        tap_layer: int | None = None,
        tap_layers: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, float, float, float]:
        """Run donor forward and capture unnormalized hidden states `[1, T, D]` at `tap_layer` or concatenated `tap_layers`."""
        import psutil
        from transformers import AutoProcessor, AutoTokenizer

        self.open()
        donor_dir = Path(self.config.donor_model_path).resolve()  # type: ignore[arg-type]
        eff_taps = tuple(int(t) for t in (tap_layers if tap_layers is not None else self.tap_layers))
        eff_tap = int(tap_layer if tap_layer is not None else self.tap_layer)
        if not eff_taps:
            eff_taps = (eff_tap,)
        if self.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.dev)

        t0 = time.perf_counter()
        vis_list = list(images or ())
        formatted_text = format_untemplated_h3_prompt(prompt, num_images=len(vis_list))
        if vis_list:
            if self.processor is None:
                self.processor = AutoProcessor.from_pretrained(str(donor_dir), local_files_only=True)
            inputs = self.processor(text=[formatted_text], images=vis_list, return_tensors="pt")
            tok_ref = getattr(self.processor, "tokenizer", None)
        else:
            if self.tokenizer is None:
                tok = AutoTokenizer.from_pretrained(str(donor_dir), local_files_only=True)
                tok.add_special_tokens({"additional_special_tokens": list(MINIMAX_EXTRA_TOKENS)})
                self.tokenizer = tok
            inputs = self.tokenizer([formatted_text], return_tensors="pt", add_special_tokens=False)
            tok_ref = self.tokenizer

        vis_s_id = VISION_START_TOKEN_ID
        vis_e_id = VISION_END_TOKEN_ID
        if tok_ref is not None and hasattr(tok_ref, "convert_tokens_to_ids"):
            vs = tok_ref.convert_tokens_to_ids("<|vision_start|>")
            ve = tok_ref.convert_tokens_to_ids("<|vision_end|>")
            if isinstance(vs, int) and vs >= 0:
                vis_s_id = vs
            if isinstance(ve, int) and ve >= 0:
                vis_e_id = ve

        inner = getattr(self.model, "model", self.model)
        lm = getattr(inner, "language_model", inner)
        embed_mod = getattr(lm, "embed_tokens", self.model)
        in_dev = _resolve_module_device(embed_mod, self.dev if self.dev.type == "cuda" else torch.device("cpu"))
        model_inputs = {k: (v.to(in_dev) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        tags = compute_h3_token_tags(inputs["input_ids"], vision_start_id=vis_s_id, vision_end_id=vis_e_id)

        layers = getattr(lm, "layers", None)
        n_layers = len(layers) if layers is not None else 0
        resolved_indices: list[int] = []
        can_hook = layers is not None and n_layers > 0
        if can_hook:
            for idx in eff_taps:
                # 1-based positive layer index (hidden_states[idx] after layers[idx-1]); negative counts back from final layer
                pos_idx = idx if idx >= 0 else (n_layers + 1 + idx)
                if 1 <= pos_idx <= n_layers:
                    resolved_indices.append(pos_idx)
                else:
                    can_hook = False
                    break

        captured: dict[int, torch.Tensor] = {}
        tap_handles: list[Any] = []
        if can_hook and layers is not None:
            for pos_idx in dict.fromkeys(resolved_indices):
                def _make_hook(layer_key: int):
                    def _capture_tap(_mod: torch.nn.Module, _inp: Any, output: Any) -> None:
                        t = output[0] if isinstance(output, tuple) else output
                        captured[layer_key] = t.detach().cpu()

                    return _capture_tap

                tap_handles.append(layers[pos_idx - 1].register_forward_hook(_make_hook(pos_idx)))

        try:
            with torch.inference_mode():
                if layers is not None and self.model is not inner:
                    out = inner(**model_inputs, output_hidden_states=(not tap_handles), use_cache=False, return_dict=True)
                else:
                    out = self.model(**model_inputs, output_hidden_states=(not tap_handles), use_cache=False, return_dict=True)
        finally:
            for h in tap_handles:
                h.remove()

        if tap_handles and len(captured) == len(set(resolved_indices)):
            parts = [captured[pos_idx] for pos_idx in resolved_indices]
            donor_h = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        else:
            hidden_states = out.hidden_states
            n_hs = len(hidden_states)
            parts = []
            for idx in eff_taps:
                norm_idx = idx if idx >= 0 else n_hs + idx
                if not (0 <= norm_idx < n_hs):
                    raise ValueError(
                        f"Requested tap_layer={idx}, but donor produced {n_hs} states."
                    )
                parts.append(hidden_states[norm_idx].detach().cpu())
            donor_h = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
            peak_vram_gib = round(torch.cuda.max_memory_allocated(self.dev) / (1024.0**3), 3)
        else:
            peak_vram_gib = 0.0
        latency_s = time.perf_counter() - t0
        rss_gib = round(psutil.Process().memory_info().rss / (1024.0**3), 3)
        return donor_h, tags, latency_s, peak_vram_gib, rss_gib

    def encode(
        self,
        prompt: str,
        *,
        images: Sequence[Any] | None = None,
        projection: LoadedProjection | None = None,
    ) -> tuple[list[list[Any]], Stage1EncodeMetrics]:
        t0 = time.perf_counter()
        proj = projection if projection is not None else self._proj
        if proj is None:
            if not self.config.projection_path:
                raise ValueError("lightweight_plato mode requires projection_path (.safetensors).")
            proj = load_projection_artifact(self.config.projection_path)
            self._proj = proj
        eff_taps = () if self.config.tap_layer is not None else proj.tap_layers
        eff_tap = int(self.config.tap_layer if self.config.tap_layer is not None else proj.tap_layer)
        donor_h, tags, fwd_s, peak_vram_gib, rss_gib = self.extract_hidden(
            prompt, images=images, tap_layer=eff_tap, tap_layers=eff_taps
        )
        cond_5120 = project_donor_hidden_states(
            donor_h,
            proj,
            mlp_act=self.config.mlp_act,
            replace_sink_token0=self.config.replace_sink_token0,
            strength=self.config.strength,
            token_tags=tags,
        ).detach().cpu()
        total_s = self._load_time_s + (time.perf_counter() - t0) if self._load_time_s > 0 else fwd_s
        # Consume load_time once so subsequent calls in a multi-prompt session reflect steady encode latency
        self._load_time_s = 0.0
        metrics = Stage1EncodeMetrics(
            mode="lightweight_plato",
            preserve_fidelity=self.config.preserve_fidelity,
            latency_s=round(total_s, 3),
            peak_vram_gib=peak_vram_gib,
            rss_gib=rss_gib,
            output_shape=tuple(cond_5120.shape),
            tap_layer=eff_tap,
            projection_kind=proj.kind,
            quant_bits=self.quant_bits,
            weight_quant=self.resolved_quant_mode,
        )
        return [[cond_5120, {"minimax_token_tags": tags}]], metrics


def encode_minimax_h3_stage1_lightweight(
    prompt: str,
    *,
    config: Stage1EncodeConfig,
    images: Sequence[Any] | None = None,
    quantize_4bit_if_tight: bool = True,
) -> tuple[list[list[Any]], Stage1EncodeMetrics]:
    """Encode prompt (+ optional reference images) using local Qwen3-VL donor + ClipProj/PlatosKey."""
    with LightweightDonorSession(config, quantize_4bit_if_tight=quantize_4bit_if_tight) as sess:
        return sess.encode(prompt, images=images)


def _comfy_image_to_pil(img: Any) -> Any:
    """Convert ComfyUI [B,H,W,3] float tensor in [0, 1] (or HWC tensor/array/PIL) to PIL Image."""
    from PIL import Image

    if isinstance(img, Image.Image):
        return img
    if torch.is_tensor(img):
        t = img.detach().cpu()
        if t.ndim == 4:
            t = t[0]
        arr = (t[..., :3].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()
        return Image.fromarray(arr)
    return img


class LightweightPlatoClipProxy:
    """Duck-typed ComfyUI CLIP proxy delegating tokenize/encode to encode_minimax_h3_stage1_lightweight."""

    def __init__(self, config: Stage1EncodeConfig) -> None:
        self.config = config
        self.last_metrics: Stage1EncodeMetrics | None = None

    def tokenize(self, text: str, images: Sequence[Any] | None = None, **_kwargs: Any) -> dict[str, Any]:
        pil_imgs = [_comfy_image_to_pil(im) for im in (images or ())]
        return {"text": str(text), "images": pil_imgs}

    def encode_from_tokens_scheduled(self, tokens: dict[str, Any], **_kwargs: Any) -> list[list[Any]]:
        cond, metrics = encode_minimax_h3_stage1_lightweight(
            tokens["text"],
            config=self.config,
            images=tokens.get("images") or None,
        )
        self.last_metrics = metrics
        return cond
