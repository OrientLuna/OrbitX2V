"""FastH3 (4-step Preview) and FastH3-Omni (8-step) detection, shift scheduling, and VSA attention routing."""

from __future__ import annotations

import importlib.util
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import torch

FastH3Variant = Literal["preview_4step", "omni_8step"]

_BLOCK_IDX_RE = re.compile(r"(?:^|\.)(?:blocks|transformer_blocks)\.(\d+)\.")


@dataclass(frozen=True)
class FastH3Contract:
    """Validated runtime contract for FastH3 4-step Preview and FastH3-Omni 8-step checkpoints."""

    variant: FastH3Variant
    steps: int
    guidance_scale: float
    video_shift: float
    audio_shift: float
    has_vsa_gates: bool
    attention_backend: str
    num_blocks: int
    uses_adaln_curves: bool
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm_key(key: str) -> str:
    return key[len("diffusion_model.") :] if key.startswith("diffusion_model.") else key


def _extract_num_blocks(norm_keys: set[str], metadata: Mapping[str, str]) -> int:
    max_idx = -1
    for key in norm_keys:
        m = _BLOCK_IDX_RE.search(key)
        if m:
            idx = int(m.group(1))
            if idx > max_idx:
                max_idx = idx
    if max_idx >= 0:
        return max_idx + 1
    cfg_raw = metadata.get("config")
    if isinstance(cfg_raw, str) and cfg_raw.strip():
        try:
            cfg = json.loads(cfg_raw)
            tr = cfg.get("transformer", cfg)
            if isinstance(tr, dict) and tr.get("num_layers"):
                return int(tr["num_layers"])
        except Exception:
            pass
    return 50


def _module_spec_exists(mod_name: str) -> bool:
    top = mod_name.split(".", 1)[0]
    try:
        if importlib.util.find_spec(top) is None:
            return False
        return importlib.util.find_spec(mod_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def resolve_fasth3_attention_backend(
    requested: str = "auto",
    *,
    has_vsa_gates: bool = False,
) -> tuple[str, str]:
    """Select ``vsa``, ``vsa2``, or ``dense`` attention cleanly without crashing when sparse kernels are absent."""
    req = str(requested or "auto").strip().lower()
    if req not in ("auto", "dense", "vsa", "vsa2"):
        raise ValueError(f"Unsupported FastH3 attention_backend={requested!r}; expected auto|dense|vsa|vsa2")
    if req == "dense":
        return "dense", ""

    if req == "vsa2":
        try:
            from ..kernels_vsa import is_vsa2_attn_available

            if is_vsa2_attn_available():
                return "vsa2", ""
        except Exception:
            pass
        return (
            "dense",
            "VSA2 sparse attention requested, but comfy_kitchen.vsa2_attn is unavailable; "
            "falling back cleanly to dense attention.",
        )

    vsa_available = any(
        _module_spec_exists(mod)
        for mod in ("fastvideo_kernel", "vsa", "fastvideo.attention.vsa")
    )
    if not vsa_available:
        try:
            from ..kernels_vsa import is_vsa_block_sparse_available

            vsa_available = bool(is_vsa_block_sparse_available())
        except Exception:
            vsa_available = False
    if req == "vsa":
        if vsa_available:
            return "vsa", ""
        return (
            "dense",
            "VSA-H3 sparse attention requested, but no VSA kernel package is installed; "
            "falling back cleanly to dense attention.",
        )
    if req == "auto" and has_vsa_gates:
        if vsa_available:
            return (
                "dense",
                "VSA gates detected; defaulting auto mode to exact/FP8 dense attention "
                "(pass attention_backend='vsa' to opt in to block-sparse VSA).",
            )
        return (
            "dense",
            "VSA gates detected, but no VSA kernel package is installed; "
            "falling back cleanly to dense attention.",
        )
    return "dense", ""


def detect_fasth3_checkpoint(
    header_or_keys: Mapping[str, Any] | None,
    metadata: Mapping[str, Any] | None,
    ckpt_path: str | Path = "",
    *,
    attention_backend: str = "auto",
) -> FastH3Contract | None:
    """Detect FastH3 (4-step Preview) vs FastH3-Omni (8-step) from state dict keys, metadata, or filename."""
    keys = {_norm_key(str(k)) for k in (header_or_keys or {}).keys()}
    meta = {str(k): str(v) for k, v in (metadata or {}).items()}
    name_low = Path(ckpt_path).name.lower() if ckpt_path else ""
    meta_low = json.dumps(meta, sort_keys=True).lower()

    has_vsa_gates = (
        any(
            ("vsa_gate" in k.lower()) or ("vsagate" in k.lower()) or (".vsa." in k.lower()) or ("to_gate_compress" in k.lower())
            for k in keys
        )
        or ("vsa" in name_low)
        or ("vsa_gate" in meta_low)
        or ("vsa_sparsity" in meta_low)
    )
    is_fasth3 = (
        has_vsa_gates
        or ("fasth3" in name_low)
        or ("fast_h3" in name_low)
        or ("omniref" in name_low)
        or ("fasth3" in meta_low)
        or ("fast_h3" in meta_low)
        or ("fastvideo" in meta_low)
    )
    if not is_fasth3:
        return None

    is_4step_preview = (
        ("4step" in name_low)
        or ("4-step" in name_low)
        or ("preview" in name_low)
        or ("4step" in meta_low)
        or ("4-step" in meta_low)
    ) and ("omni" not in name_low and "8step" not in name_low and "8-step" not in name_low)

    variant: FastH3Variant = "preview_4step" if is_4step_preview else "omni_8step"
    steps = 4 if variant == "preview_4step" else 8
    num_blocks = _extract_num_blocks(keys, meta)
    uses_adaln_curves = (
        ("adaln_t_table" in keys)
        or ("h3_adaln_grid_size" in meta)
        or ("adaln_curve_grid" in meta_low)
    )
    eff_backend, attn_warn = resolve_fasth3_attention_backend(attention_backend, has_vsa_gates=has_vsa_gates)
    warnings = (attn_warn,) if attn_warn else ()

    return FastH3Contract(
        variant=variant,
        steps=steps,
        guidance_scale=1.0,
        video_shift=12.0,
        audio_shift=3.0,
        has_vsa_gates=has_vsa_gates,
        attention_backend=eff_backend,
        num_blocks=num_blocks,
        uses_adaln_curves=uses_adaln_curves,
        warnings=warnings,
    )


def _apply_flow_shift(t: torch.Tensor, shift: float) -> torch.Tensor:
    s = float(shift)
    if s <= 0.0:
        raise ValueError(f"Flow shift must be positive, got {shift}")
    if s == 1.0:
        return t
    return (s * t) / (1.0 + (s - 1.0) * t)


def build_fasth3_sigmas(
    model_sampling: Any = None,
    *,
    variant: FastH3Variant = "omni_8step",
    steps: int | None = None,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build decoupled flow-matching ``(video_sigmas, audio_sigmas)`` for FastH3 4-step / Omni 8-step.

    Note: ComfyUI ``ModelSamplingDiscreteFlow`` expects timesteps scaled by ``multiplier`` (typically
    1000) and already applies its internal ``shift``. Calling ``model_sampling.sigma(shifted_t)`` with
    normalized ``[0, 1]`` values would both divide by ``multiplier`` (~0.0119 max) and double-shift.
    We compute flow-shifted ``sigmas`` in ``[1.0, ..., 0.0]`` directly matching ``calculate_sigmas("simple")``.
    """
    _ = model_sampling  # kept for signature compatibility with caller sites
    eff_steps = int(steps) if (steps is not None and int(steps) > 0) else (4 if variant == "preview_4step" else 8)
    base_t = torch.linspace(1.0, 0.0, eff_steps + 1, dtype=torch.float32)
    vid_sig = _apply_flow_shift(base_t, video_shift)
    aud_sig = _apply_flow_shift(base_t, audio_shift)
    vid_sig[0] = 1.0
    vid_sig[-1] = 0.0
    aud_sig[0] = 1.0
    aud_sig[-1] = 0.0
    return vid_sig, aud_sig
