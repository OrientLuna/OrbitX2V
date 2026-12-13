"""pi-H3 (2/4-step DX + DWD pixel head) adapter validation, loading, scheduling, and decode helpers."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.machinery
import importlib.util
import json
import logging
import math
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

_LORA_SUFFIXES = (
    ".lora_A.default.weight",
    ".lora_B.default.weight",
    ".lora_down.weight",
    ".lora_up.weight",
    ".lora_A.weight",
    ".lora_B.weight",
    ".lora_A",
    ".lora_B",
    ".alpha",
    ".dora_scale",
    ".lora_A.bias",
    ".lora_B.bias",
    ".lora_mid.weight",
    ".reshape_weight",
)


@dataclass(frozen=True)
class PiH3Contract:
    """Validated pi-H3 adapter structure & compatibility metadata."""

    adapter_path: Path
    config_path: Path | None
    steps: int
    is_dwd: bool
    policy_type: str | None
    lora_key_count: int
    set_key_count: int
    dwd_key_count: int
    hidden_size: int | None
    num_layers: int | None
    warnings: tuple[str, ...] = ()
    dwd_size_gib: float = 0.0
    dwd_bytes: int = 0
    adapter_patch_size_gib: float = 0.0
    adapter_patch_bytes: int = 0
    adapter_total_size_gib: float = 0.0
    adapter_total_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["adapter_path"] = str(self.adapter_path)
        d["config_path"] = str(self.config_path) if self.config_path is not None else None
        return d


def validate_pi_h3_contract(
    adapter_path: str | Path,
    *,
    steps: int = 4,
    unet_config: dict[str, Any] | None = None,
) -> PiH3Contract:
    """Inspect a pi-H3 adapter safetensors + optional config.json and validate structural invariants."""
    from safetensors import safe_open

    path = Path(adapter_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"pi-H3 adapter file not found: {path}")
    steps_i = int(steps)
    if steps_i not in (2, 4):
        raise ValueError(f"pi-H3 supports 2 or 4 sampling steps, got steps={steps_i}")

    _DTYPE_BYTES = {
        "F64": 8, "I64": 8, "U64": 8,
        "F32": 4, "I32": 4, "U32": 4,
        "BF16": 2, "F16": 2, "I16": 2, "U16": 2,
        "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1,
    }
    dwd_bytes = 0
    adapter_patch_bytes = 0
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        meta = dict(sf.metadata() or {})
        for k in keys:
            sl = sf.get_slice(k)
            n_elem = math.prod(int(d) for d in sl.get_shape())
            t_bytes = n_elem * _DTYPE_BYTES.get(str(sl.get_dtype()).upper(), 2)
            if k.startswith("dwd_"):
                dwd_bytes += t_bytes
            else:
                adapter_patch_bytes += t_bytes
    adapter_total_bytes = dwd_bytes + adapter_patch_bytes

    if not keys:
        raise ValueError(f"pi-H3 adapter {path} contains 0 tensors.")

    lora_keys = [k for k in keys if k.endswith(_LORA_SUFFIXES)]
    dwd_keys = [k for k in keys if k.startswith("dwd_")]
    set_keys = [k for k in keys if not k.endswith(_LORA_SUFFIXES) and not k.startswith("dwd_")]

    if not lora_keys and not set_keys:
        raise ValueError(f"pi-H3 adapter {path} contains neither LoRA nor non-LoRA DiT adapter keys.")

    is_dwd = len(dwd_keys) > 0
    if is_dwd:
        if "dwd_norm_out.linear.weight" not in dwd_keys:
            raise ValueError(f"pi-H3 DWD adapter {path} is missing 'dwd_norm_out.linear.weight'.")
        if not any(k.startswith("dwd_pixel_refiner.") for k in dwd_keys):
            raise ValueError(f"pi-H3 DWD adapter {path} is missing 'dwd_pixel_refiner.*' tensors.")

    policy_type: str | None = None
    warnings: list[str] = []
    raw_policy = meta.get("policy_config")
    if raw_policy:
        try:
            pol_obj = json.loads(raw_policy)
            vid_pol = pol_obj.get("image") or pol_obj.get("video") or {}
            policy_type = str(vid_pol.get("type") or "") or None
        except Exception as exc:
            warnings.append(f"Could not parse metadata policy_config: {exc}")

    cfg_path = path.parent / "config.json"
    cfg: dict[str, Any] = {}
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        cfg_path = None

    hidden_size = int(cfg["hidden_size"]) if "hidden_size" in cfg else None
    num_layers = int(cfg["num_layers"]) if "num_layers" in cfg else None
    if hidden_size is not None and hidden_size != 5376:
        raise ValueError(f"pi-H3 adapter hidden_size={hidden_size} incompatible with MiniMax-H3 (5376).")
    if num_layers is not None and num_layers != 50:
        raise ValueError(f"pi-H3 adapter num_layers={num_layers} incompatible with MiniMax-H3 (50).")

    if unet_config:
        model_hidden = unet_config.get("hidden_size")
        model_layers = unet_config.get("num_layers")
        if model_hidden is not None and hidden_size is not None and int(model_hidden) != hidden_size:
            raise ValueError(f"Model hidden_size={model_hidden} != pi-H3 adapter hidden_size={hidden_size}")
        if model_layers is not None and num_layers is not None and int(model_layers) != num_layers:
            raise ValueError(f"Model num_layers={model_layers} != pi-H3 adapter num_layers={num_layers}")

    return PiH3Contract(
        adapter_path=path,
        config_path=cfg_path,
        steps=steps_i,
        is_dwd=is_dwd,
        policy_type=policy_type,
        lora_key_count=len(lora_keys),
        set_key_count=len(set_keys),
        dwd_key_count=len(dwd_keys),
        hidden_size=hidden_size,
        num_layers=num_layers,
        warnings=tuple(warnings),
        dwd_size_gib=round(float(dwd_bytes) / (1024.0**3), 4),
        dwd_bytes=int(dwd_bytes),
        adapter_patch_size_gib=round(float(adapter_patch_bytes) / (1024.0**3), 4),
        adapter_patch_bytes=int(adapter_patch_bytes),
        adapter_total_size_gib=round(float(adapter_total_bytes) / (1024.0**3), 4),
        adapter_total_bytes=int(adapter_total_bytes),
    )


def build_pi_h3_sigmas(
    model_sampling: Any,
    *,
    steps: int = 4,
    min_raw_t: float = 0.0,
    max_raw_t: float = 1.0,
    final_step_size_scale: float = 1.0,
) -> torch.Tensor:
    """Build pi-Flow DX sigmas matching ComfyUI-piFlow/piflow_scheduler.py."""
    steps_i = int(steps)
    if steps_i < 1:
        raise ValueError(f"steps must be >= 1, got {steps_i}")
    max_t = float(max_raw_t)
    min_t = float(min_raw_t)
    scale = float(final_step_size_scale)
    end_t = (max_t - min_t) * scale / (steps_i - 1 + scale) + min_t
    raw_t = torch.linspace(max_t, end_t, steps_i)
    sigmas = torch.tensor(
        [model_sampling.percent_to_sigma(1.0 - float(t)) for t in raw_t.tolist()],
        dtype=torch.float32,
    )
    return torch.cat([sigmas, sigmas.new_zeros(1)])


def _locate_piflow_root(comfyui_root: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if comfyui_root is not None:
        candidates.append(Path(comfyui_root).resolve() / "custom_nodes" / "ComfyUI-piFlow")
    try:
        import folder_paths  # type: ignore

        for p in folder_paths.get_folder_paths("custom_nodes"):
            candidates.append(Path(p) / "ComfyUI-piFlow")
    except Exception:
        pass
    env_piflow = os.environ.get("ORBIT_X2V_PIFLOW_ROOT")
    if env_piflow:
        candidates.append(Path(env_piflow).expanduser().resolve())
    env_comfy = os.environ.get("ORBIT_X2V_COMFYUI_ROOT")
    if env_comfy:
        candidates.append(Path(env_comfy).expanduser().resolve() / "custom_nodes" / "ComfyUI-piFlow")
    for cand in candidates:
        if (cand / "lakonlab_loaders.py").is_file():
            return cand
    raise ImportError(
        "ComfyUI-piFlow custom node is required for pi-H3 adapter / DWD support but was not found."
    )


def _import_piflow_submodules(comfyui_root: str | Path | None = None) -> tuple[Any, Any, Any, Any]:
    pkg_name = "comfyui_piflow_orbit"
    if pkg_name not in sys.modules:
        root = _locate_piflow_root(comfyui_root)
        pkg = importlib.util.module_from_spec(
            importlib.machinery.ModuleSpec(pkg_name, loader=None, is_package=True)
        )
        pkg.__path__ = [str(root)]
        sys.modules[pkg_name] = pkg
        for sub in ("modules", "modules.architectures"):
            sub_dir = root / sub.replace(".", "/")
            sub_pkg_name = f"{pkg_name}.{sub}"
            sub_pkg = importlib.util.module_from_spec(
                importlib.machinery.ModuleSpec(sub_pkg_name, loader=None, is_package=True)
            )
            sub_pkg.__path__ = [str(sub_dir)]
            sys.modules[sub_pkg_name] = sub_pkg

    def _load(mod_rel: str) -> Any:
        full_name = f"{pkg_name}.{mod_rel}"
        if full_name in sys.modules:
            return sys.modules[full_name]
        root = Path(sys.modules[pkg_name].__path__[0])
        file_path = root / (mod_rel.replace(".", "/") + ".py")
        spec = importlib.util.spec_from_file_location(full_name, file_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)
        return mod

    lakon_loaders = _load("lakonlab_loaders")
    loader_utils = _load("modules.loader_utils")
    mm_dwd = _load("modules.architectures.minimax_h3_dwd")
    dwd_head = _load("modules.architectures.dwd_head")
    return lakon_loaders, loader_utils, mm_dwd, dwd_head


_LORA_A_SUFFIXES = (
    ".lora_A.default.weight",
    ".lora_down.weight",
    ".lora_A.weight",
    ".lora_A",
)
_LORA_B_SUFFIXES = (
    ".lora_B.default.weight",
    ".lora_up.weight",
    ".lora_B.weight",
    ".lora_B",
)
_BLOCK_LORA_RE = re.compile(
    r"^(?:transformer\.)?transformer_blocks\.(\d+)\.(ff\.net\.0\.proj|ff\.net\.2|attn\.to_out\.0|attn\.to_q|attn\.to_k|attn\.to_v)$"
)
_REFINER_LORA_RE = re.compile(
    r"^(?:transformer\.)?token_refiner\.refiner_blocks\.(\d+)\.(ff\.net\.0\.proj|ff\.net\.2|attn\.to_out\.0|attn\.to_q|attn\.to_k|attn\.to_v)$"
)


def _split_lora_prefix(key: str) -> tuple[str, str] | None:
    for suffix in _LORA_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], suffix
    return None


def _resolve_dm_module(dm: Any, mod_path: str) -> Any | None:
    cur = dm
    for part in mod_path.split("."):
        try:
            cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return None
    return cur


def _lora_prefix_target(prefix: str) -> tuple[str, int, str | None] | None:
    m_blk = _BLOCK_LORA_RE.match(prefix)
    m_ref = None if m_blk else _REFINER_LORA_RE.match(prefix)
    m = m_blk or m_ref
    if m is None:
        return None
    idx = m.group(1)
    leaf = m.group(2)
    base = f"blocks.{idx}" if m_blk else f"token_refiner.blocks.{idx}"
    if leaf == "ff.net.0.proj":
        return f"{base}.mlp.fc1", 1, idx if m_blk else None
    if leaf == "ff.net.2":
        return f"{base}.mlp.fc2", 1, idx if m_blk else None
    if leaf == "attn.to_out.0":
        return f"{base}.attn.out_proj", 1, idx if m_blk else None
    return f"{base}.attn.qkv_proj", 3, idx if m_blk else None


def _check_and_filter_lora_shapes(
    adapter_sd: dict[str, torch.Tensor],
    dm: Any,
    *,
    skip_mismatched_lora: bool = False,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Verify Diffusers LoRA tensors match target MiniMax-H3 module widths (detecting pruned MLPs)."""
    if dm is None:
        return dict(adapter_sd), []

    groups: dict[str, dict[str, torch.Tensor]] = {}
    prefix_keys: dict[str, list[str]] = {}
    for k, v in adapter_sd.items():
        sp = _split_lora_prefix(k)
        if sp is None:
            continue
        prefix, suffix = sp
        prefix_keys.setdefault(prefix, []).append(k)
        grp = groups.setdefault(prefix, {})
        if suffix in _LORA_A_SUFFIXES:
            grp["A"] = v
        elif suffix in _LORA_B_SUFFIXES:
            grp["B"] = v

    mismatches: list[tuple[str, str, str | None, int, int, int | None, int | None]] = []
    for prefix, grp in groups.items():
        tgt = _lora_prefix_target(prefix)
        if tgt is None:
            continue
        mod_path, div_out, blk_idx = tgt
        mod = _resolve_dm_module(dm, mod_path)
        if mod is None:
            continue
        exp_out = getattr(mod, "out_features", None)
        exp_in = getattr(mod, "in_features", None)
        if exp_out is None or exp_in is None:
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor) and w.ndim == 2:
                exp_out, exp_in = int(w.shape[0]), int(w.shape[1])
            else:
                continue
        if int(exp_out) % div_out != 0:
            mismatches.append((prefix, mod_path, blk_idx, int(exp_out), int(exp_in), None, None))
            continue
        exp_out_i = int(exp_out) // div_out
        exp_in_i = int(exp_in)
        a_t = grp.get("A")
        b_t = grp.get("B")
        down_in = int(a_t.shape[1]) if (a_t is not None and a_t.ndim == 2) else None
        up_out = int(b_t.shape[0]) if (b_t is not None and b_t.ndim == 2) else None
        bad_dims = (a_t is not None and a_t.ndim != 2) or (b_t is not None and b_t.ndim != 2)
        bad_rank = (
            a_t is not None
            and b_t is not None
            and a_t.ndim == 2
            and b_t.ndim == 2
            and int(a_t.shape[0]) != int(b_t.shape[1])
        )
        if bad_dims or bad_rank or (down_in is not None and down_in != exp_in_i) or (up_out is not None and up_out != exp_out_i):
            mismatches.append((prefix, mod_path, blk_idx, exp_out_i, exp_in_i, up_out, down_in))

    if not mismatches:
        return dict(adapter_sd), []

    blk_nums = sorted({int(m[2]) for m in mismatches if m[2] is not None})
    blk_desc = f"blocks {blk_nums[0]}..{blk_nums[-1]} ({len(blk_nums)} blocks)" if blk_nums else f"{len(mismatches)} modules"
    sample_prefix, sample_mod, _, e_out, e_in, a_out, a_in = mismatches[0]
    if not skip_mismatched_lora:
        raise ValueError(
            f"pi-H3 LoRA shape mismatch on {len(mismatches)} module(s) across {blk_desc} "
            f"(e.g. '{sample_mod}': base=(out={e_out}, in={e_in}) vs adapter '{sample_prefix}'=(out={a_out}, in={a_in})). "
            "pi-H3 adapters target unpruned ffn_dim=14336 blocks (such as MiniMini-H3-FL2VA), whereas pruned Ref2VA "
            "checkpoints narrow middle MLP blocks (e.g. ffn_dim=8960). Pass --pi-h3-skip-mismatched-lora "
            "(skip_mismatched_lora=True) to skip mismatched layers for experimental partial runs.\n"
            f"[中文提示] 检测到 {len(mismatches)} 个模块（{blk_desc}）LoRA 维度不匹配：该剪枝模型中间层 FFN 宽度已缩窄，"
            "而 pi-H3 为未剪枝全宽 (ffn_dim=14336，如 MiniMini-H3-FL2VA) 训练；如需实验性跳过不匹配层，"
            "请显式传入 `--pi-h3-skip-mismatched-lora`。"
        )

    drop_keys: set[str] = set()
    for prefix, *_ in mismatches:
        drop_keys.update(prefix_keys.get(prefix, ()))
    filtered = {k: v for k, v in adapter_sd.items() if k not in drop_keys}
    warn_msg = (
        f"Skipped {len(mismatches)} shape-mismatched pi-H3 LoRA module(s) across {blk_desc} "
        f"(e.g. '{sample_mod}': base=({e_out}, {e_in}) vs adapter=({a_out}, {a_in}))."
    )
    logging.warning(warn_msg)
    return filtered, [warn_msg]


def restore_pi_h3_materialized_patches(patched_mp: Any) -> int:
    """Undo in-place pi-H3 set-patches and LoRA branches attached during resident execution."""
    restored = 0
    fns = getattr(patched_mp, "_orbit_pi_h3_restore_fns", None)
    if isinstance(fns, list):
        while fns:
            fn = fns.pop()
            try:
                fn()
                restored += 1
            except Exception:
                pass
    try:
        from .loader import clear_svdquant_lora_adapters

        restored += clear_svdquant_lora_adapters(patched_mp, source="pi_h3_lora")
        restored += clear_svdquant_lora_adapters(patched_mp, source="pi_h3_set")
    except Exception:
        pass
    return restored


def _materialize_runner_set_patches(patched_mp: Any) -> int:
    """Apply non-LoRA `'set'` weight patches in-place onto `diffusion_model` and record clean undo hooks."""
    dm = getattr(getattr(patched_mp, "model", None), "diffusion_model", None)
    patches = getattr(patched_mp, "patches", None)
    if dm is None or not isinstance(patches, dict):
        return 0
    restore_fns: list[Any] = getattr(patched_mp, "_orbit_pi_h3_restore_fns", None)
    if not isinstance(restore_fns, list):
        restore_fns = []
        setattr(patched_mp, "_orbit_pi_h3_restore_fns", restore_fns)

    applied = 0
    for patch_key in list(patches.keys()):
        entries = patches.get(patch_key) or []
        if not isinstance(entries, (list, tuple)) or len(entries) != 1:
            continue
        entry = entries[0]
        if not (
            isinstance(entry, tuple)
            and len(entry) >= 2
            and isinstance(entry[1], (tuple, list))
            and len(entry[1]) >= 2
            and entry[1][0] == "set"
        ):
            continue
        strength = float(entry[0])
        if strength != 1.0:
            continue
        val_tuple = entry[1][1]
        if not (isinstance(val_tuple, tuple) and val_tuple and torch.is_tensor(val_tuple[0])):
            continue
        rel = patch_key[len("diffusion_model.") :] if patch_key.startswith("diffusion_model.") else patch_key
        if "." in rel:
            mod_path, attr_name = rel.rsplit(".", 1)
            owner = _resolve_dm_module(dm, mod_path)
        else:
            owner, attr_name = dm, rel
        if owner is None:
            continue
        new_t = val_tuple[0]
        if attr_name == "weight" and hasattr(owner, "set_weight_override"):
            out_f = getattr(owner, "out_features", None)
            in_f = getattr(owner, "in_features", None)
            if (
                new_t.ndim != 2
                or out_f is None
                or in_f is None
                or tuple(new_t.shape) != (int(out_f), int(in_f))
            ):
                continue
            with torch.no_grad():
                owner.set_weight_override(new_t, swap_halves=False, source="pi_h3_set")
            restore_fns.append(lambda _o=owner: _o.clear_lora_adapters(source="pi_h3_set"))
            patches.pop(patch_key, None)
            applied += 1
            continue
        old_param = owner._parameters.get(attr_name) if hasattr(owner, "_parameters") else getattr(owner, attr_name, None)
        if not isinstance(old_param, torch.Tensor):
            continue
        with torch.no_grad():
            if tuple(old_param.shape) != tuple(new_t.shape):
                continue
            old_data = old_param.data
            is_quantized_weight = (
                getattr(old_param, "_qdata", None) is not None
                or getattr(old_data, "_qdata", None) is not None
                or "QuantizedTensor" in type(old_param).__name__
                or "QuantizedTensor" in type(old_data).__name__
                or (attr_name == "weight" and getattr(owner, "quant_format", None) is not None)
            )
            if is_quantized_weight:
                prev_qfmt = getattr(owner, "quant_format", None)
                prev_ltype = getattr(owner, "layout_type", None)
                prev_cast = getattr(owner, "comfy_cast_weights", None)

                def _undo_qparam(
                    _o=owner,
                    _a=attr_name,
                    _p=old_param,
                    _qf=prev_qfmt,
                    _lt=prev_ltype,
                    _cc=prev_cast,
                ) -> None:
                    setattr(_o, _a, _p)
                    if hasattr(_o, "quant_format"):
                        _o.quant_format = _qf
                    if hasattr(_o, "layout_type"):
                        _o.layout_type = _lt
                    if hasattr(_o, "comfy_cast_weights") and _cc is not None:
                        _o.comfy_cast_weights = _cc

                restore_fns.append(_undo_qparam)
                dense_param = torch.nn.Parameter(
                    new_t.detach().to(device=old_param.device, dtype=torch.bfloat16).contiguous(),
                    requires_grad=False,
                )
                setattr(owner, attr_name, dense_param)
                if hasattr(owner, "quant_format"):
                    owner.quant_format = None
                if hasattr(owner, "layout_type"):
                    owner.layout_type = None
                if hasattr(owner, "comfy_cast_weights"):
                    owner.comfy_cast_weights = True
            else:
                orig_backup = old_param.data.detach().cpu().clone()

                def _undo_dense(_p=old_param, _b=orig_backup) -> None:
                    with torch.no_grad():
                        _p.data.copy_(_b.to(device=_p.device, dtype=_p.dtype))

                restore_fns.append(_undo_dense)
                old_param.data.copy_(new_t.to(device=old_param.device, dtype=old_param.dtype))
        patches.pop(patch_key, None)
        applied += 1
    return applied


def apply_pi_h3_adapter(
    model_patcher: Any,
    adapter_path: str | Path,
    *,
    strength: float = 1.0,
    steps: int = 4,
    enable_dwd: bool = True,
    comfyui_root: str | Path | None = None,
    skip_mismatched_lora: bool = False,
    materialize_patches: bool = False,
) -> tuple[Any, PiH3Contract]:
    """Patch a MiniMax-H3 ModelPatcher with a pi-H3 adapter (+ optional DWD pixel head).

    Routes LoRA keys through ComfyUI's ModelPatcher (hitting OrbitX2V's zero-repack native bypass
    for quantized layers inside ComfyUI nodes) or directly via ``apply_lora_to_svdquant_model``
    when ``materialize_patches=True`` (for standalone ``MiniMaxH3Runner`` streaming).
    """
    import comfy.utils  # type: ignore

    mc = getattr(getattr(model_patcher, "model", None), "model_config", None)
    unet_cfg = getattr(mc, "unet_config", None)
    if isinstance(unet_cfg, dict) and not unet_cfg.get("image_model"):
        unet_cfg["image_model"] = "minimax_h3"

    contract = validate_pi_h3_contract(
        adapter_path,
        steps=steps,
        unet_config=unet_cfg if isinstance(unet_cfg, dict) else None,
    )

    lakon_loaders, loader_utils, mm_dwd, _ = _import_piflow_submodules(comfyui_root)
    key_mapping = lakon_loaders.minimax_h3_to_diffusers(unet_cfg)
    adapter_sd = comfy.utils.load_torch_file(str(contract.adapter_path), safe_load=True)
    dwd_sd = {k: adapter_sd.pop(k) for k in list(adapter_sd) if k.startswith("dwd_")}

    dm = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
    adapter_sd, shape_warnings = _check_and_filter_lora_shapes(
        adapter_sd,
        dm,
        skip_mismatched_lora=bool(skip_mismatched_lora),
    )
    if shape_warnings:
        contract = dataclasses.replace(contract, warnings=contract.warnings + tuple(shape_warnings))

    if materialize_patches:
        from .loader import apply_lora_to_svdquant_model

        lora_sd = {k: adapter_sd.pop(k) for k in list(adapter_sd) if k.endswith(_LORA_SUFFIXES)}
        patched = loader_utils.patch_model_with_adapter(
            model_patcher,
            adapter_sd,
            key_mapping,
            adapter_strength=float(strength),
        )
        _materialize_runner_set_patches(patched)
        if lora_sd:
            apply_lora_to_svdquant_model(
                patched,
                lora_sd,
                strength_model=float(strength),
                log_unmatched=True,
                source="pi_h3_lora",
            )
    else:
        patched = loader_utils.patch_model_with_adapter(
            model_patcher,
            adapter_sd,
            key_mapping,
            adapter_strength=float(strength),
        )
    if dwd_sd and enable_dwd:
        patched = mm_dwd.patch_minimax_h3_dwd(patched, dwd_sd, loader_utils.load_adapter_module)
    return patched, contract


def decode_pi_h3_video_pixels(
    samples: dict[str, Any],
    *,
    vae: Any = None,
    comfyui_root: str | Path | None = None,
) -> tuple[torch.Tensor, bool]:
    """Return ``(pixels_fhwc, used_dwd)``, skipping Video VAE when DWD decoded pixels exist."""
    _, _, _, dwd_head = _import_piflow_submodules(comfyui_root)
    try:
        pixels = dwd_head.get_dwd_pixels(samples)
        return pixels, True
    except RuntimeError:
        if vae is None:
            raise
        latent = samples["samples"]
        video_latent = latent.unbind()[0] if getattr(latent, "is_nested", False) else latent
        return vae.decode(video_latent), False
