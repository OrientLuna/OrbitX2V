"""pi-H3 (2/4-step DX + DWD pixel head) adapter validation, loading, scheduling, and decode helpers."""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import json
import math
import os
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


def apply_pi_h3_adapter(
    model_patcher: Any,
    adapter_path: str | Path,
    *,
    strength: float = 1.0,
    steps: int = 4,
    enable_dwd: bool = True,
    comfyui_root: str | Path | None = None,
) -> tuple[Any, PiH3Contract]:
    """Patch a MiniMax-H3 ModelPatcher with a pi-H3 adapter (+ optional DWD pixel head).

    Routes LoRA keys through ComfyUI's ModelPatcher (hitting OrbitX2V's zero-repack native bypass
    for quantized layers) and non-LoRA weights through ComfyUI 'set' patches.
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
