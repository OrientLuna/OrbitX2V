"""Heterogeneous pruned + SVDQuant MiniMax-H3 UNET loader."""

from __future__ import annotations

from contextlib import nullcontext
import importlib.metadata
import inspect
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil
import torch


MIN_COMFY_KITCHEN_W3A8_VERSION = (0, 2, 42)


def _parse_version_tuple(ver: str) -> tuple[int, ...]:
    nums = [int(m) for m in re.findall(r"\d+", ver.split("+", 1)[0].split("-", 1)[0])]
    return tuple(nums[:3]) if nums else (0, 0, 0)


def _metadata_uses_w3a8_int8(metadata: dict[str, Any] | None) -> bool:
    if not metadata:
        return False
    qmeta_raw = metadata.get("_quantization_metadata")
    if isinstance(qmeta_raw, str):
        try:
            qmeta = json.loads(qmeta_raw)
        except Exception:
            qmeta = None
        if isinstance(qmeta, dict):
            layers = qmeta.get("layers", {})
            if isinstance(layers, dict) and any(
                isinstance(spec, dict) and spec.get("format") == "w3a8_int8"
                for spec in layers.values()
            ):
                return True
    elif isinstance(qmeta_raw, dict):
        layers = qmeta_raw.get("layers", {})
        if isinstance(layers, dict) and any(
            isinstance(spec, dict) and spec.get("format") == "w3a8_int8"
            for spec in layers.values()
        ):
            return True

    quant_raw = metadata.get("quantization")
    if isinstance(quant_raw, str) and "w3a8_int8" in quant_raw:
        return True
    return False


def validate_w3a8_int8_runtime(metadata: dict[str, Any] | None, unet_path: str = "") -> None:
    """Fail fast with a bilingual upgrade hint when a checkpoint uses `w3a8_int8` on an older ComfyUI/comfy-kitchen."""
    if not _metadata_uses_w3a8_int8(metadata):
        return

    has_comfy_algo = False
    try:
        import comfy.quant_ops

        has_comfy_algo = "w3a8_int8" in getattr(comfy.quant_ops, "QUANT_ALGOS", {})
    except Exception:
        has_comfy_algo = False

    ck_ver_str = None
    ck_ok = False
    try:
        ck_ver_str = importlib.metadata.version("comfy-kitchen")
        ck_ok = _parse_version_tuple(ck_ver_str) >= MIN_COMFY_KITCHEN_W3A8_VERSION
    except Exception:
        ck_ok = False

    if has_comfy_algo and ck_ok:
        return

    min_ver = ".".join(str(x) for x in MIN_COMFY_KITCHEN_W3A8_VERSION)
    ckpt_label = Path(unet_path).name if unet_path else "checkpoint"
    raise RuntimeError(
        f"[{ckpt_label}] This checkpoint contains `w3a8_int8` (8-entry codebook) quantized layers, "
        f"which require ComfyUI supporting `w3a8_int8` AND `comfy-kitchen>={min_ver}`.\n"
        f"Detected runtime: comfy.quant_ops.QUANT_ALGOS['w3a8_int8']={has_comfy_algo}, "
        f"comfy-kitchen={ck_ver_str or 'not installed'}.\n"
        f"[中文提示] 该权重包含 128 层 `w3a8_int8`（8 项 codebook）量化层，旧版 ComfyUI 与 comfy-kitchen<=0.2.40 "
        f"不支持并会在后续报 `Unsupported quantization format: w3a8_int8` 或 `codebook must have shape (16,), got (8,)`。\n"
        f"请先升级后重试：\n"
        f"  1) 将 ComfyUI 更新至支持 `w3a8_int8` 的版本；\n"
        f"  2) 执行 `pip install -U \"comfy-kitchen>={min_ver}\"`"
        f"（Windows 整合包：`python_embeded\\\\python.exe -m pip install -U \"comfy-kitchen>={min_ver}\"`）。"
    )


def validate_h3_checkpoint_runtime(
    header_or_keys: Mapping[str, Any] | None,
    metadata: dict[str, Any] | None,
    unet_path: str = "",
) -> None:
    """Fail fast on checkpoints requiring newer ComfyUI/comfy-kitchen ops (w3a8_int8, adaln_curve_grid, int8_convrot)."""
    validate_w3a8_int8_runtime(metadata, unet_path)
    ckpt_label = Path(unet_path).name if unet_path else "checkpoint"
    keys = set(header_or_keys.keys()) if header_or_keys else set()
    meta = metadata or {}

    # 1. AdaLN curve grid (e.g. l1ngzi HiFi / MATLOWAI / H3-Image) requires ComfyUI >= 0.31 MiniMaxH3Model support
    cfg_raw = str(meta.get("config", ""))
    needs_adaln_curve = (
        any(k == "adaln_t_table" or k.endswith(".adaln_t_table") for k in keys)
        or "h3_adaln_grid_size" in meta
        or "adaln_curve_grid" in cfg_raw
    )
    if needs_adaln_curve:
        try:
            import comfy.ldm.minimax.model as mm_model

            mm_cls = getattr(mm_model, "MiniMaxH3Model", None)
            if mm_cls is not None:
                params = inspect.signature(mm_cls.__init__).parameters
                if "adaln_curve_grid" not in params:
                    raise RuntimeError(
                        f"[{ckpt_label}] Checkpoint uses `adaln_t_table` / `adaln_curve_grid`, "
                        "which requires ComfyUI >= 0.31 (`MiniMaxH3Model(..., adaln_curve_grid=...)`).\n"
                        f"[中文提示] 该权重使用 AdaLN 曲线表 (`adaln_curve_grid`)，需要更新 ComfyUI 至 >= 0.31 版本。"
                    )
        except ImportError:
            import comfy

            if getattr(comfy, "__file__", None):
                raise RuntimeError(
                    f"[{ckpt_label}] Checkpoint uses `adaln_t_table`, but `comfy.ldm.minimax.model` is unavailable. "
                    "Please upgrade ComfyUI >= 0.31."
                )

    # 2. ComfyUI int8_convrot (.comfy_quant + ConvRot INT8) requires TensorWiseINT8Layout / int8_tensorwise
    h3_q = str(meta.get("h3_quantization", "")).lower()
    needs_convrot = (
        any(k.endswith(".comfy_quant") for k in keys)
        or "convrot-int8" in h3_q
        or "int8_convrot" in h3_q
    )
    if needs_convrot:
        try:
            import comfy.quant_ops as qops

            algos = getattr(qops, "QUANT_ALGOS", {})
            has_i8 = ("int8_tensorwise" in algos) or hasattr(qops, "TensorWiseINT8Layout")
            if not has_i8:
                raise RuntimeError(
                    f"[{ckpt_label}] Checkpoint uses `int8_convrot` (`comfy_quant`), "
                    "which requires ComfyUI >= 0.27 with `TensorWiseINT8Layout` / `int8_tensorwise` support.\n"
                    "[中文提示] 该权重使用 ComfyUI `int8_convrot`（ConvRot INT8），请将 ComfyUI 升级至 >= 0.27 版本。"
                )
        except ImportError:
            pass


@dataclass
class SVDQuantLoRAReport:
    """Summary of runtime LoRA attachment across plain and SVDQuantBypassLinear modules."""

    matched_keys: int
    svdquant_wrapped_hits: int
    standard_module_hits: int
    total_lora_modules: int
    unmatched_keys: list[str]
    wrapped_modules_newly_adapted: int


class SVDQuantBypassLinear(torch.nn.Module):
    """Frozen quantized base linear + BF16 low-rank SVDQuant bypass + dynamic LoRA adapters (zero repack)."""

    comfy_force_forward = True

    def __init__(
        self,
        base: torch.nn.Module,
        lora_A: torch.Tensor | None = None,
        lora_B: torch.Tensor | None = None,
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.base = base
        self.scale = float(scale)
        if lora_A is not None and lora_B is not None:
            self.lora_A: torch.nn.Parameter | None = torch.nn.Parameter(
                lora_A.to(torch.bfloat16).contiguous(), requires_grad=False
            )
            self.lora_B: torch.nn.Parameter | None = torch.nn.Parameter(
                lora_B.to(torch.bfloat16).contiguous(), requires_grad=False
            )
        else:
            self.lora_A = None
            self.lora_B = None
        # Each dynamic LoRA adapter: (down[r, in], up[out_or_slice, r], eff_scale, out_slice=(start, length)|None)
        self._lora_adapters: list[tuple[torch.Tensor, torch.Tensor, float, tuple[int, int] | None]] = []

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    @property
    def lora_adapter_count(self) -> int:
        return len(self._lora_adapters)

    def add_lora_adapter(
        self,
        down: torch.Tensor,
        up: torch.Tensor,
        *,
        alpha: float | None = None,
        strength: float = 1.0,
        out_slice: tuple[int, int] | None = None,
        swap_halves: bool = False,
    ) -> None:
        """Attach a runtime LoRA branch without modifying or repacking quantized `self.base`."""
        rank = int(down.shape[0])
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got shape {tuple(down.shape)}")
        if int(down.shape[1]) != int(self.in_features):
            raise ValueError(
                f"LoRA in_features mismatch: adapter down={tuple(down.shape)} vs module in_features={int(self.in_features)}"
            )
        if out_slice is not None:
            start, length = int(out_slice[0]), int(out_slice[1])
            if start < 0 or length <= 0 or start + length > int(self.out_features):
                raise ValueError(
                    f"LoRA out_slice={out_slice} out of bounds for module out_features={int(self.out_features)}"
                )
            expected_out = length
        else:
            expected_out = int(self.out_features)
        if int(up.shape[0]) != expected_out or int(up.shape[1]) != rank:
            raise ValueError(
                f"LoRA out_features/rank mismatch: adapter up={tuple(up.shape)} vs expected=({expected_out}, {rank})"
            )
        up_t = up.detach().to(torch.bfloat16).contiguous()
        if swap_halves:
            half = up_t.shape[0] // 2
            up_t = torch.cat([up_t[half:], up_t[:half]], dim=0).contiguous()
        down_t = down.detach().to(torch.bfloat16).contiguous()
        base_w = getattr(self.base, "weight", None)
        if isinstance(base_w, torch.Tensor):
            target_dev = base_w.device
            if down_t.device != target_dev:
                down_t = down_t.to(device=target_dev)
            if up_t.device != target_dev:
                up_t = up_t.to(device=target_dev)
        eff_scale = float(strength) * (float(alpha) / float(rank) if alpha is not None else 1.0)
        self._lora_adapters.append((down_t, up_t, eff_scale, out_slice))

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse=recurse)
        if self._lora_adapters:
            self._lora_adapters = [
                (fn(down_raw), fn(up_raw), eff_scale, slc)
                for down_raw, up_raw, eff_scale, slc in self._lora_adapters
            ]
        return self

    def clear_lora_adapters(self) -> int:
        n = len(self._lora_adapters)
        self._lora_adapters.clear()
        return n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev_ctx = (
            torch.cuda.device(x.device)
            if (x.is_cuda and x.device.index is not None and torch.cuda.current_device() != x.device.index)
            else nullcontext()
        )
        with dev_ctx:
            out = self.base(x)
            x_2d = x.reshape(-1, x.shape[-1])
            out_2d = out.reshape(-1, out.shape[-1])
            if self.lora_A is not None and self.lora_B is not None:
                a = (
                    self.lora_A
                    if (self.lora_A.device == x.device and self.lora_A.dtype == x.dtype)
                    else self.lora_A.to(device=x.device, dtype=x.dtype)
                )
                b = (
                    self.lora_B
                    if (self.lora_B.device == x.device and self.lora_B.dtype == x.dtype)
                    else self.lora_B.to(device=x.device, dtype=x.dtype)
                )
                out_2d.addmm_(x_2d @ a.t(), b.t(), alpha=self.scale)
            for down_raw, up_raw, eff_scale, slc in self._lora_adapters:
                a = down_raw if (down_raw.device == x.device and down_raw.dtype == x.dtype) else down_raw.to(device=x.device, dtype=x.dtype)
                b = up_raw if (up_raw.device == x.device and up_raw.dtype == x.dtype) else up_raw.to(device=x.device, dtype=x.dtype)
                h = x_2d @ a.t()
                if slc is None:
                    out_2d.addmm_(h, b.t(), alpha=eff_scale)
                else:
                    start, length = slc
                    out_2d[:, start : start + length].addmm_(h, b.t(), alpha=eff_scale)
            return out_2d.view_as(out) if out_2d.data_ptr() != out.data_ptr() else out


def _is_rotational_storage(file_path: str | Path) -> bool:
    """Return True when file_path resides on a rotational HDD (sysfs queue/rotational == 1)."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        st = os.stat(file_path)
    except OSError:
        return False
    dev_id = f"{os.major(st.st_dev)}:{os.minor(st.st_dev)}"
    sys_blk = Path("/sys/dev/block") / dev_id
    candidates = [sys_blk / "queue" / "rotational"]
    try:
        candidates.append(sys_blk.resolve() / ".." / "queue" / "rotational")
    except OSError:
        pass
    for cand in candidates:
        try:
            if cand.is_file():
                return cand.read_text(encoding="utf-8").strip() == "1"
        except OSError:
            continue
    return False


def _should_drop_page_cache(file_path: str | Path) -> bool:
    """Drop safetensors OS page cache on tight-memory / cgroup hosts while preserving warm cache on high-RAM hosts."""
    try:
        file_bytes = os.path.getsize(file_path)
    except OSError:
        return False
    avail_bytes = int(psutil.virtual_memory().available)
    try:
        from ..hardware import read_cgroup_available_mb

        cg_avail_mb = read_cgroup_available_mb()
        if cg_avail_mb is not None:
            avail_bytes = min(avail_bytes, int(float(cg_avail_mb) * (1024**2)))
    except Exception:
        pass
    if _is_rotational_storage(file_path):
        # Preserve HDD page cache aggressively to avoid slow mechanical re-reads unless RAM is critically tight.
        return avail_bytes < (file_bytes + 4 * (1024**3))
    return avail_bytes < (file_bytes * 2 + 8 * (1024**3))


def _should_use_parallel_loader(file_path: str | Path, parallel_workers: int) -> bool:
    """Use parallel anonymous-copy mmap loader only on non-rotational disks with aimdo off and ample RAM."""
    if not str(file_path).endswith(".safetensors") or int(parallel_workers) <= 1:
        return False
    if _is_rotational_storage(file_path):
        return False
    try:
        import comfy.memory_management as cmm

        if bool(getattr(cmm, "aimdo_enabled", False)):
            return False
    except Exception:
        pass
    return not _should_drop_page_cache(file_path)


def load_pruned_diffusion_model(
    unet_path: str | Path,
    model_options: dict[str, Any] | None = None,
    disable_dynamic: bool = False,
    parallel_workers: int = 8,
):
    """Load heterogeneous block-pruned / mix-precision / SVDQuant dense or third-party DiT UNET."""
    import comfy.model_detection
    import comfy.model_management
    import comfy.model_patcher
    import comfy.ops
    import comfy.storage
    import comfy.utils
    from ..plugins.model_registry import detect_model_family, inspect_state_dict_signature
    from .parallel_loader import load_safetensors_parallel, read_safetensors_header

    unet_path = str(unet_path)
    model_options = dict(model_options or {})
    header_dict: dict[str, Any] | None = None
    if unet_path.endswith(".safetensors"):
        try:
            header_dict, _ = read_safetensors_header(unet_path)
            header_meta = header_dict.get("__metadata__")
        except Exception:
            header_dict = None
            header_meta = None
        validate_h3_checkpoint_runtime(header_dict, header_meta, unet_path)

    use_parallel = _should_use_parallel_loader(unet_path, int(parallel_workers))
    if use_parallel:
        sd, metadata = load_safetensors_parallel(unet_path, max_workers=int(parallel_workers))
    else:
        sd, metadata = comfy.utils.load_torch_file(unet_path, return_metadata=True)
    if use_parallel and unet_path.endswith(".safetensors") and _should_drop_page_cache(unet_path):
        from ..pinned_memory import fadvise_dontneed

        fadvise_dontneed(unet_path)
    validate_h3_checkpoint_runtime(sd, metadata, unet_path)

    dtype = model_options.get("dtype", None)
    custom_operations = model_options.get("custom_operations", None)
    if custom_operations is None:
        sd, metadata = comfy.utils.convert_old_quants(sd, "", metadata=metadata)

    diffusion_model_prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)
    temp_sd = comfy.utils.state_dict_prefix_replace(sd, {diffusion_model_prefix: ""}, filter_keys=True)
    if len(temp_sd) > 0:
        sd = temp_sd
        if custom_operations is None:
            sd, metadata = comfy.utils.convert_old_quants(sd, "", metadata=metadata)

    # Extract optional SVDQuant low-rank bypass weights (.lora_A / .lora_B) before model_config detection/load
    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k in list(sd.keys()):
        if k.endswith(".lora_A"):
            lora_pairs.setdefault(k[:-7], {})["A"] = sd.pop(k)
        elif k.endswith(".lora_B"):
            lora_pairs.setdefault(k[:-7], {})["B"] = sd.pop(k)
    svd_scale = 1.0
    svd_key = next(
        (k for k in ("orbit_x2v_svdquant", "orbitx2v_svdquant", "orient_svdquant", "svdquant") if metadata and k in metadata),
        "orient_svdquant",
    )
    if metadata and svd_key in metadata:
        try:
            svd_meta = json.loads(metadata[svd_key])
            svd_scale = float(svd_meta.get("alpha", 16.0)) / float(svd_meta.get("rank", 16))
        except Exception:
            svd_scale = 1.0

    parameters = comfy.utils.calculate_parameters(sd)
    weight_dtype = comfy.utils.weight_dtype(sd)

    load_device = model_options.get("load_device", comfy.model_management.get_torch_device())
    model_config = comfy.model_detection.model_config_from_unet(sd, "", metadata=metadata)
    if model_config is None:
        raise ValueError(f"Could not detect MiniMaxH3 config for {unet_path}")

    offload_device = model_options.get("offload_device", comfy.model_management.unet_offload_device())
    unet_weight_dtype = list(model_config.supported_inference_dtypes)
    if model_config.quant_config is not None:
        weight_dtype = None

    if dtype is None:
        unet_dtype = comfy.model_management.unet_dtype(
            model_params=parameters, supported_dtypes=unet_weight_dtype, weight_dtype=weight_dtype
        )
    else:
        unet_dtype = dtype

    if model_config.quant_config is not None:
        manual_cast_dtype = comfy.model_management.unet_manual_cast(
            None, load_device, model_config.supported_inference_dtypes
        )
    else:
        manual_cast_dtype = comfy.model_management.unet_manual_cast(
            unet_dtype, load_device, model_config.supported_inference_dtypes
        )
    model_config.set_inference_dtype(unet_dtype, manual_cast_dtype, device=load_device)

    if custom_operations is not None:
        model_config.custom_operations = custom_operations

    # Ensure unpruned TokenRefiner retains its true dimensions even if blocks.0 was pruned
    head_dim = model_config.unet_config.get("attention_head_dim", 128)
    tr_fc1 = sd.get("token_refiner.blocks.0.mlp.fc1.weight")
    if tr_fc1 is not None:
        model_config.unet_config["ffn_hidden_size"] = tr_fc1.shape[0] // 2
    tr_qkv = sd.get("token_refiner.blocks.0.attn.qkv_proj.weight")
    if tr_qkv is not None:
        model_config.unet_config["num_attention_heads"] = tr_qkv.shape[0] // (3 * head_dim)

    sig = inspect_state_dict_signature(sd, metadata)
    family_plugin, _ = detect_model_family(sig)

    model = model_config.get_model(sd, "")

    # Rebuild any heterogeneous pruned submodules via the detected ModelFamilyPlugin
    dm = model.diffusion_model
    if hasattr(dm, "blocks"):
        if model_config.custom_operations is None:
            fp8 = model_config.optimizations.get("fp8", False)
            ops = comfy.ops.pick_operations(
                model_config.unet_config.get("dtype", None),
                model.manual_cast_dtype,
                fp8_optimizations=fp8,
                model_config=model_config,
            )
        else:
            ops = model_config.custom_operations

        rebuilt = family_plugin.rebuild_heterogeneous_blocks(dm, sd, model_config, ops)
        dm.requires_grad_(False)
        dm.eval()
        comfy.model_management.archive_model_dtypes(dm)
        if rebuilt:
            logging.info(
                f"OrbitX2VLoadH3UNET [{family_plugin.family_id}] rebuilt {rebuilt} heterogeneous submodules in {unet_path}"
            )

    ModelPatcher = comfy.model_patcher.ModelPatcher if disable_dynamic else comfy.model_patcher.CoreModelPatcher
    model_patcher = ModelPatcher(
        model,
        load_device=load_device,
        offload_device=offload_device,
        fast_disk=comfy.storage.state_dict_fast_disk(sd),
    )
    if not comfy.model_management.is_device_cpu(offload_device):
        model.to(offload_device)
    model.load_model_weights(sd, "", assign=model_patcher.is_dynamic())
    if len(sd) > 0:
        raise RuntimeError(f"Left over unconsumed keys in {unet_path}: {list(sd.keys())[:10]}")
    if lora_pairs and hasattr(dm, "blocks"):
        wrapped_n = 0
        for mod_name, pair in lora_pairs.items():
            if "A" not in pair or "B" not in pair:
                raise RuntimeError(f"Incomplete SVDQuant LoRA pair for {mod_name}: {list(pair.keys())}")
            parts = mod_name.split(".")
            parent: Any = dm
            for p in parts[:-1]:
                parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
            attr = parts[-1]
            orig = getattr(parent, attr)
            setattr(parent, attr, SVDQuantBypassLinear(orig, pair["A"], pair["B"], scale=svd_scale))
            wrapped_n += 1
        comfy.model_management.archive_model_dtypes(dm)
        model_patcher.size = comfy.model_management.module_size(model)
        logging.info(f"OrbitX2VLoadH3UNET attached {wrapped_n} SVDQuant bypasses (scale={svd_scale}) for {unet_path}")
    return model_patcher


def _iter_linear_targets(dm: torch.nn.Module) -> dict[str, torch.nn.Module]:
    """Return mapping `module_path -> module` for leaf Linear / Quantized / SVDQuantBypassLinear layers."""
    targets: dict[str, torch.nn.Module] = {}
    for name, mod in dm.named_modules():
        if not name:
            continue
        if isinstance(mod, SVDQuantBypassLinear) or (
            hasattr(mod, "in_features") and hasattr(mod, "out_features") and hasattr(mod, "weight")
            and "SVDQuantBypassLinear" not in type(mod).__name__
            and not name.endswith(".base")
        ):
            # Skip sub-children inside an already recorded SVDQuantBypassLinear
            if any(name.startswith(prev + ".") for prev in targets):
                continue
            targets[name] = mod
    return targets


def build_svdquant_lora_key_map(
    model_or_dm: Any,
) -> dict[str, tuple[str, tuple[int, int] | None, bool]]:
    """Build LoRA key -> (module_path, out_slice, swap_halves) map via registered LoRAMapperPlugin instances."""
    from ..plugins.model_registry import build_lora_key_map_from_plugins

    return build_lora_key_map_from_plugins(model_or_dm)


def _extract_lora_pairs(lora_sd: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    """Group `<base>.{lora_A,lora_down}[.weight]`, `<base>.{lora_B,lora_up}[.weight]`, `<base>.alpha`."""
    grouped: dict[str, dict[str, Any]] = {}
    for k, t in lora_sd.items():
        base = None
        role = None
        for suf, r in (
            (".lora_A.weight", "A"),
            (".lora_down.weight", "A"),
            (".lora_A", "A"),
            (".lora_down", "A"),
            (".lora_B.weight", "B"),
            (".lora_up.weight", "B"),
            (".lora_B", "B"),
            (".lora_up", "B"),
            (".alpha", "alpha"),
        ):
            if k.endswith(suf):
                base = k[: -len(suf)]
                role = r
                break
        if base is None or role is None:
            continue
        entry = grouped.setdefault(base, {})
        entry[role] = float(t.item()) if role == "alpha" else t
    return grouped


def apply_lora_to_svdquant_model(
    model_patcher_or_dm: Any,
    lora_sd: dict[str, torch.Tensor],
    *,
    strength_model: float = 1.0,
    log_unmatched: bool = False,
) -> SVDQuantLoRAReport:
    """Attach a LoRA state dict cleanly onto both SVDQuantBypassLinear and quantized/plain Linear layers."""
    dm = getattr(getattr(model_patcher_or_dm, "model", model_patcher_or_dm), "diffusion_model", model_patcher_or_dm)
    if hasattr(dm, "diffusion_model"):
        dm = dm.diffusion_model

    key_map = build_svdquant_lora_key_map(dm)
    pairs = _extract_lora_pairs(lora_sd)
    targets = _iter_linear_targets(dm)

    matched = 0
    svd_hits = 0
    std_hits = 0
    newly_wrapped = 0
    unmatched: list[str] = []

    for lora_base, pair in pairs.items():
        if "A" not in pair or "B" not in pair:
            unmatched.append(lora_base)
            continue
        spec = key_map.get(lora_base)
        if spec is None:
            unmatched.append(lora_base)
            continue

        mod_path, out_slice, swap_halves = spec
        mod = targets.get(mod_path)
        if mod is None:
            unmatched.append(lora_base)
            continue

        down_t, up_t = pair["A"], pair["B"]
        exp_out = int(out_slice[1]) if out_slice is not None else int(mod.out_features)
        if int(down_t.shape[1]) != int(mod.in_features) or int(up_t.shape[0]) != exp_out:
            raise ValueError(
                f"LoRA shape mismatch for '{lora_base}' -> '{mod_path}': "
                f"adapter=(out={int(up_t.shape[0])}, in={int(down_t.shape[1])}) vs "
                f"module=(out={exp_out}, in={int(mod.in_features)}). "
                "Pruned checkpoints require matching pruned LoRA weights or an unpruned control checkpoint."
            )

        was_svdq = isinstance(mod, SVDQuantBypassLinear) and (mod.lora_A is not None)
        if not isinstance(mod, SVDQuantBypassLinear):
            parts = mod_path.split(".")
            parent: Any = dm
            for p in parts[:-1]:
                parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
            wrapped = SVDQuantBypassLinear(mod, lora_A=None, lora_B=None, scale=1.0)
            setattr(parent, parts[-1], wrapped)
            targets[mod_path] = wrapped
            mod = wrapped
            newly_wrapped += 1

        mod.add_lora_adapter(
            pair["A"],
            pair["B"],
            alpha=pair.get("alpha"),
            strength=float(strength_model),
            out_slice=out_slice,
            swap_halves=swap_halves,
        )
        matched += 1
        if was_svdq:
            svd_hits += 1
        else:
            std_hits += 1

    if log_unmatched and unmatched:
        logging.warning(f"apply_lora_to_svdquant_model unmatched LoRA keys ({len(unmatched)}): {unmatched[:10]}")

    return SVDQuantLoRAReport(
        matched_keys=matched,
        svdquant_wrapped_hits=svd_hits,
        standard_module_hits=std_hits,
        total_lora_modules=len(pairs),
        unmatched_keys=unmatched,
        wrapped_modules_newly_adapted=newly_wrapped,
    )


def clear_svdquant_lora_adapters(model_patcher_or_dm: Any) -> int:
    """Remove all dynamic runtime LoRA adapters attached to SVDQuantBypassLinear modules."""
    dm = getattr(getattr(model_patcher_or_dm, "model", model_patcher_or_dm), "diffusion_model", model_patcher_or_dm)
    if hasattr(dm, "diffusion_model"):
        dm = dm.diffusion_model
    removed = 0
    for mod in dm.modules():
        if isinstance(mod, SVDQuantBypassLinear):
            removed += mod.clear_lora_adapters()
    return removed
