"""Heterogeneous pruned + SVDQuant MiniMax-H3 UNET loader."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
import contextvars
import importlib.metadata
import inspect
import json
import logging
import math
import os
import re
import sys
import threading
import weakref
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import Any, Literal

import psutil
import torch


MIN_COMFY_KITCHEN_W3A8_VERSION = (0, 2, 42)


from .loader_core import (
    _is_rotational_storage,
    _metadata_uses_w3a8_int8,
    _parse_version_tuple,
    _resolve_mountinfo_device,
    _should_drop_page_cache,
    detect_storage_kind,
)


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
        f"[中文提示] 该权重包含 `w3a8_int8`（8 项 codebook）量化层，旧版 ComfyUI 与 comfy-kitchen<=0.2.40 "
        f"不支持并会在后续报 `Unsupported quantization format: w3a8_int8` 或 `codebook must have shape (16,), got (8,)`。\n"
        f"请先升级后重试：\n"
        f"  1) 将 ComfyUI 更新至支持 `w3a8_int8` 的版本；\n"
        f"  2) 执行 `pip install -U \"comfy-kitchen>={min_ver}\"`"
        f"（Windows 整合包：`python_embeded\\\\python.exe -m pip install -U \"comfy-kitchen>={min_ver}\"`）。"
    )


def validate_nvfp4_runtime(
    header_or_keys: Mapping[str, Any] | None,
    metadata: dict[str, Any] | None,
    unet_path: str = "",
    *,
    device: Any = None,
) -> None:
    """Validate comfy-kitchen NVFP4 support for NVFP4 diffusion checkpoints and warn on non-Blackwell GPUs."""
    keys = set(header_or_keys.keys()) if header_or_keys else set()
    meta = metadata or {}
    ckpt_label = Path(unet_path).name if unet_path else "checkpoint"

    def _is_uint8_entry(k: str) -> bool:
        if not header_or_keys:
            return False
        v = header_or_keys.get(k)
        if isinstance(v, Mapping):
            return str(v.get("dtype", "")).upper() in ("U8", "UINT8")
        if torch.is_tensor(v):
            return v.dtype == torch.uint8
        return False

    has_nvfp4_weights = any(k.endswith("._nvfp4_weight") for k in keys) or any(
        k.endswith(".weight_scale_2") and _is_uint8_entry(k[: -len(".weight_scale_2")] + ".weight")
        for k in keys
    )
    qmeta_raw = meta.get("_quantization_metadata")
    if not has_nvfp4_weights and isinstance(qmeta_raw, (str, Mapping)):
        try:
            qmeta = json.loads(qmeta_raw) if isinstance(qmeta_raw, str) else qmeta_raw
        except Exception:
            qmeta = None
        if isinstance(qmeta, Mapping):
            layers = qmeta.get("layers", {})
            if isinstance(layers, Mapping):
                has_nvfp4_weights = any(
                    isinstance(spec, Mapping) and "nvfp4" in str(spec.get("format", "")).lower()
                    for spec in layers.values()
                )
    if not has_nvfp4_weights:
        return

    try:
        from comfy_kitchen.tensor import QuantizedTensor  # noqa: F401
        from comfy_kitchen.tensor.nvfp4 import TensorCoreNVFP4Layout  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            f"[{ckpt_label}] Checkpoint contains NVFP4 quantized layers (`._nvfp4_weight` / `TensorCoreNVFP4Layout`), "
            f"which require `comfy-kitchen` with NVFP4 support.\n"
            f"[中文提示] 该权重包含 Blackwell NVFP4 量化层，需要安装支持 `TensorCoreNVFP4Layout` 的 `comfy-kitchen`。"
        ) from exc

    try:
        from ..backends.runtime import KernelDispatcher

        if torch.cuda.is_available() and getattr(torch.version, "hip", None) is None:
            cc = KernelDispatcher._cuda_compute_capability(device)
            if cc is not None and cc < (10, 0):
                logging.warning(
                    "[%s] NVFP4 checkpoint loaded on SM %d.%d (< SM 10.0 Blackwell); falling back to dequantized linear (slower). "
                    "[中文提示] 当前显卡为 SM %d.%d（非 Blackwell SM 10.0+），NVFP4 将回退到反量化线性路径。",
                    ckpt_label, cc[0], cc[1], cc[0], cc[1],
                )
    except Exception:
        pass


def validate_h3_checkpoint_runtime(
    header_or_keys: Mapping[str, Any] | None,
    metadata: dict[str, Any] | None,
    unet_path: str = "",
) -> None:
    """Fail fast on checkpoints requiring newer ComfyUI/comfy-kitchen ops (w3a8_int8, adaln_curve_grid, int8_convrot, nvfp4)."""
    validate_w3a8_int8_runtime(metadata, unet_path)
    validate_nvfp4_runtime(header_or_keys, metadata, unet_path)
    audit = audit_h3_state_dict_compatibility(header_or_keys, metadata, unet_path)
    if audit.unrecognized_quant_keys:
        ckpt_label_audit = Path(unet_path).name if unet_path else "checkpoint"
        raise RuntimeError(
            f"[{ckpt_label_audit}] Unrecognized quantization metadata entries: {audit.unrecognized_quant_keys[:5]}. "
            "Refusing silent strict=False weight drop."
        )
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
            try:
                import comfy

                if getattr(comfy, "__file__", None):
                    raise RuntimeError(
                        f"[{ckpt_label}] Checkpoint uses `adaln_t_table`, but `comfy.ldm.minimax.model` is unavailable. "
                        "Please upgrade ComfyUI >= 0.31."
                    )
            except ImportError:
                pass

    # 2. ComfyUI int8_convrot (.comfy_quant / _quantization_metadata -> int8_tensorwise) requires TensorWiseINT8Layout
    h3_q = str(meta.get("h3_quantization", "")).lower()
    has_comfy_quant = any(k.endswith(".comfy_quant") for k in keys)
    has_int8_tensorwise = False
    qmeta_raw = meta.get("_quantization_metadata")
    if isinstance(qmeta_raw, (str, Mapping)):
        try:
            qmeta = json.loads(qmeta_raw) if isinstance(qmeta_raw, str) else qmeta_raw
        except Exception:
            qmeta = None
        if isinstance(qmeta, Mapping):
            layers = qmeta.get("layers", {})
            if isinstance(layers, Mapping):
                for spec in layers.values():
                    if isinstance(spec, Mapping):
                        fmt = str(spec.get("format", "")).lower()
                        if "int8_tensorwise" in fmt or "int8_convrot" in fmt or "convrot-int8" in fmt:
                            has_int8_tensorwise = True
                            break
    if not has_int8_tensorwise and has_comfy_quant and header_or_keys:
        decoded_any_comfy_quant = False
        saw_dtype = False
        saw_i8 = False
        for k, v in header_or_keys.items():
            if k.endswith(".comfy_quant") and torch.is_tensor(v):
                decoded_any_comfy_quant = True
                try:
                    raw = bytes(v.detach().cpu().to(torch.uint8).tolist()).decode("utf-8", errors="ignore")
                    obj = json.loads(raw) if raw.strip() else {}
                    fmt = str(obj.get("format", "")).lower()
                    if "int8_tensorwise" in fmt or "int8_convrot" in fmt:
                        has_int8_tensorwise = True
                        break
                except Exception:
                    pass
            elif isinstance(v, Mapping) and "dtype" in v:
                saw_dtype = True
                if str(v.get("dtype", "")).upper() in ("I8", "INT8"):
                    saw_i8 = True
            elif torch.is_tensor(v):
                saw_dtype = True
                if v.dtype == torch.int8:
                    saw_i8 = True
        if not has_int8_tensorwise and not decoded_any_comfy_quant and (saw_i8 or not saw_dtype):
            # Header-only / metadata-less .comfy_quant check: skip known non-tensorwise formats
            has_other_quant = any(
                k.endswith((".weight_codebook", ".weight_s_rel", ".weight_scale_2"))
                or "fp8" in k.lower()
                or "nvfp4" in k.lower()
                or any(tok in str(meta).lower() for tok in ("w3a8_int8", "asym_w4a8_int8", "nvfp4", "fp8"))
                for k in keys
            )
            if not has_other_quant:
                has_int8_tensorwise = True
    needs_convrot = (
        "convrot-int8" in h3_q
        or "int8_convrot" in h3_q
        or has_int8_tensorwise
    )
    if needs_convrot:
        try:
            import comfy.quant_ops as qops

            algos = getattr(qops, "QUANT_ALGOS", {})
            has_i8 = ("int8_tensorwise" in algos) and bool(getattr(qops, "_CK_AVAILABLE", True))
            if not has_i8:
                raise RuntimeError(
                    f"[{ckpt_label}] Checkpoint uses `int8_convrot` (`int8_tensorwise`), "
                    "which requires ComfyUI >= 0.27 with `comfy-kitchen` & `TensorWiseINT8Layout` support.\n"
                    "[中文提示] 该权重使用 ComfyUI `int8_convrot`（ConvRot INT8），请将 ComfyUI 升级至 >= 0.27 并安装 comfy-kitchen。"
                )
        except ImportError:
            try:
                import comfy

                if getattr(comfy, "__file__", None):
                    raise RuntimeError(
                        f"[{ckpt_label}] Checkpoint uses `int8_convrot`, but `comfy.quant_ops` is unavailable. "
                        "Please upgrade ComfyUI >= 0.27."
                    )
            except ImportError:
                pass


from .canonical_keys import (
    KeyConflictError,
    KeyRemapPlan,
    detect_outer_transformer_prefix,
    resolve_family_key_rules,
    resolve_module_path,
    strip_checkpoint_prefix,
)
from .checkpoint_audit import (
    LoadConsumptionAudit,
    StrictLoadAudit,
    audit_checkpoint_header,
    finalize_load_audit,
)


def audit_h3_state_dict_compatibility(
    header_or_keys: Mapping[str, Any] | None,
    metadata: Mapping[str, Any] | None,
    ckpt_path: str | Path = "",
) -> StrictLoadAudit:
    """Audit block topology, AdaLN curve tables, community modules, and quant metadata across DiT checkpoints."""
    return audit_checkpoint_header(header_or_keys, metadata, ckpt_path)


@dataclass
class SVDQuantLoRAReport:
    """Summary of runtime LoRA attachment across plain and SVDQuantBypassLinear modules."""

    matched_keys: int
    svdquant_wrapped_hits: int
    standard_module_hits: int
    total_lora_modules: int
    unmatched_keys: list[str]
    wrapped_modules_newly_adapted: int
    adapter_formats: dict[str, int] = field(default_factory=dict)
    dora_keys: list[str] = field(default_factory=list)
    consumed_sd_keys: list[str] = field(default_factory=list)


@dataclass
class SVDQuantFusionReport:
    """Summary of truncated-SVD fusion of SVDQuant bypass pairs and dynamic LoRA adapters."""

    fused_layers: int
    rank: int
    mean_cos: float
    min_cos: float
    mean_rel_l2: float
    cleared_adapters: int


class LoRARequestContext:
    """Task/context-scoped dynamic LoRA/delta/override container for read-only shared SVDQuant models."""

    def __init__(self, *, inherit_module_adapters: bool = False) -> None:
        self.inherit_module_adapters = bool(inherit_module_adapters)
        self._entries: dict[int, tuple[weakref.ref[SVDQuantBypassLinear], dict[str, Any]]] = {}

    def _entry(self, module: SVDQuantBypassLinear) -> dict[str, Any]:
        key = id(module)
        cur = self._entries.get(key)
        if cur is not None and cur[0]() is module:
            return cur[1]
        state: dict[str, Any] = {"lora": [], "delta": [], "override": None}
        self._entries[key] = (weakref.ref(module), state)
        return state

    def bind(
        self,
        module: SVDQuantBypassLinear,
        down: torch.Tensor,
        up: torch.Tensor,
        *,
        alpha: float | None = None,
        strength: float = 1.0,
        out_slice: tuple[int, int] | None = None,
        swap_halves: bool = False,
    ) -> "LoRARequestContext":
        prepared = module._prepare_lora_entry(
            down, up, alpha=alpha, strength=strength, out_slice=out_slice, swap_halves=swap_halves
        )
        self._entry(module)["lora"].append(prepared)
        return self

    def bind_delta(
        self,
        module: SVDQuantBypassLinear,
        delta_weight: torch.Tensor | None = None,
        delta_bias: torch.Tensor | None = None,
        *,
        strength: float = 1.0,
        out_slice: tuple[int, int] | None = None,
        swap_halves: bool = False,
    ) -> "LoRARequestContext":
        prepared = module._prepare_delta_entry(
            delta_weight, delta_bias, strength=strength, out_slice=out_slice, swap_halves=swap_halves
        )
        self._entry(module)["delta"].append(prepared)
        return self

    def bind_override(
        self,
        module: SVDQuantBypassLinear,
        weight: torch.Tensor,
        *,
        swap_halves: bool = False,
    ) -> "LoRARequestContext":
        self._entry(module)["override"] = module._prepare_weight_override(weight, swap_halves=swap_halves)
        return self

    def get_module_state(self, module: SVDQuantBypassLinear) -> dict[str, Any] | None:
        cur = self._entries.get(id(module))
        if cur is None or cur[0]() is not module:
            return None
        return cur[1]

    def __enter__(self) -> "LoRARequestContext":
        tok = _ACTIVE_LORA_REQUEST_CTX.set(self)
        stack = _LORA_CTX_TOKEN_STACK.get()
        _LORA_CTX_TOKEN_STACK.set((*stack, (id(self), tok)))
        return self

    def __exit__(self, *_: Any) -> None:
        stack = _LORA_CTX_TOKEN_STACK.get()
        for idx in range(len(stack) - 1, -1, -1):
            owner_id, tok = stack[idx]
            if owner_id == id(self):
                _ACTIVE_LORA_REQUEST_CTX.reset(tok)
                _LORA_CTX_TOKEN_STACK.set(stack[:idx] + stack[idx + 1 :])
                return


_ACTIVE_LORA_REQUEST_CTX: contextvars.ContextVar[LoRARequestContext | None] = contextvars.ContextVar(
    "orbit_x2v_lora_req_ctx", default=None
)
_LORA_CTX_TOKEN_STACK: contextvars.ContextVar[tuple[tuple[int, contextvars.Token[Any]], ...]] = contextvars.ContextVar(
    "orbit_x2v_lora_tok_stack", default=()
)


def get_active_lora_request_context() -> LoRARequestContext | None:
    """Return the active request-scoped ``LoRARequestContext`` for this thread/task, if any."""
    return _ACTIVE_LORA_REQUEST_CTX.get()


_SVDQ_LOW_WORKSPACE_MAX_BYTES = 16 * 1024 * 1024
_MULTILORA_TOKEN_CHUNK = 4096
_MULTILORA_MAX_WORK_BYTES = 16 * 1024 * 1024
_SVDQ_LOW_WORKSPACE: dict[tuple[str, int | None, torch.dtype, int], torch.Tensor] = {}
_SVDQ_LOW_WORKSPACE_LOCK = threading.Lock()


def clear_svdquant_workspace() -> None:
    """Release reusable per-stream SVDQuant low-rank intermediate buffers."""
    with _SVDQ_LOW_WORKSPACE_LOCK:
        _SVDQ_LOW_WORKSPACE.clear()


def _get_svdq_low_workspace(
    device: torch.device, dtype: torch.dtype, rows: int, cols: int
) -> torch.Tensor | None:
    """Return a stream/thread-scoped reusable `[rows, cols]` workspace buffer (<= 16 MiB)."""
    if rows <= 0 or cols <= 0:
        return None
    if device.type == "cuda":
        if torch.cuda.is_current_stream_capturing():
            return None
        stream_key = int(torch.cuda.current_stream(device).cuda_stream)
    else:
        stream_key = threading.get_ident()
    elem_bytes = 2 if dtype in (torch.bfloat16, torch.float16) else 4
    needed_elems = int(rows) * int(cols)
    if needed_elems * elem_bytes > _SVDQ_LOW_WORKSPACE_MAX_BYTES:
        return None
    key = (device.type, device.index, dtype, stream_key, bool(torch.is_inference_mode_enabled()))
    with _SVDQ_LOW_WORKSPACE_LOCK:
        buf = _SVDQ_LOW_WORKSPACE.get(key)
        if buf is None or buf.numel() < needed_elems:
            buf = torch.empty((needed_elems,), device=device, dtype=dtype)
            _SVDQ_LOW_WORKSPACE[key] = buf
    return buf[:needed_elems].view(rows, cols)


def _comfy_runtime_attr(name: str) -> property:
    # ComfyUI sets state on the wrapper, but base.forward consumes it. Preserve
    # AttributeError before allocation and after cleanup (hasattr is a guard).
    return property(
        lambda self: getattr(self.base, name),
        lambda self, value: setattr(self.base, name, value),
        lambda self: delattr(self.base, name),
    )


class SVDQuantBypassLinear(torch.nn.Module):
    """Flat-keyed frozen quantized linear + BF16 SVDQuant bypass + dynamic LoRA/delta adapters (zero repack).

    Stores ``_base_mod`` outside ``self._modules`` so ``state_dict()`` exposes flat ``.weight`` / ``.bias``
    keys (compatible with stock ComfyUI ``LoraLoader`` / ``ModelPatcher`` without a ``.base.`` nesting level),
    while maintaining ``self.base`` as a compatibility property.
    """

    @property
    def comfy_force_forward(self) -> bool:
        return bool(
            (self.lora_A is not None and self.lora_B is not None)
            or self._lora_adapters
            or self._delta_adapters
            or self._weight_override is not None
        )

    def __init__(
        self,
        base: torch.nn.Module,
        lora_A: torch.Tensor | None = None,
        lora_B: torch.Tensor | None = None,
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.validate_wrap(base)
        object.__setattr__(self, "_base_mod", base)
        # comfy.pinned_memory uses module.__dict__.setdefault, bypassing
        # descriptors. A late wrapper and its op must see the same pin table.
        if hasattr(base, "_v") or hasattr(base, "_pin_state"):
            self.__dict__["_pins"] = vars(base).setdefault("_pins", {})
        w_param = base._parameters.get("weight")
        if w_param is None or isinstance(w_param, torch.nn.Parameter):
            self.register_parameter("weight", w_param)
        else:
            # Preserve QuantizedTensor subclasses stored directly in _parameters["weight"].
            self._parameters["weight"] = w_param
        b_param = base._parameters.get("bias")
        if b_param is None or isinstance(b_param, torch.nn.Parameter):
            self.register_parameter("bias", b_param)
        else:
            self._parameters["bias"] = b_param
        for bname, buf in list(getattr(base, "_buffers", {}).items()):
            self.register_buffer(bname, buf)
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
        self._lora_sources: list[str] = []
        # Each dynamic dense/bias delta adapter (LoHa/LoKr/DoRA/diff): (delta_w, delta_b, eff_scale, out_slice)
        self._delta_adapters: list[
            tuple[torch.Tensor | None, torch.Tensor | None, float, tuple[int, int] | None]
        ] = []
        self._delta_sources: list[str] = []
        self._weight_override: torch.Tensor | None = None
        self._weight_override_source: str | None = None
        self._bypass_cache: tuple[tuple[torch.device, torch.dtype, int, int], torch.Tensor, torch.Tensor] | None = None
        self._lora_cache: dict[tuple[int, int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        self._compiled_lora_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}

    def _invalidate_bypass_caches(self) -> None:
        self._bypass_cache = None
        self._lora_cache.clear()
        self._compiled_lora_cache.clear()

    def _sync_base_tensors_if_needed(self) -> None:
        base_mod = object.__getattribute__(self, "_base_mod")
        base_params = getattr(base_mod, "_parameters", None)
        if isinstance(base_params, dict) and (
            base_params.get("weight") is not self._parameters.get("weight")
            or base_params.get("bias") is not self._parameters.get("bias")
        ):
            self._sync_base_tensors()
            return
        base_bufs = getattr(base_mod, "_buffers", None)
        if isinstance(base_bufs, dict) and self._buffers:
            if any(base_bufs.get(k) is not v for k, v in self._buffers.items() if k in base_bufs):
                self._sync_base_tensors()

    def _get_cached_bypass_pair(self, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.lora_A is not None and self.lora_B is not None
        la = self.lora_A.detach()
        lb = self.lora_B.detach()
        # Zero-copy fast path: cuBLAS handles transposed views directly with zero VRAM duplication.
        if la.device == device and la.dtype == dtype and lb.device == device and lb.dtype == dtype:
            return la.t(), lb.t()
        # Offload guard: never pin transient CUDA copies when layer weights are still on CPU/offloaded.
        if la.device != device or lb.device != device:
            return la.to(device=device, dtype=dtype).t(), lb.to(device=device, dtype=dtype).t()
        # Same device, dtype mismatch only: cache the cast transposed view.
        ckey = (device, dtype, int(la.data_ptr()), int(lb.data_ptr()))
        cached = self._bypass_cache
        if cached is not None and cached[0] == ckey:
            return cached[1], cached[2]
        a_t = la.to(dtype=dtype).t()
        b_t = lb.to(dtype=dtype).t()
        self._bypass_cache = (ckey, a_t, b_t)
        return a_t, b_t

    def _get_cached_lora_pair(
        self, down_raw: torch.Tensor, up_raw: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Zero-copy fast path when device and dtype already match.
        if down_raw.device == device and down_raw.dtype == dtype and up_raw.device == device and up_raw.dtype == dtype:
            return down_raw.t(), up_raw.t()
        # Offload guard: do not pin transient CUDA tensors in module cache when raw weights sit off-device.
        if down_raw.device != device or up_raw.device != device:
            return down_raw.to(device=device, dtype=dtype).t(), up_raw.to(device=device, dtype=dtype).t()
        lkey = (int(down_raw.data_ptr()), int(up_raw.data_ptr()), device, dtype)
        cached = self._lora_cache.get(lkey)
        if cached is not None:
            return cached
        a_t = down_raw.to(dtype=dtype).t()
        b_t = up_raw.to(dtype=dtype).t()
        if len(self._lora_cache) > 32:
            self._lora_cache.clear()
        self._lora_cache[lkey] = (a_t, b_t)
        return a_t, b_t

    @staticmethod
    def validate_wrap(base: torch.nn.Module) -> None:
        # CombinedLinear.linears and an in-flight prefetch both retain actual
        # module identities. A property proxy cannot transfer those references.
        if getattr(base, "_pins", None):
            raise RuntimeError("Cannot replace a pinned ComfyUI module; unload it before attaching LoRA")
        if getattr(base, "_prefetch", None) is not None or getattr(base, "_combined_linear", None) is not None:
            raise RuntimeError("Cannot wrap a prefetched or combined linear; unload it before attaching LoRA")

    def _sync_base_tensors(self) -> None:
        base_mod = object.__getattribute__(self, "_base_mod")
        base_params = getattr(base_mod, "_parameters", None)
        if isinstance(base_params, dict):
            if "weight" in base_params or "weight" in self._parameters:
                base_params["weight"] = self._parameters.get("weight")
            if "bias" in base_params or "bias" in self._parameters:
                base_params["bias"] = self._parameters.get("bias")
        base_bufs = getattr(base_mod, "_buffers", None)
        if isinstance(base_bufs, dict):
            for bname in list(base_bufs.keys()):
                if bname not in self._buffers:
                    base_bufs.pop(bname, None)
            for bname, buf in self._buffers.items():
                base_bufs[bname] = buf

    @property
    def base(self) -> torch.nn.Module:
        return object.__getattribute__(self, "_base_mod")

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    # A runtime LoRA may wrap a layer after DynamicVRAM has allocated it.
    _combined_linear = property(
        lambda self: getattr(self.base, "_combined_linear", None),
        lambda self, group: setattr(self.base, "_combined_linear", group),
        lambda self: delattr(self.base, "_combined_linear"),
    )
    _v = _comfy_runtime_attr("_v")
    _prefetch = _comfy_runtime_attr("_prefetch")
    _v_signature = _comfy_runtime_attr("_v_signature")
    _v_weight = _comfy_runtime_attr("_v_weight")
    _v_bias = _comfy_runtime_attr("_v_bias")
    _v_relayout = _comfy_runtime_attr("_v_relayout")
    _pin_state = _comfy_runtime_attr("_pin_state")
    seed_key = _comfy_runtime_attr("seed_key")
    weight_lowvram_function = _comfy_runtime_attr("weight_lowvram_function")
    bias_lowvram_function = _comfy_runtime_attr("bias_lowvram_function")

    @property
    def comfy_cast_weights(self):
        return getattr(self.base, "comfy_cast_weights", False)

    @comfy_cast_weights.setter
    def comfy_cast_weights(self, value):
        self.base.comfy_cast_weights = value

    @property
    def weight_function(self):
        return getattr(self.base, "weight_function", [])

    @weight_function.setter
    def weight_function(self, value):
        self.base.weight_function = value

    @property
    def bias_function(self):
        return getattr(self.base, "bias_function", [])

    @bias_function.setter
    def bias_function(self, value):
        self.base.bias_function = value

    @property
    def weight_comfy_model_dtype(self):
        return getattr(self.base, "weight_comfy_model_dtype", None)

    @weight_comfy_model_dtype.setter
    def weight_comfy_model_dtype(self, value):
        setattr(self.base, "weight_comfy_model_dtype", value)

    @property
    def bias_comfy_model_dtype(self):
        return getattr(self.base, "bias_comfy_model_dtype", None)

    @bias_comfy_model_dtype.setter
    def bias_comfy_model_dtype(self, value):
        setattr(self.base, "bias_comfy_model_dtype", value)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        for tail in ("weight", "bias"):
            legacy_k = f"{prefix}base.{tail}"
            flat_k = f"{prefix}{tail}"
            if legacy_k in state_dict and flat_k not in state_dict:
                state_dict[flat_k] = state_dict.pop(legacy_k)
        res = super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._sync_base_tensors()
        self._invalidate_bypass_caches()
        return res

    @property
    def lora_adapter_count(self) -> int:
        return len(self._lora_adapters) + len(self._delta_adapters)

    def _target_adapter_device(self) -> torch.device | None:
        base_w = self._parameters.get("weight")
        base_q = getattr(base_w, "_qdata", None)
        if isinstance(base_q, torch.Tensor):
            return base_q.device
        if isinstance(base_w, torch.Tensor):
            return base_w.device
        return None

    def _validate_out_slice(self, out_slice: tuple[int, int] | None) -> int:
        if out_slice is not None:
            start, length = int(out_slice[0]), int(out_slice[1])
            if start < 0 or length <= 0 or start + length > int(self.out_features):
                raise ValueError(
                    f"LoRA out_slice={out_slice} out of bounds for module out_features={int(self.out_features)}"
                )
            return length
        return int(self.out_features)

    def _prepare_lora_entry(
        self,
        down: torch.Tensor,
        up: torch.Tensor,
        *,
        alpha: float | None = None,
        strength: float = 1.0,
        out_slice: tuple[int, int] | None = None,
        swap_halves: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, float, tuple[int, int] | None]:
        rank = int(down.shape[0])
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got shape {tuple(down.shape)}")
        if int(down.shape[1]) != int(self.in_features):
            raise ValueError(
                f"LoRA in_features mismatch: adapter down={tuple(down.shape)} vs module in_features={int(self.in_features)}"
            )
        expected_out = self._validate_out_slice(out_slice)
        if int(up.shape[0]) != expected_out or int(up.shape[1]) != rank:
            raise ValueError(
                f"LoRA out_features/rank mismatch: adapter up={tuple(up.shape)} vs expected=({expected_out}, {rank})"
            )
        up_t = up.detach().to(torch.bfloat16).contiguous()
        if swap_halves:
            half = up_t.shape[0] // 2
            up_t = torch.cat([up_t[half:], up_t[:half]], dim=0).contiguous()
        down_t = down.detach().to(torch.bfloat16).contiguous()
        target_dev = self._target_adapter_device()
        if target_dev is not None:
            if down_t.device != target_dev:
                down_t = down_t.to(device=target_dev)
            if up_t.device != target_dev:
                up_t = up_t.to(device=target_dev)
        eff_scale = float(strength) * (float(alpha) / float(rank) if alpha is not None else 1.0)
        return (down_t, up_t, eff_scale, out_slice)

    def add_lora_adapter(
        self,
        down: torch.Tensor,
        up: torch.Tensor,
        *,
        alpha: float | None = None,
        strength: float = 1.0,
        out_slice: tuple[int, int] | None = None,
        swap_halves: bool = False,
        source: str = "orbit",
    ) -> None:
        """Attach a runtime LoRA branch without modifying or repacking quantized `self.base`."""
        self._lora_adapters.append(
            self._prepare_lora_entry(
                down, up, alpha=alpha, strength=strength, out_slice=out_slice, swap_halves=swap_halves
            )
        )
        self._lora_sources.append(str(source))
        self._invalidate_bypass_caches()

    def _prepare_delta_entry(
        self,
        delta_weight: torch.Tensor | None = None,
        delta_bias: torch.Tensor | None = None,
        *,
        strength: float = 1.0,
        out_slice: tuple[int, int] | None = None,
        swap_halves: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, float, tuple[int, int] | None]:
        if delta_weight is None and delta_bias is None:
            raise ValueError("add_delta_adapter requires at least one of delta_weight or delta_bias")
        expected_out = self._validate_out_slice(out_slice)
        target_dev = self._target_adapter_device()

        dw_t: torch.Tensor | None = None
        if delta_weight is not None:
            if delta_weight.ndim != 2 or int(delta_weight.shape[0]) != expected_out or int(delta_weight.shape[1]) != int(self.in_features):
                raise ValueError(
                    f"Delta weight shape mismatch: {tuple(delta_weight.shape)} vs expected=({expected_out}, {int(self.in_features)})"
                )
            dw_t = delta_weight.detach().to(torch.bfloat16).contiguous()
            if swap_halves:
                half = dw_t.shape[0] // 2
                dw_t = torch.cat([dw_t[half:], dw_t[:half]], dim=0).contiguous()
            if target_dev is not None and dw_t.device != target_dev:
                dw_t = dw_t.to(device=target_dev)

        db_t: torch.Tensor | None = None
        if delta_bias is not None:
            if delta_bias.ndim != 1 or int(delta_bias.shape[0]) != expected_out:
                raise ValueError(
                    f"Delta bias shape mismatch: {tuple(delta_bias.shape)} vs expected=({expected_out},)"
                )
            db_t = delta_bias.detach().to(torch.bfloat16).contiguous()
            if swap_halves:
                half = db_t.shape[0] // 2
                db_t = torch.cat([db_t[half:], db_t[:half]], dim=0).contiguous()
            if target_dev is not None and db_t.device != target_dev:
                db_t = db_t.to(device=target_dev)

        return (dw_t, db_t, float(strength), out_slice)

    def add_delta_adapter(
        self,
        delta_weight: torch.Tensor | None = None,
        delta_bias: torch.Tensor | None = None,
        *,
        strength: float = 1.0,
        out_slice: tuple[int, int] | None = None,
        swap_halves: bool = False,
        source: str = "orbit",
    ) -> None:
        """Attach a runtime weight/bias delta (LoHa/LoKr/DoRA/diff) without touching quantized `self.base`."""
        self._delta_adapters.append(
            self._prepare_delta_entry(
                delta_weight, delta_bias, strength=strength, out_slice=out_slice, swap_halves=swap_halves
            )
        )
        self._delta_sources.append(str(source))

    def _prepare_weight_override(self, weight: torch.Tensor, *, swap_halves: bool = False) -> torch.Tensor:
        if weight.ndim != 2 or int(weight.shape[0]) != int(self.out_features) or int(weight.shape[1]) != int(self.in_features):
            raise ValueError(
                f"Weight override shape mismatch: {tuple(weight.shape)} vs expected=({int(self.out_features)}, {int(self.in_features)})"
            )
        w_t = weight.detach().to(torch.bfloat16).contiguous()
        if swap_halves:
            half = w_t.shape[0] // 2
            w_t = torch.cat([w_t[half:], w_t[:half]], dim=0).contiguous()
        target_dev = self._target_adapter_device()
        if target_dev is not None and w_t.device != target_dev:
            w_t = w_t.to(device=target_dev)
        return w_t

    def set_weight_override(
        self,
        weight: torch.Tensor,
        *,
        swap_halves: bool = False,
        source: str = "native",
    ) -> None:
        """Replace forward base weight dynamically (e.g. pi-H3 DWD block 46-49 'set' patch) without touching QuantizedTensor."""
        self._weight_override = self._prepare_weight_override(weight, swap_halves=swap_halves)
        self._weight_override_source = str(source)

    def _apply(self, fn, recurse: bool = True):
        # PyTorch nn.Module._apply asserts non-Parameter tensors in _parameters fail on device/meta moves;
        # detach and transform raw entries (e.g. raw Tensor or QuantizedTensor) explicitly around super()._apply.
        def _tensor_ptrs(t: Any) -> tuple[int | None, int | None]:
            ptr = None
            qptr = None
            try:
                ptr = t.data_ptr()
            except Exception:
                pass
            qd = getattr(t, "_qdata", None)
            if qd is not None:
                try:
                    qptr = qd.data_ptr()
                except Exception:
                    pass
            return ptr, qptr

        def _tensor_sig(t: Any) -> tuple[Any, ...]:
            ptr, qptr = _tensor_ptrs(t)
            shape = None
            stride = None
            storage_offset = None
            dtype = None
            dev = ""
            ver = None
            try:
                shape = tuple(t.shape)
            except Exception:
                pass
            try:
                stride = tuple(t.stride())
            except Exception:
                pass
            try:
                storage_offset = int(t.storage_offset())
            except Exception:
                pass
            try:
                dtype = getattr(t, "dtype", None)
            except Exception:
                pass
            try:
                dev = str(getattr(t, "device", ""))
            except Exception:
                pass
            try:
                ver = getattr(t, "_version", None)
            except Exception:
                pass
            return (type(t), ptr, qptr, shape, stride, storage_offset, dtype, dev, ver)

        applied_records: dict[int, tuple[tuple[Any, ...], Any]] = {}
        applied_out_ids: set[int] = set()
        slot_keys_by_id: dict[int, list[tuple[int, str, str]]] = {}
        completed_slots: set[tuple[int, str, str]] = set()
        fallback_mode = False

        def _tracked_fn(tensor: Any) -> Any:
            tid = id(tensor)
            if fallback_mode:
                if tid in applied_out_ids:
                    return tensor
                rec = applied_records.get(tid)
                if rec is not None:
                    orig_sig, cached_out = rec
                    if cached_out is tensor or _tensor_sig(tensor) != orig_sig:
                        return tensor
                    return cached_out
            orig_sig = _tensor_sig(tensor)
            out = fn(tensor)
            applied_records[tid] = (orig_sig, out)
            for slot in slot_keys_by_id.get(tid, ()):
                completed_slots.add(slot)
            if out is not None:
                applied_out_ids.add(id(out))
            return out

        def _fallback_apply_slots(mod: torch.nn.Module) -> None:
            if recurse:
                for module in mod.children():
                    _fallback_apply_module(module)
            mod_id = id(mod)
            for key, param in list(mod._parameters.items()):
                if param is None:
                    continue
                if (mod_id, "param", key) in completed_slots:
                    rec = applied_records.get(id(param))
                    if rec is not None and rec[1] is not param and _tensor_sig(param) == rec[0]:
                        param_applied = rec[1]
                    elif rec is not None and rec[1] is param and isinstance(param, torch.nn.Parameter):
                        param_applied = torch.nn.Parameter(
                            param.detach(),
                            requires_grad=bool(param.requires_grad),
                        )
                        if param.grad is not None:
                            param_applied.grad = param.grad
                    else:
                        applied_out_ids.add(id(param))
                        continue
                else:
                    with torch.no_grad():
                        param_applied = _tracked_fn(param)
                if isinstance(param_applied, torch.nn.Parameter):
                    if param_applied is param:
                        new_p = torch.nn.Parameter(
                            param.detach(),
                            requires_grad=bool(param.requires_grad),
                        )
                        if param.grad is not None:
                            new_p.grad = param.grad
                    else:
                        new_p = param_applied
                elif isinstance(param_applied, torch.Tensor):
                    # Preserve QuantizedTensor subclasses directly or re-wrap plain tensors as Parameter
                    new_p = (
                        param_applied
                        if type(param_applied) is not torch.Tensor
                        else torch.nn.Parameter(param_applied, requires_grad=bool(getattr(param, "requires_grad", False)))
                    )
                else:
                    continue
                mod._parameters[key] = new_p
                applied_out_ids.add(id(new_p))
            for key, buf in list(mod._buffers.items()):
                if buf is None:
                    continue
                if (mod_id, "buf", key) in completed_slots:
                    rec = applied_records.get(id(buf))
                    if rec is not None and rec[1] is not buf and _tensor_sig(buf) == rec[0]:
                        new_b = rec[1]
                        mod._buffers[key] = new_b
                        if new_b is not None:
                            applied_out_ids.add(id(new_b))
                    else:
                        applied_out_ids.add(id(buf))
                    continue
                new_b = _tracked_fn(buf)
                mod._buffers[key] = new_b
                if new_b is not None:
                    applied_out_ids.add(id(new_b))

        def _fallback_apply_module(mod: torch.nn.Module) -> None:
            if mod is not self and type(mod)._apply is not torch.nn.Module._apply:
                try:
                    mod._apply(_tracked_fn)
                except RuntimeError as child_exc:
                    if "swap" not in str(child_exc).lower():
                        raise
                    _fallback_apply_slots(mod)
                    mod._apply(_tracked_fn)
                return
            _fallback_apply_slots(mod)

        raw_params: dict[str, torch.Tensor] = {}
        apply_ok = False
        try:
            for pname in list(self._parameters.keys()):
                pval = self._parameters.get(pname)
                if pval is not None and not isinstance(pval, torch.nn.Parameter):
                    raw_params[pname] = pval
                    self._parameters.pop(pname, None)
            for mod in (self.modules() if recurse else (self,)):
                mod_id = id(mod)
                for pname, pval in mod._parameters.items():
                    if pval is not None:
                        slot_keys_by_id.setdefault(id(pval), []).append((mod_id, "param", pname))
                for bname, bval in mod._buffers.items():
                    if bval is not None:
                        slot_keys_by_id.setdefault(id(bval), []).append((mod_id, "buf", bname))
            try:
                super()._apply(_tracked_fn, recurse=recurse)
            except RuntimeError as exc:
                if "swap" not in str(exc).lower():
                    raise
                fallback_mode = True
                for pname, pval in raw_params.items():
                    self._parameters.setdefault(pname, pval)
                for mod in (self.modules() if recurse else (self,)):
                    mod_id = id(mod)
                    for pname, pval in mod._parameters.items():
                        if pval is not None and (mod_id, "param", pname) in completed_slots:
                            rec = applied_records.get(id(pval))
                            if not (rec is not None and rec[1] is not pval and _tensor_sig(pval) == rec[0]):
                                applied_out_ids.add(id(pval))
                    for bname, bval in mod._buffers.items():
                        if bval is not None and (mod_id, "buf", bname) in completed_slots:
                            rec = applied_records.get(id(bval))
                            if not (rec is not None and rec[1] is not bval and _tensor_sig(bval) == rec[0]):
                                applied_out_ids.add(id(bval))
                _fallback_apply_module(self)
            else:
                with torch.no_grad():
                    for pname, pval in raw_params.items():
                        self._parameters[pname] = fn(pval)
            apply_ok = True
        finally:
            applied_records.clear()
            applied_out_ids.clear()
            slot_keys_by_id.clear()
            completed_slots.clear()
            for pname, pval in raw_params.items():
                self._parameters.setdefault(pname, pval)
            if not apply_ok:
                try:
                    self._sync_base_tensors()
                except Exception:
                    pass
                self._invalidate_bypass_caches()
        self._sync_base_tensors()
        if self._lora_adapters:
            self._lora_adapters = [
                (fn(down_raw), fn(up_raw), eff_scale, slc)
                for down_raw, up_raw, eff_scale, slc in self._lora_adapters
            ]
        if self._delta_adapters:
            self._delta_adapters = [
                (
                    fn(dw_raw) if dw_raw is not None else None,
                    fn(db_raw) if db_raw is not None else None,
                    eff_scale,
                    slc,
                )
                for dw_raw, db_raw, eff_scale, slc in self._delta_adapters
            ]
        if self._weight_override is not None:
            self._weight_override = fn(self._weight_override)
        self._invalidate_bypass_caches()
        return self

    def clear_lora_adapters(self, *, source: str | None = None) -> int:
        self._invalidate_bypass_caches()
        if source is None:
            n = len(self._lora_adapters) + len(self._delta_adapters) + (1 if self._weight_override is not None else 0)
            self._lora_adapters.clear()
            self._lora_sources.clear()
            self._delta_adapters.clear()
            self._delta_sources.clear()
            self._weight_override = None
            self._weight_override_source = None
            return n
        target = str(source)
        removed = 0
        if self._weight_override is not None and (self._weight_override_source or "orbit") == target:
            self._weight_override = None
            self._weight_override_source = None
            removed += 1
        if self._lora_adapters:
            srcs = self._lora_sources if len(self._lora_sources) == len(self._lora_adapters) else ["orbit"] * len(self._lora_adapters)
            keep_l = [(a, s) for a, s in zip(self._lora_adapters, srcs) if s != target]
            removed += len(self._lora_adapters) - len(keep_l)
            self._lora_adapters = [a for a, _ in keep_l]
            self._lora_sources = [s for _, s in keep_l]
        if self._delta_adapters:
            dsrcs = self._delta_sources if len(self._delta_sources) == len(self._delta_adapters) else ["orbit"] * len(self._delta_adapters)
            keep_d = [(a, s) for a, s in zip(self._delta_adapters, dsrcs) if s != target]
            removed += len(self._delta_adapters) - len(keep_d)
            self._delta_adapters = [a for a, _ in keep_d]
            self._delta_sources = [s for _, s in keep_d]
        return removed

    def _get_compiled_lora_cat(
        self,
        slc: tuple[int, int] | None,
        items: list[tuple[torch.Tensor, torch.Tensor, float]],
        device: torch.device,
        dtype: torch.dtype,
        *,
        use_cache: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        all_on_dev = all(d.device == device and u.device == device for d, u, _ in items)
        can_cache = bool(
            use_cache
            and all_on_dev
            and not getattr(self, "_orbit_streamed_slot_bound", False)
        )
        ckey: tuple[Any, ...] | None = None
        if can_cache:
            ckey = (
                slc,
                device,
                dtype,
                tuple((int(d.data_ptr()), int(u.data_ptr()), float(s)) for d, u, s in items),
            )
            cached = self._compiled_lora_cache.get(ckey)
            if cached is not None:
                return cached

        a_parts: list[torch.Tensor] = []
        b_parts: list[torch.Tensor] = []
        for down_raw, up_raw, eff_scale in items:
            d = down_raw if (down_raw.device == device and down_raw.dtype == dtype) else down_raw.to(device=device, dtype=dtype)
            u = up_raw if (up_raw.device == device and up_raw.dtype == dtype) else up_raw.to(device=device, dtype=dtype)
            a_parts.append(d.t())
            b_parts.append((u if eff_scale == 1.0 else (u * float(eff_scale))).t())
        a_cat_t = torch.cat(a_parts, dim=1)
        b_cat_t = torch.cat(b_parts, dim=0)
        if can_cache and ckey is not None:
            if len(self._compiled_lora_cache) >= 16:
                self._compiled_lora_cache.clear()
            self._compiled_lora_cache[ckey] = (a_cat_t, b_cat_t)
        return a_cat_t, b_cat_t

    def compile_lora_adapters(
        self,
        *,
        mode: Literal["exact_concat", "qr_svd_compress"] = "exact_concat",
        max_rel_error: float = 1e-2,
        max_rank: int | None = None,
        source: str | None = None,
    ) -> dict[str, Any]:
        """Compile stacked LoRA branches on this layer via exact concatenation and optional guarded QR-SVD compression."""
        if mode not in ("exact_concat", "qr_svd_compress"):
            raise ValueError(f"Unsupported multi-LoRA compile mode={mode!r}")
        if not self._lora_adapters:
            return {
                "compiled": False,
                "compressed": False,
                "skipped_guard": 0,
                "adapters_before": 0,
                "adapters_after": 0,
                "rank_before": 0,
                "rank_after": 0,
                "bytes_before": 0,
                "bytes_after": 0,
                "max_rel_error": 0.0,
            }

        srcs = (
            list(self._lora_sources)
            if len(self._lora_sources) == len(self._lora_adapters)
            else ["orbit"] * len(self._lora_adapters)
        )
        matched: list[tuple[tuple[torch.Tensor, torch.Tensor, float, tuple[int, int] | None], str]] = []
        preserved: list[tuple[tuple[torch.Tensor, torch.Tensor, float, tuple[int, int] | None], str]] = []
        for entry, src in zip(self._lora_adapters, srcs):
            if source is None or src == str(source):
                matched.append((entry, src))
            else:
                preserved.append((entry, src))

        if not matched:
            return {
                "compiled": False,
                "compressed": False,
                "skipped_guard": 0,
                "adapters_before": len(self._lora_adapters),
                "adapters_after": len(self._lora_adapters),
                "rank_before": sum(int(e[0].shape[0]) for e in self._lora_adapters),
                "rank_after": sum(int(e[0].shape[0]) for e in self._lora_adapters),
                "bytes_before": sum(int(e[0].numel() * e[0].element_size() + e[1].numel() * e[1].element_size()) for e in self._lora_adapters),
                "bytes_after": sum(int(e[0].numel() * e[0].element_size() + e[1].numel() * e[1].element_size()) for e in self._lora_adapters),
                "max_rel_error": 0.0,
            }

        adapters_before = len(self._lora_adapters)
        rank_before = sum(int(e[0].shape[0]) for e in self._lora_adapters)
        bytes_before = sum(int(e[0].numel() * e[0].element_size() + e[1].numel() * e[1].element_size()) for e in self._lora_adapters)

        grouped: dict[tuple[int, int] | None, list[tuple[tuple[torch.Tensor, torch.Tensor, float, tuple[int, int] | None], str]]] = {}
        for entry, src in matched:
            if float(entry[2]) == 0.0:
                continue
            grouped.setdefault(entry[3], []).append((entry, src))

        compiled_list: list[tuple[tuple[torch.Tensor, torch.Tensor, float, tuple[int, int] | None], str]] = list(preserved)
        did_compile = False
        did_compress = False
        skipped_guard = 0
        layer_max_rel_err = 0.0

        for slc, items in grouped.items():
            if len(items) == 1 and mode == "exact_concat":
                compiled_list.append(items[0])
                continue
            ref_d, ref_u, _, _ = items[0][0]
            t_dev = ref_d.device
            t_dtype = ref_d.dtype
            unique_srcs = {s for _, s in items}
            merged_src = next(iter(unique_srcs)) if len(unique_srcs) == 1 else "compiled"
            scales = [float(e[2]) for e, _ in items]
            uniform_scale = scales[0] if all(s == scales[0] for s in scales) else None
            down_cat = torch.cat(
                [e[0].detach().to(device=t_dev, dtype=t_dtype) for e, _ in items], dim=0
            ).contiguous()
            if mode == "exact_concat" and uniform_scale is not None:
                eff_out_scale = uniform_scale
                up_cat = torch.cat(
                    [e[1].detach().to(device=t_dev, dtype=t_dtype) for e, _ in items], dim=1
                ).contiguous()
            else:
                eff_out_scale = 1.0
                up_cat = torch.cat(
                    [
                        (e[1].detach().to(device=t_dev, dtype=t_dtype) * s)
                        if s != 1.0
                        else e[1].detach().to(device=t_dev, dtype=t_dtype)
                        for (e, _), s in zip(items, scales)
                    ],
                    dim=1,
                ).contiguous()
            d_final, u_final = down_cat, up_cat

            if mode == "qr_svd_compress":
                d_comp, u_comp, rel_err, ok_comp = compress_lowrank_pair_qr_svd(
                    down_cat, up_cat, max_rel_error=float(max_rel_error), max_rank=max_rank
                )
                if ok_comp:
                    d_final, u_final = d_comp, u_comp
                    did_compress = True
                    did_compile = True
                    layer_max_rel_err = max(layer_max_rel_err, float(rel_err))
                else:
                    if int(down_cat.shape[0]) > 1:
                        skipped_guard += 1
                    if len(items) == 1:
                        compiled_list.append(items[0])
                        continue
                    did_compile = True
            else:
                did_compile = True

            compiled_list.append(((d_final, u_final, eff_out_scale, slc), merged_src))

        self._lora_adapters = [e for e, _ in compiled_list]
        self._lora_sources = [s for _, s in compiled_list]
        self._invalidate_bypass_caches()

        adapters_after = len(self._lora_adapters)
        rank_after = sum(int(e[0].shape[0]) for e in self._lora_adapters)
        bytes_after = sum(int(e[0].numel() * e[0].element_size() + e[1].numel() * e[1].element_size()) for e in self._lora_adapters)
        return {
            "compiled": bool(did_compile or adapters_after != adapters_before),
            "compressed": bool(did_compress),
            "skipped_guard": int(skipped_guard),
            "adapters_before": int(adapters_before),
            "adapters_after": int(adapters_after),
            "rank_before": int(rank_before),
            "rank_after": int(rank_after),
            "bytes_before": int(bytes_before),
            "bytes_after": int(bytes_after),
            "max_rel_error": float(layer_max_rel_err),
        }

    def _apply_lora_and_delta_bypass(
        self,
        x: torch.Tensor,
        x_2d: torch.Tensor,
        out_2d: torch.Tensor,
        lora_adapters: list[tuple[torch.Tensor, torch.Tensor, float, tuple[int, int] | None]],
        delta_adapters: list[tuple[torch.Tensor | None, torch.Tensor | None, float, tuple[int, int] | None]],
        *,
        use_cache: bool = True,
    ) -> None:
        if lora_adapters:
            grad_on = torch.is_grad_enabled()
            grouped: dict[tuple[int, int] | None, list[tuple[torch.Tensor, torch.Tensor, float]]] = {}
            for down_raw, up_raw, eff_scale, slc in lora_adapters:
                if eff_scale == 0.0:
                    continue
                grouped.setdefault(slc, []).append((down_raw, up_raw, float(eff_scale)))
            elem_bytes = int(x_2d.element_size())
            n_tokens = int(x_2d.shape[0])
            for slc, items in grouped.items():
                target_out = out_2d if slc is None else out_2d[:, slc[0] : slc[0] + slc[1]]
                if len(items) == 1:
                    d0, u0, s0 = items[0]
                    if use_cache:
                        a_t, b_t = self._get_cached_lora_pair(d0, u0, x.device, x.dtype)
                    else:
                        a_t = d0.to(device=x.device, dtype=x.dtype).t()
                        b_t = u0.to(device=x.device, dtype=x.dtype).t()
                    rank = int(a_t.shape[1])
                    if (
                        not grad_on
                        and n_tokens > _MULTILORA_TOKEN_CHUNK
                        and n_tokens * rank * elem_bytes > _MULTILORA_MAX_WORK_BYTES
                    ):
                        for start in range(0, n_tokens, _MULTILORA_TOKEN_CHUNK):
                            end = min(start + _MULTILORA_TOKEN_CHUNK, n_tokens)
                            h_blk = torch.mm(x_2d[start:end], a_t)
                            target_out[start:end].addmm_(h_blk, b_t, alpha=s0)
                    else:
                        low_buf = (
                            _get_svdq_low_workspace(x.device, x.dtype, n_tokens, rank)
                            if (not grad_on and len(lora_adapters) == 1)
                            else None
                        )
                        h = torch.mm(x_2d, a_t, out=low_buf) if low_buf is not None else torch.mm(x_2d, a_t)
                        target_out.addmm_(h, b_t, alpha=s0)
                else:
                    a_cat_t, b_cat_t = self._get_compiled_lora_cat(
                        slc, items, x.device, x.dtype, use_cache=use_cache
                    )
                    sum_r = int(a_cat_t.shape[1])
                    if (
                        not grad_on
                        and n_tokens > _MULTILORA_TOKEN_CHUNK
                        and n_tokens * sum_r * elem_bytes > _MULTILORA_MAX_WORK_BYTES
                    ):
                        for start in range(0, n_tokens, _MULTILORA_TOKEN_CHUNK):
                            end = min(start + _MULTILORA_TOKEN_CHUNK, n_tokens)
                            h_blk = torch.mm(x_2d[start:end], a_cat_t)
                            target_out[start:end].addmm_(h_blk, b_cat_t)
                    else:
                        low_buf = _get_svdq_low_workspace(x.device, x.dtype, n_tokens, sum_r) if not grad_on else None
                        h_cat = torch.mm(x_2d, a_cat_t, out=low_buf) if low_buf is not None else torch.mm(x_2d, a_cat_t)
                        target_out.addmm_(h_cat, b_cat_t)
        for dw_raw, db_raw, eff_scale, slc in delta_adapters:
            if eff_scale == 0.0:
                continue
            target_out = out_2d if slc is None else out_2d[:, slc[0] : slc[0] + slc[1]]
            if dw_raw is not None:
                dw = dw_raw if (dw_raw.device == x.device and dw_raw.dtype == x.dtype) else dw_raw.to(device=x.device, dtype=x.dtype)
                target_out.addmm_(x_2d, dw.t(), alpha=eff_scale)
            if db_raw is not None:
                db = db_raw if (db_raw.device == x.device and db_raw.dtype == x.dtype) else db_raw.to(device=x.device, dtype=x.dtype)
                target_out.add_(db.unsqueeze(0), alpha=eff_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        req_ctx = _ACTIVE_LORA_REQUEST_CTX.get()
        if req_ctx is None:
            self._sync_base_tensors_if_needed()
            if not self.comfy_force_forward:
                return self.base(x)
            weight_override = self._weight_override
            lora_adapters = self._lora_adapters
            delta_adapters = self._delta_adapters
        else:
            self._sync_base_tensors_if_needed()
            req_state = req_ctx.get_module_state(self)
            base_lora = self._lora_adapters if req_ctx.inherit_module_adapters else []
            base_delta = self._delta_adapters if req_ctx.inherit_module_adapters else []
            base_override = self._weight_override if req_ctx.inherit_module_adapters else None
            if req_state is not None:
                weight_override = req_state["override"] if req_state["override"] is not None else base_override
                lora_adapters = base_lora + req_state["lora"]
                delta_adapters = base_delta + req_state["delta"]
            else:
                weight_override = base_override
                lora_adapters = base_lora
                delta_adapters = base_delta

        dev_ctx = (
            torch.cuda.device(x.device)
            if (x.is_cuda and x.device.index is not None and torch.cuda.current_device() != x.device.index)
            else nullcontext()
        )
        with dev_ctx:
            x_2d = x.view(-1, x.shape[-1]) if x.is_contiguous() else x.reshape(-1, x.shape[-1])
            if weight_override is not None:
                ow = (
                    weight_override
                    if (weight_override.device == x.device and weight_override.dtype == x.dtype)
                    else weight_override.to(device=x.device, dtype=x.dtype)
                )
                bias_raw = self._parameters.get("bias")
                bias_t = (
                    bias_raw
                    if (bias_raw is None or (bias_raw.device == x.device and bias_raw.dtype == x.dtype))
                    else bias_raw.to(device=x.device, dtype=x.dtype)
                )
                out = torch.nn.functional.linear(x, ow, bias_t)
                out_2d = out.view(-1, out.shape[-1]) if out.is_contiguous() else out.reshape(-1, out.shape[-1])
            else:
                out = self.base(x)
                out_2d = out.view(-1, out.shape[-1]) if out.is_contiguous() else out.reshape(-1, out.shape[-1])
                if self.lora_A is not None and self.lora_B is not None:
                    a_t, b_t = self._get_cached_bypass_pair(x.device, x.dtype)
                    if not torch.is_grad_enabled():
                        low_buf = _get_svdq_low_workspace(x.device, x.dtype, x_2d.shape[0], a_t.shape[1])
                        low = torch.mm(x_2d, a_t, out=low_buf) if low_buf is not None else torch.mm(x_2d, a_t)
                        out_2d.addmm_(low, b_t, alpha=self.scale)
                    else:
                        out_2d = torch.addmm(out_2d, torch.mm(x_2d, a_t), b_t, alpha=self.scale)
            self._apply_lora_and_delta_bypass(
                x, x_2d, out_2d, lora_adapters, delta_adapters, use_cache=(req_ctx is None)
            )
            return out_2d.view_as(out) if out_2d.data_ptr() != out.data_ptr() else out


def _should_use_parallel_loader(file_path: str | Path, parallel_workers: int) -> bool:
    """Use parallel anonymous-copy mmap loader only on confirmed non-rotational local storage."""
    if not str(file_path).endswith(".safetensors") or int(parallel_workers) <= 1:
        return False
    if _is_rotational_storage(file_path):
        return False
    if detect_storage_kind(file_path) != "non_rotational":
        return False
    try:
        import comfy.memory_management as cmm

        if bool(getattr(cmm, "aimdo_enabled", False)):
            return False
    except Exception:
        pass
    return not _should_drop_page_cache(file_path)


def _reinit_pruned_diffusion_model(
    unet_path: str | Path,
    model_options: dict[str, Any] | None,
    parallel_workers: int = 8,
    default_disable_dynamic: bool = False,
    *,
    disable_dynamic: bool | None = None,
):
    eff_disable_dynamic = default_disable_dynamic if disable_dynamic is None else disable_dynamic
    return load_pruned_diffusion_model(
        unet_path,
        model_options=dict(model_options or {}),
        disable_dynamic=bool(eff_disable_dynamic),
        parallel_workers=int(parallel_workers),
    )


def _raise_if_adapter_checkpoint(
    mapping: dict[str, Any],
    metadata: dict[str, Any] | None,
    unet_path: str,
    *,
    is_header: bool,
) -> None:
    """Reject LoRA / PTD step-indexed LoRA adapters with an explicit message before heavy loading."""
    meta_dict = metadata or {}
    tensor_keys = [k for k in mapping.keys() if k != "__metadata__"]
    if not tensor_keys:
        return
    has_ptd_hops = "ptd_num_hops" in meta_dict
    has_ptd_3d = False
    for k in tensor_keys:
        if not k.endswith(".lora_down"):
            continue
        v = mapping[k]
        if is_header and isinstance(v, dict) and len(v.get("shape") or ()) == 3:
            has_ptd_3d = True
            break
        if not is_header and torch.is_tensor(v) and v.ndim == 3:
            has_ptd_3d = True
            break
    if has_ptd_hops or has_ptd_3d:
        raise ValueError(
            f"{unet_path} is a PTD step-indexed LoRA adapter (ptd_num_hops={meta_dict.get('ptd_num_hops')}, "
            f"lora_rank={meta_dict.get('lora_rank')}, tensors={len(tensor_keys)}), not a standalone diffusion base model."
        )
    lora_keys = sum(
        1 for k in tensor_keys if any(pat in k for pat in (".lora_down", ".lora_up", ".lora_A", ".lora_B"))
    )
    if lora_keys * 2 >= len(tensor_keys):
        raise ValueError(
            f"{unet_path} appears to be a LoRA adapter file ({lora_keys}/{len(tensor_keys)} LoRA keys), "
            "not a standalone diffusion base model."
        )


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
        if isinstance(header_dict, dict):
            _raise_if_adapter_checkpoint(header_dict, header_meta, unet_path, is_header=True)
        validate_h3_checkpoint_runtime(header_dict, header_meta, unet_path)

    storage_kind = detect_storage_kind(unet_path)
    if storage_kind != "non_rotational" and unet_path.endswith(".safetensors"):
        from ..pinned_memory import fadvise_sequential

        fadvise_sequential(unet_path)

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

    diffusion_model_prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)
    temp_sd = comfy.utils.state_dict_prefix_replace(sd, {diffusion_model_prefix: ""}, filter_keys=True)
    if len(temp_sd) > 0:
        sd = temp_sd
    else:
        # Also normalize clean outer `diffusion_model.` / `model.diffusion_model.` / `transformer.` prefixes if Comfy missed
        raw_keys_snapshot = list(sd.keys())
        allow_outer_tr = detect_outer_transformer_prefix(raw_keys_snapshot)
        stripped_sd: dict[str, Any] = {}
        detected_pref = ""
        for rk, rv in sd.items():
            sk, rem = strip_checkpoint_prefix(str(rk), allow_transformer_prefix=allow_outer_tr)
            if rem and not detected_pref:
                detected_pref = rem
            stripped_sd[sk] = rv
        if detected_pref and len(stripped_sd) == len(sd):
            sd = stripped_sd
            diffusion_model_prefix = detected_pref

    pre_sig = inspect_state_dict_signature(sd, metadata)
    pre_family, _ = detect_model_family(pre_sig)
    pre_fam_id = str(getattr(pre_family, "family_id", "unknown") or "unknown")
    remap_plan = KeyRemapPlan(family_id=pre_fam_id, prefix=str(diffusion_model_prefix or ""))
    pre_rules = resolve_family_key_rules(pre_fam_id)

    raw_quant_metadata_for_audit: dict[str, Any] | None = None
    if metadata and "_quantization_metadata" in metadata:
        raw_qm = metadata["_quantization_metadata"]
        try:
            qm_obj = json.loads(raw_qm) if isinstance(raw_qm, str) else raw_qm
        except (TypeError, ValueError) as exc:
            logging.warning("Ignoring malformed _quantization_metadata JSON before load: %s", exc)
            qm_obj = None
        if isinstance(qm_obj, Mapping):
            raw_quant_metadata_for_audit = {
                **dict(qm_obj),
                "layers": dict(qm_obj["layers"]) if isinstance(qm_obj.get("layers"), Mapping) else qm_obj.get("layers"),
            }
            if isinstance(qm_obj.get("layers"), Mapping):
                aligned_layers: dict[str, Any] = {}
                seen_aligned: dict[str, str] = {}
                allow_qm_tr = detect_outer_transformer_prefix(qm_obj["layers"].keys())
                for raw_layer, spec in qm_obj["layers"].items():
                    raw_s = str(raw_layer)
                    if remap_plan.prefix and raw_s.startswith(remap_plan.prefix):
                        no_pref = raw_s[len(remap_plan.prefix) :]
                    else:
                        no_pref, _ = strip_checkpoint_prefix(raw_s, allow_transformer_prefix=allow_qm_tr)
                    canon = pre_rules.canonicalize_module(no_pref) if pre_rules is not None else no_pref
                    if f"{no_pref}.weight" in sd or f"{no_pref}.scale_weight" in sd:
                        aligned_k = no_pref
                    elif f"{canon}.weight" in sd or f"{canon}.scale_weight" in sd:
                        aligned_k = canon
                    else:
                        aligned_k = no_pref
                    prev_s = seen_aligned.get(aligned_k)
                    if prev_s is not None and prev_s != raw_s:
                        raise KeyConflictError(
                            f"Quantization metadata layer collision: {prev_s!r} and {raw_s!r} both map to {aligned_k!r}"
                        )
                    seen_aligned[aligned_k] = raw_s
                    remap_plan.quant_layer_map[raw_s] = aligned_k
                    aligned_layers[aligned_k] = spec
                aligned_qm = {**dict(qm_obj), "layers": aligned_layers}
            else:
                aligned_qm = remap_plan.canonicalize_quant_metadata_layers(qm_obj, rules=pre_rules)
            if aligned_qm is not None:
                metadata = {
                    **metadata,
                    "_quantization_metadata": json.dumps(aligned_qm) if isinstance(raw_qm, str) else aligned_qm,
                }

    if custom_operations is None:
        sd, metadata = comfy.utils.convert_old_quants(sd, "", metadata=metadata)
    converted_sidecar_layers = tuple(str(k)[: -len(".comfy_quant")] for k in sd if str(k).endswith(".comfy_quant"))

    # Extract optional SVDQuant low-rank bypass weights (.lora_A / .lora_B or .lora_A.weight / .lora_B.weight)
    # preserving raw identity until after ComfyUI's convert_diffusers_mmdit / process_unet_state_dict run.
    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k in list(sd.keys()):
        if k.endswith(".lora_A.weight"):
            lora_pairs.setdefault(k[:-14], {})["A"] = sd.pop(k)
        elif k.endswith(".lora_B.weight"):
            lora_pairs.setdefault(k[:-14], {})["B"] = sd.pop(k)
        elif k.endswith(".lora_A"):
            lora_pairs.setdefault(k[:-7], {})["A"] = sd.pop(k)
        elif k.endswith(".lora_B"):
            lora_pairs.setdefault(k[:-7], {})["B"] = sd.pop(k)
    svd_scale = 1.0
    svd_key = next(
        (k for k in ("orbit_x2v_svdquant", "orbitx2v_svdquant", "orient_svdquant", "svdquant") if metadata and k in metadata),
        "orbit_x2v_svdquant",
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
        id_before_mmdit = {id(v): k for k, v in sd.items() if torch.is_tensor(v)}
        try:
            sd_mmdit = comfy.model_detection.convert_diffusers_mmdit(sd, "")
        except Exception:
            sd_mmdit = None
        if isinstance(sd_mmdit, dict) and sd_mmdit:
            mc_mmdit = comfy.model_detection.model_config_from_unet(sd_mmdit, "", metadata=metadata)
            if mc_mmdit is not None:
                mmdit_obs: dict[str, str] = {}
                for ok, ov in sd_mmdit.items():
                    if torch.is_tensor(ov) and id(ov) in id_before_mmdit:
                        mmdit_obs[id_before_mmdit[id(ov)]] = str(ok)
                remap_plan.record_observed_map(mmdit_obs, is_diffusers=True)
                sd = sd_mmdit
                model_config = mc_mmdit
    if model_config is None:
        _raise_if_adapter_checkpoint(sd, metadata, unet_path, is_header=False)
        raise ValueError(f"Could not detect diffusion model config for {unet_path}")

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

    if model_options.get("fp8_optimizations", False):
        model_config.optimizations["fp8"] = True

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
    resolved_fam_id = str(getattr(family_plugin, "family_id", "unknown") or "unknown")
    remap_plan.family_id = resolved_fam_id
    active_rules = resolve_family_key_rules(resolved_fam_id)
    header_audit = audit_checkpoint_header(sd, metadata, unet_path, family_id=resolved_fam_id)

    model = model_config.get_model(sd, "")

    # Rebuild any heterogeneous pruned submodules via the detected ModelFamilyPlugin
    dm = model.diffusion_model
    dm._orbit_storage_kind = storage_kind
    dm._orbit_ckpt_path = str(Path(unet_path).resolve())
    dm._orbit_ckpt_metadata = dict(metadata or {})
    rebuilt = 0
    if any(hasattr(dm, a) for a in ("blocks", "double_blocks", "transformer_blocks")):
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

    # Select before assigning weights. Cached rebuilds must keep the same policy.
    if lora_pairs and not disable_dynamic:
        disable_dynamic = True
        if comfy.model_patcher.CoreModelPatcher is not comfy.model_patcher.ModelPatcher:
            logging.info("OrbitX2V: using static ModelPatcher for %d embedded SVDQuant bypasses", len(lora_pairs))
    ModelPatcher = comfy.model_patcher.ModelPatcher if disable_dynamic else comfy.model_patcher.CoreModelPatcher
    model_patcher = ModelPatcher(
        model,
        load_device=load_device,
        offload_device=offload_device,
        fast_disk=comfy.storage.state_dict_fast_disk(sd),
    )
    if not comfy.model_management.is_device_cpu(offload_device):
        model.to(offload_device)

    # Single-pass weight load with instance-scoped observation of process_unet_state_dict & load_state_dict
    observed_load_res: dict[str, Any] = {"verified": False, "missing": (), "unexpected": ()}
    obs_cfg = getattr(model, "model_config", None)
    orig_process_fn = getattr(obs_cfg, "process_unet_state_dict", None) if obs_cfg is not None else None
    had_own_process = obs_cfg is not None and "process_unet_state_dict" in getattr(obs_cfg, "__dict__", {})
    orig_load_sd_fn = getattr(dm, "load_state_dict", None) if dm is not None else None
    had_own_load_sd = dm is not None and "load_state_dict" in getattr(dm, "__dict__", {})

    if obs_cfg is not None and callable(orig_process_fn):
        def _observed_process(in_sd: dict[str, Any]):
            id_to_in = {id(v): str(k) for k, v in in_sd.items() if torch.is_tensor(v)}
            out_sd = orig_process_fn(in_sd)
            if isinstance(out_sd, dict):
                obs_map: dict[str, str] = {}
                for out_k, ov in out_sd.items():
                    if torch.is_tensor(ov) and id(ov) in id_to_in:
                        obs_map[id_to_in[id(ov)]] = str(out_k)
                remap_plan.record_observed_map(obs_map)
            return out_sd

        obs_cfg.process_unet_state_dict = _observed_process

    if dm is not None and callable(orig_load_sd_fn):
        def _observed_load_sd(state_dict: Any, strict: bool = True, assign: bool = False):
            res = orig_load_sd_fn(state_dict, strict=strict, assign=assign)
            if isinstance(res, tuple) and len(res) >= 2:
                observed_load_res["verified"] = True
                observed_load_res["missing"] = tuple(str(x) for x in res[0])
                observed_load_res["unexpected"] = tuple(str(x) for x in res[1])
            return res

        dm.load_state_dict = _observed_load_sd

    try:
        model.load_model_weights(sd, "", assign=model_patcher.is_dynamic())
    finally:
        if obs_cfg is not None and callable(orig_process_fn):
            if had_own_process:
                obs_cfg.process_unet_state_dict = orig_process_fn
            else:
                try:
                    delattr(obs_cfg, "process_unet_state_dict")
                except Exception:
                    obs_cfg.process_unet_state_dict = orig_process_fn
        if dm is not None and callable(orig_load_sd_fn):
            if had_own_load_sd:
                dm.load_state_dict = orig_load_sd_fn
            else:
                try:
                    delattr(dm, "load_state_dict")
                except Exception:
                    dm.load_state_dict = orig_load_sd_fn

    if len(sd) > 0:
        if rebuilt or str(getattr(family_plugin, "family_id", "")).startswith("minimax_h3"):
            raise RuntimeError(f"Left over unconsumed keys in {unet_path}: {list(sd.keys())[:10]}")
        logging.warning(
            "Left over unconsumed keys in %s (%d): %s",
            unet_path,
            len(sd),
            list(sd.keys())[:10],
        )

    wrapped_n = 0
    if lora_pairs:
        resolved_bypasses, bypass_issues = remap_plan.resolve_and_validate_bypasses(
            dm=dm,
            lora_pairs=lora_pairs,
            svd_scale=svd_scale,
            rules=active_rules,
        )
        if bypass_issues:
            raise RuntimeError(
                f"Cannot attach SVDQuant bypass module(s) to {type(dm).__name__}: {'; '.join(bypass_issues[:4])}"
            )
        for canon_path, orig_mod, pair in resolved_bypasses.values():
            parts = canon_path.split(".")
            parent: Any = dm
            for p in parts[:-1]:
                parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
            setattr(parent, parts[-1], SVDQuantBypassLinear(orig_mod, pair["A"], pair["B"], scale=svd_scale))
            wrapped_n += 1
        comfy.model_management.archive_model_dtypes(dm)
        model_patcher.size = comfy.model_management.module_size(model)
        logging.info(f"OrbitX2VLoadH3UNET attached {wrapped_n} SVDQuant bypasses (scale={svd_scale}) for {unet_path}")

    remap_plan.reconcile_quant_metadata(
        dm=dm,
        raw_quant_metadata=raw_quant_metadata_for_audit,
        converted_sidecar_layers=converted_sidecar_layers,
        unexpected_keys=observed_load_res["unexpected"],
        rules=active_rules,
    )
    full_audit = finalize_load_audit(
        header_audit,
        consumption=LoadConsumptionAudit(
            load_verified=bool(observed_load_res["verified"]),
            missing_keys=tuple(observed_load_res["missing"]),
            unexpected_keys=tuple(observed_load_res["unexpected"]),
            unmapped_metadata=tuple(remap_plan.unmapped_metadata_layers),
            unresolved_bypasses=(),
            attached_bypasses=wrapped_n,
            remapped_keys_count=len(remap_plan.observed_key_map) + len(remap_plan.diffusers_key_map),
        ),
    )
    if dm is not None:
        dm._orbit_load_audit = full_audit
        dm._orbit_key_remap_plan = remap_plan
    model_patcher._orbit_load_audit = full_audit
    model_patcher.cached_patcher_init = (
        _reinit_pruned_diffusion_model,
        (unet_path, dict(model_options), int(parallel_workers), bool(disable_dynamic)),
    )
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


def _normalize_lora_state_dict(
    lora_sd: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, list[str]]]:
    """Normalize WanFun/USO/PEFT/Diffusers LoRA keys while tracking provenance to original keys."""
    if not lora_sd:
        return {}, {}
    has_wan_fun = any(str(k).startswith("lora_unet__") for k in lora_sd)
    has_uso = any(".processor.qkv_lora" in str(k) or ".processor.proj_lora" in str(k) for k in lora_sd)

    norm_sd: dict[str, torch.Tensor] = {}
    norm_to_orig: dict[str, list[str]] = {}
    for orig_k, tensor in lora_sd.items():
        k = str(orig_k)
        if has_wan_fun and k.startswith("lora_unet__"):
            k = "lora_unet_" + k[len("lora_unet__") :]
        if has_uso:
            k = (
                k.replace(".down.weight", ".lora_down.weight")
                .replace(".up.weight", ".lora_up.weight")
                .replace(".qkv_lora2.", ".txt_attn.qkv.")
                .replace(".qkv_lora1.", ".img_attn.qkv.")
                .replace(".proj_lora1.", ".img_attn.proj.")
                .replace(".proj_lora2.", ".txt_attn.proj.")
                .replace(".qkv_lora.", ".linear1_qkv.")
                .replace(".proj_lora.", ".linear2.")
                .replace(".processor.", ".")
            )
            if not k.startswith("diffusion_model."):
                k = f"diffusion_model.{k}"
        k = (
            k.replace(".lora_A.default.weight", ".lora_A.weight")
            .replace(".lora_B.default.weight", ".lora_B.weight")
            .replace(".lora_A.default", ".lora_A")
            .replace(".lora_B.default", ".lora_B")
            .replace(".lora.down.weight", ".lora_down.weight")
            .replace(".lora.up.weight", ".lora_up.weight")
        )
        norm_sd[k] = tensor
        norm_to_orig.setdefault(k, []).append(str(orig_k))
    return norm_sd, norm_to_orig


_ADAPTER_KEY_SUFFIXES: tuple[tuple[str, str], ...] = (
    (".lora_A.weight", "A"),
    (".lora_down.weight", "A"),
    (".lora_A", "A"),
    (".lora_down", "A"),
    (".lora_B.bias", "diff_b"),
    (".lora_B.weight", "B"),
    (".lora_up.weight", "B"),
    (".lora_B", "B"),
    (".lora_up", "B"),
    (".lora_mid.weight", "mid"),
    (".lora_mid", "mid"),
    (".down.weight", "A"),
    (".up.weight", "B"),
    (".hada_w1_a.weight", "hada_w1_a"),
    (".hada_w1_b.weight", "hada_w1_b"),
    (".hada_w2_a.weight", "hada_w2_a"),
    (".hada_w2_b.weight", "hada_w2_b"),
    (".hada_t1.weight", "hada_t1"),
    (".hada_t2.weight", "hada_t2"),
    (".hada_w1_a", "hada_w1_a"),
    (".hada_w1_b", "hada_w1_b"),
    (".hada_w2_a", "hada_w2_a"),
    (".hada_w2_b", "hada_w2_b"),
    (".hada_t1", "hada_t1"),
    (".hada_t2", "hada_t2"),
    (".lokr_w1_a.weight", "lokr_w1_a"),
    (".lokr_w1_b.weight", "lokr_w1_b"),
    (".lokr_w2_a.weight", "lokr_w2_a"),
    (".lokr_w2_b.weight", "lokr_w2_b"),
    (".lokr_w1.weight", "lokr_w1"),
    (".lokr_w2.weight", "lokr_w2"),
    (".lokr_t2.weight", "lokr_t2"),
    (".lokr_w1_a", "lokr_w1_a"),
    (".lokr_w1_b", "lokr_w1_b"),
    (".lokr_w2_a", "lokr_w2_a"),
    (".lokr_w2_b", "lokr_w2_b"),
    (".lokr_w1", "lokr_w1"),
    (".lokr_w2", "lokr_w2"),
    (".lokr_t2", "lokr_t2"),
    (".dora_scale", "dora_scale"),
    (".diff_b", "diff_b"),
    (".diff", "diff"),
    (".alpha", "alpha"),
)


def _extract_lora_pairs(lora_sd: Mapping[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    """Group LoRA / LoCon / LoHa / LoKr / DoRA / diff keys by module base name."""
    grouped: dict[str, dict[str, Any]] = {}
    for k, t in lora_sd.items():
        base = None
        role = None
        for suf, r in _ADAPTER_KEY_SUFFIXES:
            if k.endswith(suf):
                base = k[: -len(suf)]
                role = r
                break
        if base is None or role is None:
            continue
        entry = grouped.setdefault(base, {})
        entry.setdefault("_sd_keys", []).append(k)
        entry[role] = float(t.item()) if role == "alpha" else t
    return grouped


def _squeeze_linear_2d(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 4 and t.shape[2] == 1 and t.shape[3] == 1:
        return t.squeeze(-1).squeeze(-1)
    return t


def _collapse_tucker_lora(
    down: torch.Tensor,
    up: torch.Tensor,
    mid: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    down_2d = _squeeze_linear_2d(down)
    up_2d = _squeeze_linear_2d(up)
    if mid is None:
        return down_2d, up_2d
    mid_2d = _squeeze_linear_2d(mid)
    if mid_2d.ndim != 2 or down_2d.ndim != 2 or up_2d.ndim != 2:
        raise ValueError(
            f"Unsupported LoCon/Tucker tensor dims: down={tuple(down.shape)}, mid={tuple(mid.shape)}, up={tuple(up.shape)}"
        )
    if int(up_2d.shape[1]) != int(mid_2d.shape[0]) or int(mid_2d.shape[1]) != int(down_2d.shape[0]):
        raise ValueError(
            f"LoCon/Tucker rank mismatch: up={tuple(up_2d.shape)}, mid={tuple(mid_2d.shape)}, down={tuple(down_2d.shape)}"
        )
    up_eff = (up_2d.detach().float() @ mid_2d.detach().float()).to(dtype=up_2d.dtype if up_2d.is_floating_point() else torch.bfloat16)
    return down_2d, up_eff


def _materialize_loha_delta(entry: dict[str, Any]) -> tuple[torch.Tensor, float]:
    w1_a = _squeeze_linear_2d(entry["hada_w1_a"]).detach().float()
    w1_b = _squeeze_linear_2d(entry["hada_w1_b"]).detach().float()
    w2_a = _squeeze_linear_2d(entry["hada_w2_a"]).detach().float()
    w2_b = _squeeze_linear_2d(entry["hada_w2_b"]).detach().float()
    t1 = _squeeze_linear_2d(entry["hada_t1"]).detach().float() if "hada_t1" in entry else None
    t2 = _squeeze_linear_2d(entry["hada_t2"]).detach().float() if "hada_t2" in entry else None
    if t1 is not None:
        m1 = torch.einsum("ij,jr,ip->pr", t1, w1_b, w1_a)
    else:
        m1 = w1_a @ w1_b
    if t2 is not None:
        m2 = torch.einsum("ij,jr,ip->pr", t2, w2_b, w2_a)
    else:
        m2 = w2_a @ w2_b
    delta = m1 * m2
    rank = int(w1_b.shape[0])
    alpha = entry.get("alpha")
    alpha_scale = (float(alpha) / float(rank)) if (alpha is not None and rank > 0) else 1.0
    return delta, alpha_scale


def _materialize_lokr_delta(entry: dict[str, Any]) -> tuple[torch.Tensor, float]:
    dim: int | None = None
    if "lokr_w1" in entry:
        w1 = _squeeze_linear_2d(entry["lokr_w1"]).detach().float()
    else:
        w1_a = _squeeze_linear_2d(entry["lokr_w1_a"]).detach().float()
        w1_b = _squeeze_linear_2d(entry["lokr_w1_b"]).detach().float()
        dim = int(w1_b.shape[0])
        w1 = w1_a @ w1_b

    if "lokr_w2" in entry:
        w2 = _squeeze_linear_2d(entry["lokr_w2"]).detach().float()
    else:
        w2_a = _squeeze_linear_2d(entry["lokr_w2_a"]).detach().float()
        w2_b = _squeeze_linear_2d(entry["lokr_w2_b"]).detach().float()
        if dim is None:
            dim = int(w2_b.shape[0])
        if "lokr_t2" in entry:
            t2 = _squeeze_linear_2d(entry["lokr_t2"]).detach().float()
            w2 = torch.einsum("ij,jr,ip->pr", t2, w2_b, w2_a)
        else:
            w2 = w2_a @ w2_b

    delta = torch.kron(w1, w2)
    alpha = entry.get("alpha")
    alpha_scale = (float(alpha) / float(dim)) if (alpha is not None and dim is not None and dim > 0) else 1.0
    return delta, alpha_scale


def _classify_adapter_entry(entry: dict[str, Any]) -> str | None:
    if "A" in entry and "B" in entry:
        return "lora"
    if all(k in entry for k in ("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b")):
        return "loha"
    has_w1 = ("lokr_w1" in entry) or ("lokr_w1_a" in entry and "lokr_w1_b" in entry)
    has_w2 = ("lokr_w2" in entry) or ("lokr_w2_a" in entry and "lokr_w2_b" in entry)
    if has_w1 and has_w2:
        return "lokr"
    if "diff" in entry or "diff_b" in entry:
        return "diff"
    return None


def _adapter_edit(fn):
    @wraps(fn)
    def guarded(model_patcher_or_dm, *args, **kwargs):
        from .streaming import model_lifecycle_lock

        model = getattr(model_patcher_or_dm, "model", model_patcher_or_dm)
        dm = getattr(model, "diffusion_model", model_patcher_or_dm)
        if not isinstance(dm, torch.nn.Module):
            return fn(model_patcher_or_dm, *args, **kwargs)
        with model_lifecycle_lock(dm):
            owner = getattr(dm, "_orbit_block_streamer", None)
            edit = getattr(owner, "edit_weights", nullcontext)
            with edit():
                return fn(model_patcher_or_dm, *args, **kwargs)
    return guarded


@_adapter_edit
def apply_lora_to_svdquant_model(
    model_patcher_or_dm: Any,
    lora_sd: dict[str, torch.Tensor],
    *,
    strength_model: float = 1.0,
    log_unmatched: bool = False,
    source: str = "orbit",
) -> SVDQuantLoRAReport:
    """Attach LoRA/LoCon/LoHa/LoKr/DoRA/diff cleanly onto SVDQuantBypassLinear and quantized/plain Linear layers."""
    dm = getattr(getattr(model_patcher_or_dm, "model", model_patcher_or_dm), "diffusion_model", model_patcher_or_dm)
    if hasattr(dm, "diffusion_model"):
        dm = dm.diffusion_model

    norm_sd, norm_to_orig = _normalize_lora_state_dict(lora_sd)
    key_map = build_svdquant_lora_key_map(dm)
    pairs = _extract_lora_pairs(norm_sd)
    targets = _iter_linear_targets(dm)

    if float(strength_model) == 0.0:
        return SVDQuantLoRAReport(
            matched_keys=0,
            svdquant_wrapped_hits=0,
            standard_module_hits=0,
            total_lora_modules=len(pairs),
            unmatched_keys=[],
            wrapped_modules_newly_adapted=0,
        )

    matched = 0
    svd_hits = 0
    std_hits = 0
    newly_wrapped = 0
    unmatched: list[str] = []
    adapter_formats: dict[str, int] = {}
    dora_keys: list[str] = []
    consumed_sd_keys: list[str] = []
    validated_plan: list[tuple[str, str, str, dict[str, Any], Any, bool]] = []

    # Pass 1: Pre-validate all target modules & adapter shapes before mutating dm so mismatches are atomic.
    for lora_base, pair in pairs.items():
        fmt = _classify_adapter_entry(pair)
        if fmt is None:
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

        exp_out = int(out_slice[1]) if out_slice is not None else int(mod.out_features)
        exp_in = int(mod.in_features)

        if fmt == "lora":
            down_t, up_t = _collapse_tucker_lora(pair["A"], pair["B"], pair.get("mid"))
            if int(down_t.shape[1]) != exp_in or int(up_t.shape[0]) != exp_out:
                raise ValueError(
                    f"LoRA shape mismatch for '{lora_base}' -> '{mod_path}': "
                    f"adapter=(out={int(up_t.shape[0])}, in={int(down_t.shape[1])}) vs "
                    f"module=(out={exp_out}, in={exp_in}). "
                    "Pruned checkpoints require matching pruned LoRA weights or an unpruned control checkpoint."
                )
            if down_t.ndim != 2 or up_t.ndim != 2 or int(down_t.shape[0]) != int(up_t.shape[1]) or int(down_t.shape[0]) <= 0:
                raise ValueError(
                    f"LoRA rank mismatch for '{lora_base}' -> '{mod_path}': down={tuple(down_t.shape)}, up={tuple(up_t.shape)}"
                )
            pair = dict(pair)
            pair["_collapsed_A"] = down_t
            pair["_collapsed_B"] = up_t
        elif fmt == "loha":
            delta, alpha_scale = _materialize_loha_delta(pair)
            if delta.ndim != 2 or int(delta.shape[0]) != exp_out or int(delta.shape[1]) != exp_in:
                raise ValueError(
                    f"LoHa shape mismatch for '{lora_base}' -> '{mod_path}': "
                    f"delta={tuple(delta.shape)} vs module=({exp_out}, {exp_in})"
                )
            pair = dict(pair)
            pair["_materialized_delta"] = delta
            pair["_materialized_alpha_scale"] = alpha_scale
        elif fmt == "lokr":
            delta, alpha_scale = _materialize_lokr_delta(pair)
            if delta.ndim != 2 or int(delta.shape[0]) != exp_out or int(delta.shape[1]) != exp_in:
                raise ValueError(
                    f"LoKr shape mismatch for '{lora_base}' -> '{mod_path}': "
                    f"delta={tuple(delta.shape)} vs module=({exp_out}, {exp_in})"
                )
            pair = dict(pair)
            pair["_materialized_delta"] = delta
            pair["_materialized_alpha_scale"] = alpha_scale
        elif fmt == "diff":
            dw = pair.get("diff")
            db = pair.get("diff_b")
            if dw is not None and dw.ndim > 2:
                # Non-linear (e.g. Conv2D/Conv3D) delta: leave unmatched so hybrid ComfyUI patcher can handle it.
                unmatched.append(lora_base)
                continue
            if dw is not None and (dw.ndim != 2 or int(dw.shape[0]) != exp_out or int(dw.shape[1]) != exp_in):
                raise ValueError(
                    f"Diff weight shape mismatch for '{lora_base}' -> '{mod_path}': "
                    f"diff={tuple(dw.shape)} vs module=({exp_out}, {exp_in})"
                )
            if db is not None and (db.ndim != 1 or int(db.shape[0]) != exp_out):
                raise ValueError(
                    f"Diff bias shape mismatch for '{lora_base}' -> '{mod_path}': "
                    f"diff_b={tuple(db.shape)} vs expected=({exp_out},)"
                )

        if "diff_b" in pair and fmt != "diff":
            db = pair["diff_b"]
            if db.ndim != 1 or int(db.shape[0]) != exp_out:
                raise ValueError(
                    f"Diff bias shape mismatch for '{lora_base}' -> '{mod_path}': "
                    f"diff_b={tuple(db.shape)} vs expected=({exp_out},)"
                )
        if "dora_scale" in pair:
            ds = pair["dora_scale"].reshape(-1)
            if int(ds.shape[0]) != exp_out:
                raise ValueError(
                    f"DoRA scale shape mismatch for '{lora_base}' -> '{mod_path}': "
                    f"dora_scale={tuple(pair['dora_scale'].shape)} vs out={exp_out}"
                )

        if not isinstance(targets[mod_path], SVDQuantBypassLinear):
            SVDQuantBypassLinear.validate_wrap(targets[mod_path])
        validated_plan.append((lora_base, mod_path, fmt, pair, out_slice, swap_halves))

    dora_quant_warned = False

    # Pass 2: Wrap and attach verified adapters.
    for lora_base, mod_path, fmt, pair, out_slice, swap_halves in validated_plan:
        mod = targets[mod_path]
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

        eff_strength = float(strength_model)
        if fmt == "lora":
            down_t, up_t = pair["_collapsed_A"], pair["_collapsed_B"]
            dora_scale = pair.get("dora_scale")
            if dora_scale is not None:
                dora_keys.append(lora_base)
                base_w = getattr(mod.base, "weight", None)
                is_q = getattr(base_w, "_qdata", None) is not None
                if (
                    isinstance(base_w, torch.Tensor)
                    and not is_q
                    and base_w.is_floating_point()
                    and base_w.ndim == 2
                    and not was_svdq
                    and out_slice is None
                ):
                    rank = int(down_t.shape[0])
                    alpha = pair.get("alpha")
                    alpha_scale = float(alpha) / float(rank) if alpha is not None else 1.0
                    w_orig = base_w.detach().float()
                    delta = alpha_scale * (
                        up_t.detach().to(device=w_orig.device, dtype=torch.float32)
                        @ down_t.detach().to(device=w_orig.device, dtype=torch.float32)
                    )
                    w_eff = w_orig + eff_strength * delta
                    row_norm = w_eff.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8)
                    d_vec = dora_scale.detach().to(device=w_orig.device, dtype=torch.float32).reshape(-1, 1)
                    dora_delta = (d_vec / row_norm) * w_eff - w_orig
                    mod.add_delta_adapter(
                        dora_delta,
                        None,
                        strength=1.0,
                        out_slice=None,
                        swap_halves=swap_halves,
                        source=source,
                    )
                    adapter_formats["dora"] = adapter_formats.get("dora", 0) + 1
                else:
                    if not dora_quant_warned:
                        logging.warning(
                            "DoRA `dora_scale` detected on quantized/sliced layer (%s); attaching low-rank branch without dense weight norm recomputation.",
                            lora_base,
                        )
                        dora_quant_warned = True
                    mod.add_lora_adapter(
                        down_t,
                        up_t,
                        alpha=pair.get("alpha"),
                        strength=eff_strength,
                        out_slice=out_slice,
                        swap_halves=swap_halves,
                        source=source,
                    )
                    adapter_formats["dora_lowrank_fallback"] = adapter_formats.get("dora_lowrank_fallback", 0) + 1
            else:
                mod.add_lora_adapter(
                    down_t,
                    up_t,
                    alpha=pair.get("alpha"),
                    strength=eff_strength,
                    out_slice=out_slice,
                    swap_halves=swap_halves,
                    source=source,
                )
                fmt_label = "locon" if "mid" in pair else "lora"
                adapter_formats[fmt_label] = adapter_formats.get(fmt_label, 0) + 1
            if "diff_b" in pair:
                mod.add_delta_adapter(
                    None,
                    pair["diff_b"],
                    strength=eff_strength,
                    out_slice=out_slice,
                    swap_halves=swap_halves,
                    source=source,
                )
        elif fmt in ("loha", "lokr"):
            mod.add_delta_adapter(
                pair["_materialized_delta"],
                None,
                strength=eff_strength * float(pair["_materialized_alpha_scale"]),
                out_slice=out_slice,
                swap_halves=swap_halves,
                source=source,
            )
            adapter_formats[fmt] = adapter_formats.get(fmt, 0) + 1
        elif fmt == "diff":
            mod.add_delta_adapter(
                pair.get("diff"),
                pair.get("diff_b"),
                strength=eff_strength,
                out_slice=out_slice,
                swap_halves=swap_halves,
                source=source,
            )
            adapter_formats["diff"] = adapter_formats.get("diff", 0) + 1

        for nk in pair.get("_sd_keys", ()):
            consumed_sd_keys.extend(norm_to_orig.get(nk, [nk]))

        matched += 1
        if was_svdq:
            svd_hits += 1
        else:
            std_hits += 1

    if matched > 0:
        dm._orbit_weight_epoch = int(getattr(dm, "_orbit_weight_epoch", 0)) + 1

    if log_unmatched and unmatched:
        logging.warning(f"apply_lora_to_svdquant_model unmatched LoRA keys ({len(unmatched)}): {unmatched[:10]}")

    return SVDQuantLoRAReport(
        matched_keys=matched,
        svdquant_wrapped_hits=svd_hits,
        standard_module_hits=std_hits,
        total_lora_modules=len(pairs),
        unmatched_keys=unmatched,
        wrapped_modules_newly_adapted=newly_wrapped,
        adapter_formats=adapter_formats,
        dora_keys=dora_keys,
        consumed_sd_keys=list(dict.fromkeys(consumed_sd_keys)),
    )


@_adapter_edit
def clear_svdquant_lora_adapters(model_patcher_or_dm: Any, *, source: str | None = None) -> int:
    """Remove dynamic runtime LoRA/delta adapters (all or filtered by ``source``) from SVDQuantBypassLinear."""
    dm = getattr(getattr(model_patcher_or_dm, "model", model_patcher_or_dm), "diffusion_model", model_patcher_or_dm)
    if hasattr(dm, "diffusion_model"):
        dm = dm.diffusion_model
    mods_fn = getattr(dm, "modules", None)
    if not callable(mods_fn):
        return 0
    removed = 0
    for mod in mods_fn():
        if isinstance(mod, SVDQuantBypassLinear):
            removed += mod.clear_lora_adapters(source=source)
    if removed > 0:
        dm._orbit_weight_epoch = int(getattr(dm, "_orbit_weight_epoch", 0)) + 1
    return removed


@_adapter_edit
def fuse_svdquant_bypass_lora(
    model_patcher_or_dm: Any,
    *,
    rank: int = 128,
    source: str | None = None,
    oversample: int = 8,
    niter: int = 4,
) -> SVDQuantFusionReport:
    """Fuse SVDQuant bypass `(lora_A, lora_B)` and attached runtime LoRA adapters into a single bypass pair."""
    if int(rank) <= 0:
        raise ValueError(f"rank must be positive, got {rank}")
    dm = getattr(getattr(model_patcher_or_dm, "model", model_patcher_or_dm), "diffusion_model", model_patcher_or_dm)
    if hasattr(dm, "diffusion_model"):
        dm = dm.diffusion_model
    mods_fn = getattr(dm, "modules", None)
    if not callable(mods_fn):
        return SVDQuantFusionReport(0, int(rank), 1.0, 1.0, 0.0, 0)

    target_src = None if source is None else str(source)
    fused_layers = 0
    cleared_adapters = 0
    cos_vals: list[float] = []
    rel_vals: list[float] = []

    with torch.no_grad():
        for mod in mods_fn():
            if not isinstance(mod, SVDQuantBypassLinear) or not mod._lora_adapters:
                continue
            srcs = (
                mod._lora_sources
                if len(mod._lora_sources) == len(mod._lora_adapters)
                else ["orbit"] * len(mod._lora_adapters)
            )
            fuse_entries: list[tuple[torch.Tensor, torch.Tensor, float, tuple[int, int] | None]] = []
            keep_entries: list[tuple[tuple[torch.Tensor, torch.Tensor, float, tuple[int, int] | None], str]] = []
            for entry, src in zip(mod._lora_adapters, srcs):
                if target_src is None or src == target_src:
                    fuse_entries.append(entry)
                else:
                    keep_entries.append((entry, src))
            if not fuse_entries:
                continue

            fused_layers += 1
            out_f, in_f = int(mod.out_features), int(mod.in_features)
            target_dev = mod._target_adapter_device()
            if target_dev is None and mod.lora_A is not None:
                target_dev = mod.lora_A.device
            if target_dev is None:
                target_dev = fuse_entries[0][0].device
            target_dtype = mod.lora_A.dtype if mod.lora_A is not None else fuse_entries[0][0].dtype

            w_comp = torch.zeros((out_f, in_f), device=target_dev, dtype=torch.float32)
            if mod.lora_A is not None and mod.lora_B is not None:
                w_comp.addmm_(
                    mod.lora_B.to(device=target_dev, dtype=torch.float32),
                    mod.lora_A.to(device=target_dev, dtype=torch.float32),
                    beta=1.0,
                    alpha=float(mod.scale),
                )
            for down_raw, up_raw, eff_scale, slc in fuse_entries:
                d = down_raw.to(device=target_dev, dtype=torch.float32)
                u = up_raw.to(device=target_dev, dtype=torch.float32)
                if slc is None:
                    w_comp.addmm_(u, d, beta=1.0, alpha=float(eff_scale))
                else:
                    w_comp[slc[0] : slc[0] + slc[1]].addmm_(u, d, beta=1.0, alpha=float(eff_scale))

            min_dim = min(out_f, in_f)
            r_eff = min(int(rank), min_dim)
            w_norm = float(w_comp.norm().item())
            if min_dim <= r_eff + int(oversample):
                u_mat, s_vals, vh_mat = torch.linalg.svd(w_comp, full_matrices=False)
                s_sqrt = torch.sqrt(s_vals[:r_eff].clamp_min(0.0))
                b_r = u_mat[:, :r_eff] * s_sqrt.unsqueeze(0)
                a_r = vh_mat[:r_eff, :] * s_sqrt.unsqueeze(1)
            else:
                q_svd = min(r_eff + int(oversample), min_dim)
                u_mat, s_vals, v_mat = torch.svd_lowrank(w_comp, q=q_svd, niter=int(niter))
                s_sqrt = torch.sqrt(s_vals[:r_eff].clamp_min(0.0))
                b_r = u_mat[:, :r_eff] * s_sqrt.unsqueeze(0)
                a_r = (v_mat[:, :r_eff] * s_sqrt.unsqueeze(0)).t()

            w_rec = b_r @ a_r
            if w_norm > 1e-12:
                rel_vals.append(float((w_comp - w_rec).norm().item()) / w_norm)
                cos_vals.append(float(torch.nn.functional.cosine_similarity(w_comp.flatten(), w_rec.flatten(), dim=0).item()))
            else:
                rel_vals.append(0.0)
                cos_vals.append(1.0)

            mod.lora_A = torch.nn.Parameter(a_r.to(device=target_dev, dtype=target_dtype).contiguous(), requires_grad=False)
            mod.lora_B = torch.nn.Parameter(b_r.to(device=target_dev, dtype=target_dtype).contiguous(), requires_grad=False)
            mod.scale = 1.0
            cleared_adapters += len(fuse_entries)
            mod._lora_adapters = [e for e, _ in keep_entries]
            mod._lora_sources = [s for _, s in keep_entries]
            mod._invalidate_bypass_caches()
            del w_comp, w_rec

    if fused_layers > 0:
        dm._orbit_weight_epoch = int(getattr(dm, "_orbit_weight_epoch", 0)) + 1

    mean_cos = float(sum(cos_vals) / len(cos_vals)) if cos_vals else 1.0
    min_cos = float(min(cos_vals)) if cos_vals else 1.0
    mean_rel_l2 = float(sum(rel_vals) / len(rel_vals)) if rel_vals else 0.0
    return SVDQuantFusionReport(
        fused_layers=fused_layers,
        rank=int(rank),
        mean_cos=round(mean_cos, 6),
        min_cos=round(min_cos, 6),
        mean_rel_l2=round(mean_rel_l2, 6),
        cleared_adapters=cleared_adapters,
    )


@dataclass(frozen=True)
class MultiLoRACompileReport:
    mode: str
    layers_visited: int
    layers_compiled: int
    layers_compressed: int
    layers_skipped_error_guard: int
    total_adapters_before: int
    total_adapters_after: int
    total_rank_before: int
    total_rank_after: int
    total_bytes_before: int
    total_bytes_after: int
    max_rel_error: float


def compress_lowrank_pair_qr_svd(
    down_cat: torch.Tensor,
    up_cat: torch.Tensor,
    *,
    max_rel_error: float = 1e-2,
    max_rank: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float, bool]:
    """Narrow QR + small ``r x r`` SVD low-rank re-compression with strict Frobenius tail error guard."""
    if down_cat.ndim != 2 or up_cat.ndim != 2:
        raise ValueError(f"Expected 2D factors, got down={tuple(down_cat.shape)}, up={tuple(up_cat.shape)}")
    r_in = int(down_cat.shape[0])
    if r_in <= 1 or int(up_cat.shape[1]) != r_in:
        return down_cat, up_cat, 0.0, False
    if float(max_rel_error) < 0.0:
        raise ValueError(f"max_rel_error must be >= 0, got {max_rel_error}")
    if max_rank is not None and int(max_rank) <= 0:
        raise ValueError(f"max_rank must be positive, got {max_rank}")

    with torch.no_grad():
        b_f = up_cat.detach().to(dtype=torch.float32)
        a_tf = down_cat.detach().to(dtype=torch.float32).t()
        q_b, r_b = torch.linalg.qr(b_f, mode="reduced")
        q_a, r_a = torch.linalg.qr(a_tf, mode="reduced")
        core = r_b @ r_a.t()
        total_sq = float((core * core).sum().item())
        if total_sq <= 1e-24:
            z_d = torch.zeros((1, int(down_cat.shape[1])), device=down_cat.device, dtype=down_cat.dtype)
            z_u = torch.zeros((int(up_cat.shape[0]), 1), device=up_cat.device, dtype=up_cat.dtype)
            return z_d, z_u, 0.0, True

        u_mat, s_vals, vh_mat = torch.linalg.svd(core, full_matrices=False)
        r_eff = int(s_vals.shape[0])
        cap_k = min(r_eff, r_in - 1)
        if max_rank is not None:
            cap_k = min(cap_k, int(max_rank))
        if cap_k < 1:
            return down_cat, up_cat, 0.0, False

        s_sq = s_vals * s_vals
        chosen_k: int | None = None
        chosen_err = 0.0
        for k in range(1, cap_k + 1):
            tail_sq = float(s_sq[k:].sum().item()) if k < r_eff else 0.0
            rel_err = math.sqrt(max(0.0, tail_sq) / total_sq)
            if rel_err <= float(max_rel_error):
                chosen_k = k
                chosen_err = rel_err
                break
        if chosen_k is None:
            return down_cat, up_cat, 0.0, False

        s_sqrt = torch.sqrt(s_vals[:chosen_k].clamp_min(0.0))
        up_new = (
            ((q_b @ u_mat[:, :chosen_k]) * s_sqrt.unsqueeze(0))
            .to(device=up_cat.device, dtype=up_cat.dtype)
            .contiguous()
        )
        down_new = (
            ((vh_mat[:chosen_k, :] @ q_a.t()) * s_sqrt.unsqueeze(1))
            .to(device=down_cat.device, dtype=down_cat.dtype)
            .contiguous()
        )
        return down_new, up_new, float(chosen_err), True


def _compile_model_multilora_unlocked(
    model_patcher_or_dm: Any,
    *,
    mode: Literal["exact_concat", "qr_svd_compress"] = "exact_concat",
    max_rel_error: float = 1e-2,
    max_rank: int | None = None,
    source: str | None = None,
) -> MultiLoRACompileReport:
    dm = getattr(getattr(model_patcher_or_dm, "model", model_patcher_or_dm), "diffusion_model", model_patcher_or_dm)
    if hasattr(dm, "diffusion_model"):
        dm = dm.diffusion_model

    visited = 0
    compiled = 0
    compressed = 0
    skipped_guard = 0
    ab_sum = 0
    aa_sum = 0
    rb_sum = 0
    ra_sum = 0
    bb_sum = 0
    ba_sum = 0
    max_err = 0.0

    with torch.no_grad():
        for mod in dm.modules():
            if not isinstance(mod, SVDQuantBypassLinear) or not mod._lora_adapters:
                continue
            visited += 1
            res = mod.compile_lora_adapters(
                mode=mode,
                max_rel_error=float(max_rel_error),
                max_rank=max_rank,
                source=source,
            )
            if res["compiled"]:
                compiled += 1
            if res["compressed"]:
                compressed += 1
            skipped_guard += int(res["skipped_guard"])
            ab_sum += int(res["adapters_before"])
            aa_sum += int(res["adapters_after"])
            rb_sum += int(res["rank_before"])
            ra_sum += int(res["rank_after"])
            bb_sum += int(res["bytes_before"])
            ba_sum += int(res["bytes_after"])
            max_err = max(max_err, float(res["max_rel_error"]))

    if compiled > 0:
        dm._orbit_weight_epoch = int(getattr(dm, "_orbit_weight_epoch", 0)) + 1

    return MultiLoRACompileReport(
        mode=str(mode),
        layers_visited=visited,
        layers_compiled=compiled,
        layers_compressed=compressed,
        layers_skipped_error_guard=skipped_guard,
        total_adapters_before=ab_sum,
        total_adapters_after=aa_sum,
        total_rank_before=rb_sum,
        total_rank_after=ra_sum,
        total_bytes_before=bb_sum,
        total_bytes_after=ba_sum,
        max_rel_error=float(max_err),
    )


@_adapter_edit
def compile_model_multilora(
    model_patcher_or_dm: Any,
    *,
    mode: Literal["exact_concat", "qr_svd_compress"] = "exact_concat",
    max_rel_error: float = 1e-2,
    max_rank: int | None = None,
    source: str | None = None,
) -> MultiLoRACompileReport:
    """Compile stacked LoRA adapters across all ``SVDQuantBypassLinear`` layers."""
    return _compile_model_multilora_unlocked(
        model_patcher_or_dm,
        mode=mode,
        max_rel_error=max_rel_error,
        max_rank=max_rank,
        source=source,
    )


@dataclass
class MixedAdapterReport:
    """Summary of applying a mixed full-weight + LoRA adapter onto a quantized/SVDQuant model."""

    replaced_layers: list[str]
    updated_full_tensors: int
    skipped_full_tensors: list[str]
    lora_report: SVDQuantLoRAReport | None


def _get_submodule_by_path(root: torch.nn.Module, dotted: str) -> torch.nn.Module:
    cur: Any = root
    for part in dotted.split("."):
        cur = getattr(cur, part)
    return cur


def _set_submodule_by_path(root: torch.nn.Module, dotted: str, new_mod: torch.nn.Module) -> None:
    parts = dotted.split(".")
    parent: Any = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


class _AutoDeviceLinear(torch.nn.Linear):
    """Plain ``nn.Linear`` that follows input device/dtype when offloaded/streamed on tight-VRAM hosts."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        b = self.bias
        if w.device != x.device or w.dtype != x.dtype:
            w = w.to(device=x.device, dtype=x.dtype, non_blocking=False)
        if b is not None and (b.device != x.device or b.dtype != x.dtype):
            b = b.to(device=x.device, dtype=x.dtype, non_blocking=False)
        return torch.nn.functional.linear(x, w, b)


@_adapter_edit
def apply_mixed_adapter_to_svdquant_model(
    model_patcher_or_dm: Any,
    *,
    full_sd: Mapping[str, torch.Tensor] | None = None,
    lora_sd: Mapping[str, torch.Tensor] | None = None,
    strength_model: float = 1.0,
    dequantize_full_fn: Callable[[str, dict[str, torch.Tensor], torch.nn.Module], torch.Tensor] | None = None,
    target_dtype: torch.dtype = torch.bfloat16,
    log_unmatched: bool = False,
    source: str = "orbit",
) -> MixedAdapterReport:
    """Apply a mixed adapter (full/quantized layer overrides + LoRA deltas) onto an SVDQuant/packed model.

    Validates all replacement bundles, parameter/buffer shapes, and LoRA pairs before mutating the
    model so invalid adapters fail cleanly without partial state corruption. Quantized bundles keyed
    by ``<layer>.comfy_quant`` require ``dequantize_full_fn`` so packed/scaled weights are never
    silently treated as dense tensors. Replaced linears follow input device/dtype when streamed.
    """
    dm = getattr(getattr(model_patcher_or_dm, "model", model_patcher_or_dm), "diffusion_model", model_patcher_or_dm)
    if hasattr(dm, "diffusion_model"):
        dm = dm.diffusion_model

    pending_full = dict(full_sd or {})
    dm_params = dict(dm.named_parameters())
    dm_buffers = dict(dm.named_buffers())
    skipped_full: list[str] = []

    # Phase 1: Validate all quantized replacement bundles without mutating dm.
    planned_replacements: list[tuple[str, torch.nn.Module]] = []
    quant_layers = sorted({k[: -len(".comfy_quant")] for k in pending_full if k.endswith(".comfy_quant")})
    for layer_name in quant_layers:
        bundle: dict[str, torch.Tensor] = {}
        prefix = f"{layer_name}."
        for k in list(pending_full.keys()):
            if k.startswith(prefix):
                bundle[k[len(prefix) :]] = pending_full.pop(k)
        try:
            old_mod = _get_submodule_by_path(dm, layer_name)
        except AttributeError:
            skipped_full.extend(f"{prefix}{sub_k}" for sub_k in sorted(bundle))
            continue

        if not (hasattr(old_mod, "in_features") and hasattr(old_mod, "out_features")):
            raise ValueError(
                f"Cannot replace non-Linear module '{layer_name}' ({type(old_mod).__name__}) with dense Linear"
            )
        if dequantize_full_fn is None:
            raise ValueError(
                f"Quantized bundle '{layer_name}.comfy_quant' requires dequantize_full_fn; "
                "refusing to treat packed/scaled weight as dense."
            )
        w_dense = dequantize_full_fn(layer_name, bundle, old_mod)
        if w_dense.ndim != 2:
            raise ValueError(
                f"Expected 2D replacement weight for '{layer_name}', got shape {tuple(w_dense.shape)}"
            )
        in_f = int(old_mod.in_features)
        out_f = int(old_mod.out_features)
        if tuple(w_dense.shape) != (out_f, in_f):
            raise ValueError(
                f"Replacement weight shape mismatch for '{layer_name}': got {tuple(w_dense.shape)}, "
                f"expected ({out_f}, {in_f})"
            )
        old_w = getattr(old_mod, "weight", None)
        old_dev = old_w.device if isinstance(old_w, torch.Tensor) else torch.device("cpu")
        w_out = w_dense.to(device=old_dev, dtype=target_dtype).contiguous()
        bias_t = bundle.get("bias")
        old_b = getattr(old_mod, "bias", None)
        has_bias = bias_t is not None or old_b is not None
        b_out: torch.Tensor | None = None
        if has_bias:
            src_b = bias_t if bias_t is not None else old_b
            assert isinstance(src_b, torch.Tensor)
            if tuple(src_b.shape) != (out_f,):
                raise ValueError(
                    f"Replacement bias shape mismatch for '{layer_name}': got {tuple(src_b.shape)}, expected ({out_f},)"
                )
            b_out = src_b.detach().to(device=old_dev, dtype=target_dtype).contiguous()
        new_lin = _AutoDeviceLinear(in_f, out_f, bias=has_bias, dtype=target_dtype, device="meta")
        new_lin.weight = torch.nn.Parameter(w_out, requires_grad=False)
        if b_out is not None:
            new_lin.bias = torch.nn.Parameter(b_out, requires_grad=False)
        planned_replacements.append((layer_name, new_lin))

    # Phase 2: Validate all remaining unquantized full parameters & buffers and materialize
    # converted source tensors before mutating dm (rejecting meta tensors up front).
    prepared_copies: list[tuple[torch.Tensor, torch.Tensor]] = []
    for k in sorted(pending_full.keys()):
        v = pending_full[k]
        if k in dm_params:
            dst = dm_params[k]
            kind = "parameter"
        elif k in dm_buffers:
            dst = dm_buffers[k]
            kind = "buffer"
        else:
            skipped_full.append(k)
            continue
        if tuple(v.shape) != tuple(dst.shape):
            raise ValueError(f"Full {kind} shape mismatch for '{k}': got {tuple(v.shape)}, expected {tuple(dst.shape)}")
        if v.device.type == "meta" or dst.device.type == "meta":
            raise ValueError(f"Cannot copy meta tensor for full {kind} '{k}' (src={v.device}, dst={dst.device})")
        prepared_copies.append((dst, v.detach().to(device=dst.device, dtype=dst.dtype).contiguous()))

    # Phase 2b: Reject overlaps between quantized layer replacements and LoRA target modules
    # before mutating dm so deltas attached to replaced layers can never be silently dropped.
    if planned_replacements and lora_sd:
        replace_set = {layer_name for layer_name, _ in planned_replacements}
        norm_sd, _ = _normalize_lora_state_dict(lora_sd)
        key_map = build_svdquant_lora_key_map(dm)
        lora_pairs = _extract_lora_pairs(norm_sd)
        overlaps: list[str] = []
        for lora_base in sorted(lora_pairs):
            spec = key_map.get(lora_base)
            if spec is not None and spec[0] in replace_set:
                overlaps.append(spec[0])
        if overlaps:
            raise ValueError(
                f"Mixed adapter conflict: module(s) {sorted(set(overlaps))} appear in both "
                ".comfy_quant replacement and LoRA deltas; refusing to drop deltas on replaced layers."
            )

    # Phase 3: Apply LoRA deltas first (internally atomic via pre-validation) so any shape error
    # aborts cleanly before swapping tail layers or copying full params/buffers.
    lora_report: SVDQuantLoRAReport | None = None
    if lora_sd:
        lora_report = apply_lora_to_svdquant_model(
            model_patcher_or_dm,
            dict(lora_sd),
            strength_model=strength_model,
            log_unmatched=log_unmatched,
            source=source,
        )

    # Phase 4: Commit validated submodule replacements and materialized tensor copies with rollback.
    orig_layers: list[tuple[str, torch.nn.Module]] = [
        (layer_name, _get_submodule_by_path(dm, layer_name)) for layer_name, _ in planned_replacements
    ]
    replaced_layers: list[str] = []
    copy_backups: list[tuple[torch.Tensor, torch.Tensor]] = []
    try:
        for layer_name, new_lin in planned_replacements:
            _set_submodule_by_path(dm, layer_name, new_lin)
            replaced_layers.append(layer_name)
        with torch.no_grad():
            for dst, src_mat in prepared_copies:
                copy_backups.append((dst, dst.detach().clone()))
                dst.copy_(src_mat)
    except Exception:
        with torch.no_grad():
            for dst, backup in reversed(copy_backups):
                dst.copy_(backup)
        for layer_name, old_mod in reversed(orig_layers[: len(replaced_layers)]):
            _set_submodule_by_path(dm, layer_name, old_mod)
        raise
    updated_full = len(prepared_copies)

    if replaced_layers or updated_full > 0:
        dm._orbit_weight_epoch = int(getattr(dm, "_orbit_weight_epoch", 0)) + 1

    return MixedAdapterReport(
        replaced_layers=replaced_layers,
        updated_full_tensors=updated_full,
        skipped_full_tensors=skipped_full,
        lora_report=lora_report,
    )
