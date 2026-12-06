"""Heterogeneous pruned + SVDQuant MiniMax-H3 UNET loader."""

from __future__ import annotations

import importlib.metadata
import json
import logging
import re
from pathlib import Path
from typing import Any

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


class SVDQuantBypassLinear(torch.nn.Module):
    """Frozen quantized base linear + BF16 low-rank SVDQuant bypass (zero 3-bit repack)."""

    comfy_force_forward = True

    def __init__(
        self,
        base: torch.nn.Module,
        lora_A: torch.Tensor,
        lora_B: torch.Tensor,
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.base = base
        self.scale = float(scale)
        self.lora_A = torch.nn.Parameter(lora_A.to(torch.bfloat16).contiguous(), requires_grad=False)
        self.lora_B = torch.nn.Parameter(lora_B.to(torch.bfloat16).contiguous(), requires_grad=False)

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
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
        h = x.reshape(-1, x.shape[-1]) @ a.t()
        out.view(-1, out.shape[-1]).addmm_(h, b.t(), alpha=self.scale)
        return out


def load_pruned_diffusion_model(
    unet_path: str | Path,
    model_options: dict[str, Any] | None = None,
    disable_dynamic: bool = False,
    parallel_workers: int = 8,
):
    """Load heterogeneous block-pruned / mix-precision / SVDQuant MiniMax-H3 UNET."""
    import comfy.ldm.minimax.model as mm_model
    import comfy.model_detection
    import comfy.model_management
    import comfy.model_patcher
    import comfy.ops
    import comfy.storage
    import comfy.utils
    from .parallel_loader import load_safetensors_parallel, read_safetensors_header

    unet_path = str(unet_path)
    model_options = dict(model_options or {})
    if unet_path.endswith(".safetensors"):
        try:
            header_meta = read_safetensors_header(unet_path).get("__metadata__")
        except Exception:
            header_meta = None
        validate_w3a8_int8_runtime(header_meta, unet_path)

    if unet_path.endswith(".safetensors") and int(parallel_workers) > 1:
        sd, metadata = load_safetensors_parallel(unet_path, max_workers=int(parallel_workers))
    else:
        sd, metadata = comfy.utils.load_torch_file(unet_path, return_metadata=True)
    if unet_path.endswith(".safetensors"):
        from ..pinned_memory import fadvise_dontneed

        fadvise_dontneed(unet_path)
    validate_w3a8_int8_runtime(metadata, unet_path)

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
        (k for k in ("orbit_x2v_svdquant", "orbitx2v_svdquant", "orient_svdquant") if metadata and k in metadata),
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

    model = model_config.get_model(sd, "")

    # Rebuild any block whose MLP width or Attn head count differs from blocks.0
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

        hidden = dm.hidden_size
        head_dim = model_config.unet_config.get("attention_head_dim", 128)
        qk_eps = dm.blocks[0].attn.q_norm.eps
        blk_dtype = model_config.unet_config.get("dtype", None)
        rebuilt = 0
        for i, blk in enumerate(dm.blocks):
            fc1_w = sd.get(f"blocks.{i}.mlp.fc1.weight")
            if fc1_w is not None:
                ffn_i = fc1_w.shape[0] // 2
                if ffn_i != blk.mlp.fc1.out_features // 2:
                    blk.mlp = mm_model.MLP(hidden, ffn_i, dtype=blk_dtype, device=None, operations=ops)
                    rebuilt += 1
            qkv_w = sd.get(f"blocks.{i}.attn.qkv_proj.weight")
            if qkv_w is not None:
                heads_i = qkv_w.shape[0] // (3 * head_dim)
                if heads_i != blk.attn.heads:
                    blk.attn = mm_model.Attention(
                        hidden,
                        heads_i,
                        head_dim,
                        qk_eps,
                        gate_compress=(blk.attn.to_gate_compress is not None),
                        dtype=blk_dtype,
                        device=None,
                        operations=ops,
                    )
                    rebuilt += 1
        dm.requires_grad_(False)
        dm.eval()
        comfy.model_management.archive_model_dtypes(dm)
        if rebuilt:
            logging.info(f"OrbitX2VLoadH3UNET rebuilt {rebuilt} heterogeneous submodules in {unet_path}")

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
