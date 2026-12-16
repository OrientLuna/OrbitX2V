"""Structural model family registry, safetensors header inspection, and LoRA mapper plugins."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from ..dense.canonical_keys import (
    FluxKeyRules,
    HunyuanVideoKeyRules,
    Ltx2KeyRules,
    MiniMaxH3KeyRules,
    Wan22KeyRules,
    add_prefixed_aliases,
    detect_outer_transformer_prefix,
    strip_checkpoint_prefix,
)
from ..dense.checkpoint_inspection import (
    BlockLayout,
    QuantizationSummary,
    extract_block_layout,
    extract_quantization_summary,
)

_FC1_KEY_RE = re.compile(r"^blocks\.(\d+)\.mlp\.fc1\.weight$")
_QKV_KEY_RE = re.compile(r"^blocks\.(\d+)\.attn\.qkv_proj\.weight$")


def _strip_common_prefix(
    key: str,
    *,
    all_keys: Any = None,
    allow_transformer_prefix: bool | None = None,
) -> str:
    stripped, _ = strip_checkpoint_prefix(
        key,
        allow_transformer_prefix=allow_transformer_prefix,
        all_keys=all_keys,
    )
    return stripped


def _dtype_to_token(dt: torch.dtype) -> str:
    f8_e4m3 = getattr(torch, "float8_e4m3fn", None)
    f8_e5m2 = getattr(torch, "float8_e5m2", None)
    if f8_e4m3 is not None and dt == f8_e4m3:
        return "F8_E4M3"
    if f8_e5m2 is not None and dt == f8_e5m2:
        return "F8_E5M2"
    if dt == torch.bfloat16:
        return "BF16"
    if dt == torch.float16:
        return "F16"
    if dt == torch.float32:
        return "F32"
    if dt == torch.int8:
        return "I8"
    if dt == torch.uint8:
        return "U8"
    return str(dt).replace("torch.", "").upper()


def _has_mixed_bf16_int8_blocks(norm_keys: set[str], dtypes: Mapping[str, str]) -> bool:
    has_bf16_linear = False
    has_i8_scaled_linear = False
    for key in norm_keys:
        if not key.startswith("blocks.") or not key.endswith(".weight"):
            continue
        if not any(part in key for part in (".attn.qkv_proj.", ".attn.out_proj.", ".mlp.fc1.", ".mlp.fc2.")):
            continue
        dt = dtypes.get(key, "")
        if dt == "BF16":
            has_bf16_linear = True
        elif dt == "I8" and f"{key}_scale" in norm_keys:
            has_i8_scaled_linear = True
        if has_bf16_linear and has_i8_scaled_linear:
            return True
    return False


def _has_adaln_curve_grid(norm_keys: set[str], metadata: Mapping[str, str]) -> bool:
    if "adaln_t_table" in norm_keys or "h3_adaln_grid_size" in metadata:
        return True
    cfg_raw = metadata.get("config")
    if isinstance(cfg_raw, str) and "adaln_curve_grid" in cfg_raw:
        return True
    return False


def _is_h3_image_checkpoint(sig: "CheckpointSignature") -> bool:
    """Return True only when explicit MiniMax-H3-Image markers (pdd_sigmas / image_model) are present."""
    has_audio = any(
        k.startswith(("audio_in", "audio_out", "audio_embed")) or k == "final_layer.audio_out.weight"
        for k in sig.keys
    )
    if has_audio:
        return False
    if str(sig.metadata.get("task", "")).strip().lower() == "image":
        return True
    cfg_raw = sig.metadata.get("config")
    if isinstance(cfg_raw, str) and cfg_raw.strip():
        try:
            tr = json.loads(cfg_raw).get("transformer", {})
            if isinstance(tr, dict):
                if tr.get("image_model") == "minimax_h3_image" or "pdd_sigmas" in tr:
                    return True
        except Exception:
            if '"pdd_sigmas"' in cfg_raw or '"minimax_h3_image"' in cfg_raw:
                return True
    return False


def _extract_quant_formats(
    norm_keys: set[str],
    dtypes: Mapping[str, str],
    metadata: Mapping[str, str],
    shapes: Mapping[str, tuple[int, ...]] | None = None,
) -> tuple[str, ...]:
    return extract_quantization_summary(norm_keys, dtypes, metadata, shapes=shapes).legacy_quant_formats


def _infer_num_blocks(norm_keys: set[str]) -> int:
    return extract_block_layout(norm_keys).total_observed_blocks


def _detect_heterogeneity_and_svdquant(
    norm_keys: set[str],
    shapes: Mapping[str, tuple[int, ...]],
) -> tuple[bool, bool]:
    has_lora_a = any(k.endswith(".lora_A") or k.endswith(".lora_A.weight") for k in norm_keys)
    has_lora_b = any(k.endswith(".lora_B") or k.endswith(".lora_B.weight") for k in norm_keys)
    has_svdq = has_lora_a and has_lora_b

    fc1_shapes: set[tuple[int, ...]] = set()
    qkv_shapes: set[tuple[int, ...]] = set()
    for key, shp in shapes.items():
        if _FC1_KEY_RE.match(key):
            fc1_shapes.add(tuple(shp))
        elif _QKV_KEY_RE.match(key):
            qkv_shapes.add(tuple(shp))
    has_het = len(fc1_shapes) > 1 or len(qkv_shapes) > 1
    return has_svdq, has_het


@dataclass(frozen=True)
class ModelIdentity:
    """Orthogonal architectural, task, expert, and layout identity of a checkpoint."""

    family_id: str
    generation: str = "unknown"
    model_scale: str = "unknown"
    task: str = "unknown"
    resolution_profile: str = "unknown"
    implementation: str = "standard"
    expert_role: str = "unknown"
    checkpoint_layout: str = "single_model"
    evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["evidence"] = list(self.evidence)
        return d


@dataclass(frozen=True)
class CheckpointSignature:
    """Structural checkpoint signature derived purely from tensor names, shapes, dtypes, and metadata."""

    keys: frozenset[str]
    shapes: dict[str, tuple[int, ...]]
    dtypes: dict[str, str]
    metadata: dict[str, str]
    total_bytes: int
    num_blocks: int
    quant_formats: tuple[str, ...]
    has_svdquant_bypass: bool
    has_heterogeneous_blocks: bool
    block_layout: BlockLayout | None = None
    quantization: QuantizationSummary | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "num_tensors": len(self.keys),
            "total_bytes": int(self.total_bytes),
            "total_gib": round(float(self.total_bytes) / (1024.0**3), 3),
            "num_blocks": int(self.num_blocks),
            "quant_formats": list(self.quant_formats),
            "has_svdquant_bypass": bool(self.has_svdquant_bypass),
            "has_heterogeneous_blocks": bool(self.has_heterogeneous_blocks),
            "metadata_keys": sorted(self.metadata.keys()),
            "block_layout": self.block_layout.to_dict() if self.block_layout is not None else None,
            "quantization": self.quantization.to_dict() if self.quantization is not None else None,
        }


@dataclass(frozen=True)
class ModelWorkloadSpec:
    """Architectural and memory-footprint parameters used by policy recommenders."""

    family_id: str
    variant: str
    arch_type: Literal["dense_dit", "moe_dit"]
    unet_size_gib: float
    num_blocks: int
    text_encoder_size_gib: float = 0.0
    video_vae_size_gib: float = 1.4
    audio_vae_size_gib: float = 0.0
    width: int = 1024
    height: int = 576
    num_frames: int = 124
    moe_backbone_gib: float = 0.0
    moe_total_experts: int = 0
    moe_expert_mb: float = 0.0
    supports_block_streaming: bool = True
    supports_sage_fp8: bool = True
    supports_step_cache: bool = True
    supports_stage_isolation: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def inspect_safetensors_signature(path: str | Path) -> CheckpointSignature:
    """Inspect a .safetensors checkpoint or sharded *.safetensors.index.json in O(header) without reading payloads."""
    from ..dense.parallel_loader import read_safetensors_header

    p = Path(path)
    shard_paths: list[Path] = []
    if p.is_dir():
        indexes = sorted(p.glob("*.safetensors.index.json"))
        if indexes:
            p = indexes[0]
        else:
            shards = sorted(p.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"No safetensors or index.json found in {path}")
            shard_paths = shards

    if not shard_paths:
        if p.name.endswith(".index.json"):
            idx_obj = json.loads(p.read_text(encoding="utf-8"))
            weight_map = idx_obj.get("weight_map", {})
            seen_shards: list[str] = []
            for sname in weight_map.values():
                if sname not in seen_shards:
                    seen_shards.append(sname)
            if not seen_shards:
                raise ValueError(f"Empty weight_map in safetensors index: {p}")
            shard_paths = [p.parent / sname for sname in seen_shards]
        else:
            shard_paths = [p]

    raw_headers: list[dict[str, Any]] = []
    metadata: dict[str, str] = {}
    total_bytes = 0

    for spath in shard_paths:
        header, _ = read_safetensors_header(spath)
        raw_meta = header.pop("__metadata__", None) or {}
        for k, v in raw_meta.items():
            metadata.setdefault(str(k), v if isinstance(v, str) else json.dumps(v))
        raw_headers.append(header)

    raw_keys_all = [str(raw_k) for hdr in raw_headers for raw_k in hdr.keys()]
    allow_tr = detect_outer_transformer_prefix(raw_keys_all)
    norm_keys: set[str] = set()
    shapes: dict[str, tuple[int, ...]] = {}
    dtypes: dict[str, str] = {}

    for header in raw_headers:
        for raw_k, info in header.items():
            if not isinstance(info, dict):
                continue
            nk = _strip_common_prefix(str(raw_k), allow_transformer_prefix=allow_tr)
            norm_keys.add(nk)
            shapes[nk] = tuple(int(x) for x in info.get("shape", ()))
            dtypes[nk] = str(info.get("dtype", ""))
            offs = info.get("data_offsets", (0, 0))
            if len(offs) == 2:
                total_bytes += max(0, int(offs[1]) - int(offs[0]))

    block_layout = extract_block_layout(norm_keys, normalized=True)
    qsummary = extract_quantization_summary(norm_keys, dtypes, metadata, shapes=shapes)
    has_svdq, has_het = _detect_heterogeneity_and_svdquant(norm_keys, shapes)
    return CheckpointSignature(
        keys=frozenset(norm_keys),
        shapes=shapes,
        dtypes=dtypes,
        metadata=metadata,
        total_bytes=total_bytes,
        num_blocks=block_layout.total_expected_blocks,
        quant_formats=qsummary.legacy_quant_formats,
        has_svdquant_bypass=has_svdq,
        has_heterogeneous_blocks=has_het,
        block_layout=block_layout,
        quantization=qsummary,
    )


def inspect_state_dict_signature(
    sd: Mapping[str, torch.Tensor],
    metadata: Mapping[str, Any] | None = None,
) -> CheckpointSignature:
    """Inspect an in-memory state dict into a structural CheckpointSignature."""
    meta = {
        str(k): (v if isinstance(v, str) else json.dumps(v))
        for k, v in (metadata or {}).items()
    }
    raw_keys_all = [str(k) for k in sd.keys()]
    allow_tr = detect_outer_transformer_prefix(raw_keys_all)
    norm_keys: set[str] = set()
    shapes: dict[str, tuple[int, ...]] = {}
    dtypes: dict[str, str] = {}
    total_bytes = 0

    for raw_k, ten in sd.items():
        if not isinstance(ten, torch.Tensor):
            continue
        nk = _strip_common_prefix(str(raw_k), allow_transformer_prefix=allow_tr)
        norm_keys.add(nk)
        shapes[nk] = tuple(int(s) for s in ten.shape)
        dtypes[nk] = _dtype_to_token(ten.dtype)
        total_bytes += int(ten.numel()) * int(ten.element_size())

    block_layout = extract_block_layout(norm_keys, normalized=True)
    qsummary = extract_quantization_summary(norm_keys, dtypes, meta, shapes=shapes)
    has_svdq, has_het = _detect_heterogeneity_and_svdquant(norm_keys, shapes)
    return CheckpointSignature(
        keys=frozenset(norm_keys),
        shapes=shapes,
        dtypes=dtypes,
        metadata=meta,
        total_bytes=total_bytes,
        num_blocks=block_layout.total_expected_blocks,
        quant_formats=qsummary.legacy_quant_formats,
        has_svdquant_bypass=has_svdq,
        has_heterogeneous_blocks=has_het,
        block_layout=block_layout,
        quantization=qsummary,
    )


class ModelFamilyPlugin(ABC):
    """Plugin interface for structural model family detection and submodule customization."""

    family_id: str = ""
    display_name: str = ""
    arch_type: Literal["dense_dit", "moe_dit"] = "dense_dit"
    priority: int = 50

    @abstractmethod
    def match_signature(self, sig: CheckpointSignature) -> float:
        """Return confidence in [0.0, 1.0] from structural tensor keys/shapes/metadata only."""

    @abstractmethod
    def detect_subvariant(self, sig: CheckpointSignature) -> str:
        """Classify subvariant (e.g. w3a8_int8, pruned_svdquant, custom_finetune)."""

    @abstractmethod
    def build_workload_spec(
        self,
        sig: CheckpointSignature,
        *,
        width: int = 1024,
        height: int = 576,
        num_frames: int = 124,
    ) -> ModelWorkloadSpec:
        """Produce a ModelWorkloadSpec from this checkpoint's structural signature."""

    def detect_identity(self, sig: CheckpointSignature) -> ModelIdentity:
        """Return structured orthogonal identity attributes for this checkpoint."""
        return ModelIdentity(
            family_id=self.family_id or "unknown",
            task=self.detect_subvariant(sig),
        )

    def rebuild_heterogeneous_blocks(
        self,
        dm: torch.nn.Module,
        sd: dict[str, torch.Tensor],
        model_config: Any,
        ops: Any,
    ) -> int:
        """Optional hook to rebuild per-block pruned/heterogeneous submodules after config init."""
        return 0


class MiniMaxH3FamilyPlugin(ModelFamilyPlugin):
    """Structural plugin for MiniMax-H3 / MiniMini-H3 dense/pruned/SVDQuant/control/community variants."""

    family_id = "minimax_h3_dense"
    display_name = "MiniMax-H3 / MiniMini-H3 Dense DiT"
    arch_type = "dense_dit"
    priority = 100

    def match_signature(self, sig: CheckpointSignature) -> float:
        has_native_refiner = any(k.startswith("token_refiner.blocks.") for k in sig.keys)
        has_native_block0 = any(
            k.startswith("blocks.0.attn.qkv_proj.") or k.startswith("blocks.0.mlp.fc1.")
            for k in sig.keys
        )
        if has_native_refiner and has_native_block0:
            # Let MiniMaxH3ImageFamilyPlugin (priority=105) win cleanly when explicit image markers exist.
            return 0.50 if _is_h3_image_checkpoint(sig) else 0.99
        has_diffusers_refiner = any(k.startswith("token_refiner.refiner_blocks.") for k in sig.keys)
        has_diffusers_block0 = any(
            k.startswith("transformer_blocks.0.attn.to_q.") or k.startswith("transformer_blocks.0.ff.")
            for k in sig.keys
        )
        if has_diffusers_refiner and has_diffusers_block0:
            return 0.92
        return 0.0

    def detect_subvariant(self, sig: CheckpointSignature) -> str:
        qset = set(sig.quant_formats)
        meta_low = json.dumps(sig.metadata or {}, sort_keys=True).lower()
        has_gate_compress = any("to_gate_compress" in k for k in sig.keys)
        has_vsa_gates = any(("vsa_gate" in k.lower()) or ("vsagate" in k.lower()) or (".vsa." in k.lower()) for k in sig.keys)
        is_fasth3 = has_vsa_gates or ("fasth3" in meta_low) or ("fast_h3" in meta_low) or ("fastvideo" in meta_low)
        if "w3a8_int8" in qset:
            base = "w3a8_int8_pruned" if sig.has_heterogeneous_blocks else "w3a8_int8"
        elif sig.has_svdquant_bypass and sig.has_heterogeneous_blocks:
            base = "pruned_svdquant"
        elif sig.has_svdquant_bypass:
            base = "svdquant"
        elif sig.has_heterogeneous_blocks:
            base = f"pruned_{sig.quant_formats[0]}" if sig.quant_formats else "pruned"
        elif "bf16_int8_convrot" in qset:
            base = "hifi_mixed_bf16_int8_convrot"
        elif "nvfp4" in qset:
            base = "nvfp4"
        elif "asym_w4a8_int8" in qset or "w4a8" in qset:
            base = "w4a8"
        elif "int8_convrot" in qset:
            base = "int8_convrot"
        elif "int8" in qset:
            base = "int8"
        elif "fp8" in qset:
            base = "fp8"
        else:
            base = "dense_bf16"
        tag = f"{base}_ctrl" if has_gate_compress else base
        if is_fasth3:
            is_4step = ("4step" in meta_low or "4-step" in meta_low or "preview" in meta_low) and "omni" not in meta_low
            tag = f"{'fasth3_4step' if is_4step else 'fasth3_omni_8step'}_{tag}"
        if 16 <= int(sig.num_blocks) < 50:
            tag = f"{tag}_{int(sig.num_blocks)}b"
        return tag

    def build_workload_spec(
        self,
        sig: CheckpointSignature,
        *,
        width: int = 1024,
        height: int = 576,
        num_frames: int = 124,
    ) -> ModelWorkloadSpec:
        size_gib = max(0.1, round(sig.total_bytes / (1024.0**3), 3))
        return ModelWorkloadSpec(
            family_id=self.family_id,
            variant=self.detect_subvariant(sig),
            arch_type="dense_dit",
            unet_size_gib=size_gib,
            num_blocks=sig.num_blocks or 50,
            text_encoder_size_gib=14.5,
            video_vae_size_gib=1.4,
            audio_vae_size_gib=0.5,
            width=int(width),
            height=int(height),
            num_frames=int(num_frames),
            supports_block_streaming=True,
            supports_sage_fp8=True,
            supports_step_cache=True,
            supports_stage_isolation=True,
        )

    def detect_identity(self, sig: CheckpointSignature) -> ModelIdentity:
        """Return structured orthogonal identity attributes for MiniMax-H3 checkpoints."""
        has_av = any(k.startswith(("audio_in", "audio_out", "audio_patch_proj")) for k in sig.keys)
        return ModelIdentity(
            family_id=self.family_id,
            generation="h3",
            model_scale="minimini_h3" if sig.has_heterogeneous_blocks else "h3",
            task="av" if has_av else "video",
            implementation=self.detect_subvariant(sig),
            checkpoint_layout="single_model",
            evidence=("token_refiner.blocks",) if any("token_refiner" in k for k in sig.keys) else (),
        )

    def rebuild_heterogeneous_blocks(
        self,
        dm: torch.nn.Module,
        sd: dict[str, torch.Tensor],
        model_config: Any,
        ops: Any,
    ) -> int:
        if not hasattr(dm, "blocks") or not len(dm.blocks):
            return 0
        try:
            import comfy.ldm.minimax.model as mm_model
        except ImportError:
            return 0

        hidden = getattr(dm, "hidden_size", None)
        first_blk = dm.blocks[0]
        if hidden is None or not hasattr(first_blk, "attn") or not hasattr(first_blk.attn, "q_norm"):
            return 0
        head_dim = model_config.unet_config.get("attention_head_dim", 128)
        qk_eps = first_blk.attn.q_norm.eps
        blk_dtype = model_config.unet_config.get("dtype", None)
        rebuilt = 0
        for i, blk in enumerate(dm.blocks):
            fc1_w = sd.get(f"blocks.{i}.mlp.fc1.weight")
            if fc1_w is not None and hasattr(blk, "mlp") and hasattr(blk.mlp, "fc1"):
                ffn_i = fc1_w.shape[0] // 2
                if ffn_i > 0 and ffn_i != blk.mlp.fc1.out_features // 2:
                    blk.mlp = mm_model.MLP(hidden, ffn_i, dtype=blk_dtype, device=None, operations=ops)
                    rebuilt += 1
            qkv_w = sd.get(f"blocks.{i}.attn.qkv_proj.weight")
            if qkv_w is not None and hasattr(blk, "attn") and hasattr(blk.attn, "heads"):
                heads_i = qkv_w.shape[0] // (3 * head_dim)
                if heads_i > 0 and heads_i != blk.attn.heads:
                    blk.attn = mm_model.Attention(
                        hidden,
                        heads_i,
                        head_dim,
                        qk_eps,
                        gate_compress=(getattr(blk.attn, "to_gate_compress", None) is not None),
                        dtype=blk_dtype,
                        device=None,
                        operations=ops,
                    )
                    rebuilt += 1
        return rebuilt


H3_TEXT_ENCODER_PROFILES: dict[str, dict[str, Any]] = {
    "qwen3vl_32b_nvfp4": {"size_gib": 14.6, "label": "Qwen3-VL-32B NVFP4/AWQ"},
    "qwen3vl_32b_int8": {"size_gib": 25.3, "label": "Qwen3-VL-32B INT8 ConvRot"},
    "qwen3vl_32b_bf16_mixed": {"size_gib": 30.6, "label": "Qwen3-VL-32B High-Precision Quant"},
    "qwen35_9b_te_pk": {"size_gib": 6.8, "label": "Qwen3.5-9B W4A8 + Plato's Key (TE-PK)"},
}

H3_VAE_PROFILES: dict[str, dict[str, Any]] = {
    "std_video_vae_fp16": {"size_gib": 4.9, "label": "Standard H3 36L Video VAE FP16"},
    "fast_24l_bf16": {"size_gib": 3.1, "label": "Fast 24L Non-Causal Video VAE BF16"},
    "h3_vae_mt": {"size_gib": 4.9, "label": "H3-VAE-MT Multi-Turn Fidelity Video VAE"},
    "h3_image_vae_fp16": {"size_gib": 1.1, "label": "MiniMax-H3-Image VAE FP16"},
}


class MiniMaxH3ImageFamilyPlugin(MiniMaxH3FamilyPlugin):
    """Structural plugin for MiniMax-H3-Image / P-H3-Image dense image DiT checkpoints (no audio stream)."""

    family_id = "minimax_h3_image"
    display_name = "MiniMax-H3-Image / P-H3-Image DiT"
    arch_type = "dense_dit"
    priority = 105

    def match_signature(self, sig: CheckpointSignature) -> float:
        has_native_refiner = any(k.startswith("token_refiner.blocks.") for k in sig.keys)
        has_native_block0 = any(
            k.startswith("blocks.0.attn.qkv_proj.") or k.startswith("blocks.0.mlp.fc1.")
            for k in sig.keys
        )
        if has_native_refiner and has_native_block0 and _is_h3_image_checkpoint(sig):
            return 0.99
        return 0.0

    def detect_subvariant(self, sig: CheckpointSignature) -> str:
        qset = set(sig.quant_formats)
        if "nvfp4" in qset:
            return "image_nvfp4"
        if "asym_w4a8_int8" in qset or "w4a8" in qset:
            return "image_w4a8"
        if "int8_convrot" in qset:
            return "image_int8_convrot"
        if "int8" in qset:
            return "image_int8"
        if "fp8" in qset:
            return "image_fp8"
        return "image_dense_bf16"

    def build_workload_spec(
        self,
        sig: CheckpointSignature,
        *,
        width: int = 1024,
        height: int = 1024,
        num_frames: int = 1,
        te_profile: str = "qwen3vl_32b_nvfp4",
    ) -> ModelWorkloadSpec:
        size_gib = max(0.1, round(sig.total_bytes / (1024.0**3), 3))
        te_gib = float(H3_TEXT_ENCODER_PROFILES.get(te_profile, H3_TEXT_ENCODER_PROFILES["qwen3vl_32b_nvfp4"])["size_gib"])
        return ModelWorkloadSpec(
            family_id=self.family_id,
            variant=self.detect_subvariant(sig),
            arch_type="dense_dit",
            unet_size_gib=size_gib,
            num_blocks=sig.num_blocks or 50,
            text_encoder_size_gib=te_gib,
            video_vae_size_gib=float(H3_VAE_PROFILES["h3_image_vae_fp16"]["size_gib"]),
            audio_vae_size_gib=0.0,
            width=int(width),
            height=int(height),
            num_frames=max(1, int(num_frames)),
            supports_block_streaming=True,
            supports_sage_fp8=True,
            supports_step_cache=True,
            supports_stage_isolation=True,
        )


class LingBotMoEFamilyPlugin(ModelFamilyPlugin):
    """Structural plugin for 30B-A3B Wan-lineage MoE video DiT models."""

    family_id = "lingbot_moe"
    display_name = "LingBot-Video 30B-A3B MoE"
    arch_type = "moe_dit"
    priority = 90

    def match_signature(self, sig: CheckpointSignature) -> float:
        has_experts = any(("experts." in k or ".router" in k or ".moe.gate" in k) for k in sig.keys)
        has_wan_attn = any((".cross_attn." in k or ".self_attn." in k) for k in sig.keys)
        if has_experts and has_wan_attn:
            return 0.96
        if has_experts and sig.num_blocks >= 44:
            return 0.85
        return 0.0

    def detect_subvariant(self, sig: CheckpointSignature) -> str:
        return f"moe_{sig.quant_formats[0]}" if sig.quant_formats else "moe_sdnq_uint4"

    def build_workload_spec(
        self,
        sig: CheckpointSignature,
        *,
        width: int = 832,
        height: int = 480,
        num_frames: int = 25,
    ) -> ModelWorkloadSpec:
        total_gib = round(sig.total_bytes / (1024.0**3), 3)
        return ModelWorkloadSpec(
            family_id=self.family_id,
            variant=self.detect_subvariant(sig),
            arch_type="moe_dit",
            unet_size_gib=total_gib if total_gib > 1.0 else 44.0,
            num_blocks=sig.num_blocks or 48,
            text_encoder_size_gib=6.0,
            video_vae_size_gib=1.2,
            audio_vae_size_gib=0.0,
            width=int(width),
            height=int(height),
            num_frames=int(num_frames),
            moe_backbone_gib=8.5,
            moe_total_experts=(sig.num_blocks or 48) * 128,
            moe_expert_mb=5.8,
            supports_block_streaming=False,
            supports_sage_fp8=True,
            supports_step_cache=True,
            supports_stage_isolation=True,
        )


class Magi2MoEFamilyPlugin(ModelFamilyPlugin):
    """Structural plugin for 114B NVFP4 MoE video DiT models."""

    family_id = "magi2_moe"
    display_name = "MAGI-2 114B MoE"
    arch_type = "moe_dit"
    priority = 85

    def match_signature(self, sig: CheckpointSignature) -> float:
        has_experts = any(("experts." in k or ".router" in k or "moe" in k or "moe_mlp.W_gate" in k) for k in sig.keys)
        has_magi_meta = "magi" in sig.metadata.get("model_type", "").lower() or any(
            "dense_layers" in k or "gate_up_proj" in k or "moe_mlp.W_gate" in k for k in sig.keys
        )
        if has_experts and (has_magi_meta or (34 <= sig.num_blocks <= 42 and "nvfp4" in sig.quant_formats)):
            return 0.94
        return 0.0

    def detect_subvariant(self, sig: CheckpointSignature) -> str:
        return "moe_nvfp4" if "nvfp4" in sig.quant_formats else "moe_custom"

    def build_workload_spec(
        self,
        sig: CheckpointSignature,
        *,
        width: int = 960,
        height: int = 540,
        num_frames: int = 49,
    ) -> ModelWorkloadSpec:
        total_gib = round(sig.total_bytes / (1024.0**3), 3)
        return ModelWorkloadSpec(
            family_id=self.family_id,
            variant=self.detect_subvariant(sig),
            arch_type="moe_dit",
            unet_size_gib=total_gib if total_gib > 1.0 else 68.0,
            num_blocks=sig.num_blocks or 40,
            text_encoder_size_gib=12.0,
            video_vae_size_gib=1.6,
            audio_vae_size_gib=0.0,
            width=int(width),
            height=int(height),
            num_frames=int(num_frames),
            moe_backbone_gib=9.941,
            moe_total_experts=36 * 64,
            moe_expert_mb=24.0,
            supports_block_streaming=False,
            supports_sage_fp8=True,
            supports_step_cache=True,
            supports_stage_isolation=True,
        )


class HunyuanVideoFamilyPlugin(ModelFamilyPlugin):
    """Structural plugin for HunyuanVideo 13B and HunyuanVideo-1.5 (8.3B / 1080p SR) DiT weights."""

    family_id = "hunyuan_video_dense"
    display_name = "HunyuanVideo / HunyuanVideo-1.5 Dense DiT"
    arch_type = "dense_dit"
    priority = 85

    def match_signature(self, sig: CheckpointSignature) -> float:
        has_double = any("double_blocks." in k for k in sig.keys)
        has_hy_specific = any(
            "txt_in.individual_token_refiner." in k
            or "img_in.proj." in k
            or "cond_type_embedding" in k
            or "byt5" in k
            for k in sig.keys
        )
        if has_double and has_hy_specific:
            return 0.94
        return 0.0

    def detect_subvariant(self, sig: CheckpointSignature) -> str:
        q_suf = f"_{sig.quant_formats[0]}" if sig.quant_formats else "_bf16"
        img_in_shape = next(
            (tuple(shape) for k, shape in sig.shapes.items() if k.endswith("img_in.proj.weight")),
            (),
        )
        is_1080p_sr_channels = len(img_in_shape) >= 2 and int(img_in_shape[1]) == 98
        meta_low = json.dumps(sig.metadata or {}, sort_keys=True).lower()
        has_hy15_markers = any(
            "cond_type_embedding" in k or "byt5" in k or "vision_in." in k for k in sig.keys
        ) or ("hunyuanvideo1.5" in meta_low or "hunyuan_15" in meta_low or "vision_in_dim" in meta_low)
        if has_hy15_markers:
            if (
                is_1080p_sr_channels
                or "1080p" in meta_low
                or any("sr_" in k or "upsampler" in k for k in sig.keys)
            ):
                return f"hunyuan_15_1080p_sr{q_suf}"
            return f"hunyuan_15_8b{q_suf}"
        return f"hunyuan_13b{q_suf}"

    def detect_identity(self, sig: CheckpointSignature) -> ModelIdentity:
        evidence: list[str] = []
        meta_low = json.dumps(sig.metadata or {}, sort_keys=True).lower()
        model_type = str(sig.metadata.get("model_type", "")).strip().lower()
        img_in_shape = next(
            (tuple(shape) for k, shape in sig.shapes.items() if k.endswith("img_in.proj.weight")),
            (),
        )
        is_1080p_sr_channels = len(img_in_shape) >= 2 and int(img_in_shape[1]) == 98
        has_hy15_markers = any(
            "cond_type_embedding" in k or "byt5" in k or "vision_in." in k for k in sig.keys
        ) or ("1.5" in model_type or "hunyuanvideo1.5" in meta_low or "vision_in_dim" in meta_low)
        if any("cond_type_embedding" in k for k in sig.keys):
            evidence.append("cond_type_embedding")
        if any("byt5" in k for k in sig.keys):
            evidence.append("byt5")
        if img_in_shape:
            evidence.append(f"img_in.proj:{list(img_in_shape)}")
        if model_type:
            evidence.append(f"model_type:{model_type}")

        generation = "hunyuan_1.5" if has_hy15_markers else "hunyuan_13b"
        model_scale = "8.3b" if has_hy15_markers else "13b"
        task = "unknown"
        res_profile = "unknown"
        if is_1080p_sr_channels or "1080p" in meta_low or "_sr" in model_type or any("sr_" in k or "upsampler" in k for k in sig.keys):
            task = "sr"
            res_profile = "1080p"
        elif "i2v" in model_type:
            task = "i2v"
            if "720p" in model_type or "720p" in meta_low:
                res_profile = "720p"
        elif "t2v" in model_type:
            task = "t2v"
            if "480p" in model_type or "480p" in meta_low:
                res_profile = "480p"
            elif "720p" in model_type or "720p" in meta_low:
                res_profile = "720p"
        elif len(img_in_shape) >= 2 and int(img_in_shape[1]) == 33 and not has_hy15_markers:
            task = "i2v"

        return ModelIdentity(
            family_id=self.family_id,
            generation=generation,
            model_scale=model_scale,
            task=task,
            resolution_profile=res_profile,
            implementation=self.detect_subvariant(sig),
            checkpoint_layout="single_model",
            evidence=tuple(evidence),
        )

    def build_workload_spec(
        self,
        sig: CheckpointSignature,
        *,
        width: int = 1280,
        height: int = 720,
        num_frames: int = 81,
    ) -> ModelWorkloadSpec:
        size_gib = max(0.1, round(sig.total_bytes / (1024.0**3), 3))
        variant = self.detect_subvariant(sig)
        te_gib = 9.0 if "hunyuan_15_" in variant else 8.5
        vae_gib = 2.4 if "hunyuan_15_" in variant else 0.5
        return ModelWorkloadSpec(
            family_id=self.family_id,
            variant=variant,
            arch_type="dense_dit",
            unet_size_gib=size_gib,
            num_blocks=sig.num_blocks or (54 if "hunyuan_15_" in variant else 60),
            text_encoder_size_gib=te_gib,
            video_vae_size_gib=vae_gib,
            audio_vae_size_gib=0.0,
            width=int(width),
            height=int(height),
            num_frames=int(num_frames),
            supports_block_streaming=True,
            supports_sage_fp8=False,
            supports_step_cache=True,
            supports_stage_isolation=True,
        )


class Ltx2FamilyPlugin(ModelFamilyPlugin):
    """Structural plugin for Lightricks LTX-2 / LTX-2.3 / LTX-2.5 joint audio-video DiTs."""

    family_id = "ltx2_av_dit"
    display_name = "LTX-2 / LTX-2.5 Audio-Video DiT"
    arch_type = "dense_dit"
    priority = 85

    def match_signature(self, sig: CheckpointSignature) -> float:
        has_tr_blocks = any("transformer_blocks." in k for k in sig.keys)
        has_av = any(
            marker in k
            for k in sig.keys
            for marker in ("audio_patchify_proj", "audio_adaln_single", "video_to_audio", "audio_to_video")
        )
        if has_tr_blocks and has_av:
            return 0.95
        if has_tr_blocks and "ltx" in str(sig.metadata).lower():
            return 0.90
        return 0.0

    def detect_subvariant(self, sig: CheckpointSignature) -> str:
        fmts = set(sig.quant_formats)
        if "nvfp4" in fmts:
            return "ltx25_22b_nvfp4"
        if "int8_convrot" in fmts or "int8" in fmts:
            return "ltx25_22b_int8_convrot"
        if "w4a8" in fmts or "asym_w4a8_int8" in fmts:
            return "ltx25_22b_w4a8"
        if "fp8" in fmts or "fp8_e4m3fn" in fmts:
            return "ltx25_22b_fp8"
        return "ltx25_22b_bf16"

    def build_workload_spec(
        self,
        sig: CheckpointSignature,
        *,
        width: int = 1280,
        height: int = 720,
        num_frames: int = 97,
    ) -> ModelWorkloadSpec:
        size_gib = max(0.1, round(sig.total_bytes / (1024.0**3), 3))
        return ModelWorkloadSpec(
            family_id=self.family_id,
            variant=self.detect_subvariant(sig),
            arch_type="dense_dit",
            unet_size_gib=size_gib,
            num_blocks=sig.num_blocks or 48,
            text_encoder_size_gib=14.3,
            video_vae_size_gib=1.4,
            audio_vae_size_gib=0.35,
            width=int(width),
            height=int(height),
            num_frames=int(num_frames),
            supports_block_streaming=True,
            supports_sage_fp8=False,
            supports_step_cache=True,
            supports_stage_isolation=True,
        )


class FluxFamilyPlugin(ModelFamilyPlugin):
    """Structural plugin for Black Forest Labs Flux.1 / Flux.2 dual+single-stream dense DiT checkpoints."""

    family_id = "flux_dense"
    display_name = "Flux Dense DiT"
    arch_type = "dense_dit"
    priority = 84

    def match_signature(self, sig: CheckpointSignature) -> float:
        has_hy_markers = any(
            "txt_in.individual_token_refiner." in k
            or "img_in.proj." in k
            or "cond_type_embedding" in k
            or "byt5" in k
            for k in sig.keys
        )
        if has_hy_markers:
            return 0.0
        has_double = any("double_blocks." in k for k in sig.keys)
        has_flux_markers = (
            "img_in.weight" in sig.keys
            or "txt_in.weight" in sig.keys
            or any(k.startswith(("vector_in.", "guidance_in.")) for k in sig.keys)
        )
        if has_double and has_flux_markers:
            return 0.93
        # Diffusers Flux layout (`transformer_blocks.` + `single_transformer_blocks.` + `x_embedder.` / `context_embedder.`)
        has_diff_flux = (
            any(k.startswith("transformer_blocks.") for k in sig.keys)
            and any(k.startswith("single_transformer_blocks.") for k in sig.keys)
            and any(k.startswith(("x_embedder.", "context_embedder.")) for k in sig.keys)
        )
        if has_diff_flux:
            return 0.91
        return 0.0

    def detect_subvariant(self, sig: CheckpointSignature) -> str:
        q_suf = f"_{sig.quant_formats[0]}" if sig.quant_formats else "_bf16"
        return f"flux{q_suf}"

    def detect_identity(self, sig: CheckpointSignature) -> ModelIdentity:
        has_guidance = any(k.startswith("guidance_in.") for k in sig.keys)
        evidence = ["double_blocks"]
        if has_guidance:
            evidence.append("guidance_in")
        return ModelIdentity(
            family_id=self.family_id,
            generation="flux",
            model_scale="12b" if sig.num_blocks >= 50 else "unknown",
            task="t2i",
            implementation=self.detect_subvariant(sig),
            checkpoint_layout="single_model",
            evidence=tuple(evidence),
        )

    def build_workload_spec(
        self,
        sig: CheckpointSignature,
        *,
        width: int = 1024,
        height: int = 1024,
        num_frames: int = 1,
    ) -> ModelWorkloadSpec:
        size_gib = max(0.1, round(sig.total_bytes / (1024.0**3), 3))
        return ModelWorkloadSpec(
            family_id=self.family_id,
            variant=self.detect_subvariant(sig),
            arch_type="dense_dit",
            unet_size_gib=size_gib,
            num_blocks=sig.num_blocks or 57,
            text_encoder_size_gib=9.5,
            video_vae_size_gib=0.35,
            audio_vae_size_gib=0.0,
            width=int(width),
            height=int(height),
            num_frames=int(num_frames),
            supports_block_streaming=True,
            supports_sage_fp8=False,
            supports_step_cache=False,
            supports_stage_isolation=True,
        )


def _has_wan_vace_blocks(sig: CheckpointSignature) -> bool:
    return any(
        k.startswith(("vace_blocks.", "vace_patch_embedding."))
        or ".vace_blocks." in k
        or ".vace_patch_embedding." in k
        for k in sig.keys
    )


def _has_routed_moe_experts(keys: Any) -> bool:
    pat = re.compile(r"(?:^|\.)experts\.\d+\.")
    return any((".router" in k or ".moe.gate" in k or bool(pat.search(k))) for k in keys)


class Wan22FamilyPlugin(ModelFamilyPlugin):
    """Structural plugin for Wan2.1 / Wan2.2 dense, dual-expert, and VACE DiT checkpoints."""

    family_id = "wan22_dense"
    display_name = "Wan2.1 / Wan2.2 Dense & VACE DiT"
    arch_type = "dense_dit"
    priority = 75

    def match_signature(self, sig: CheckpointSignature) -> float:
        if _has_routed_moe_experts(sig.keys):
            return 0.0
        has_self = any(".self_attn." in k for k in sig.keys)
        has_cross = any(".cross_attn." in k for k in sig.keys)
        if has_self and has_cross and sig.num_blocks >= 24:
            return 0.92 if _has_wan_vace_blocks(sig) else 0.91
        return 0.0

    def detect_subvariant(self, sig: CheckpointSignature) -> str:
        prefix = "wan_vace_" if _has_wan_vace_blocks(sig) else "wan_"
        return f"{prefix}{sig.quant_formats[0]}" if sig.quant_formats else f"{prefix}dense_bf16"

    def detect_identity(self, sig: CheckpointSignature) -> ModelIdentity:
        has_vace = _has_wan_vace_blocks(sig)
        has_k_img = any(".cross_attn.k_img." in k or "img_emb." in k for k in sig.keys)
        patch_shp = next(
            (tuple(shp) for k, shp in sig.shapes.items() if k.endswith("patch_embedding.weight")),
            (),
        )
        hidden = int(patch_shp[0]) if len(patch_shp) >= 1 else 0
        in_ch = int(patch_shp[1]) if len(patch_shp) >= 2 else 0
        if hidden >= 5000:
            scale = "a14b"
        elif hidden >= 3000:
            scale = "5b"
        elif hidden >= 1400:
            scale = "1.3b"
        else:
            scale = "unknown"

        meta_low = json.dumps(sig.metadata or {}, sort_keys=True).lower()
        expert_role = "unknown"
        has_hi_ns = any(k.startswith(("high_noise_model.", "high.")) or ".high_noise." in k for k in sig.keys)
        has_lo_ns = any(k.startswith(("low_noise_model.", "low.")) or ".low_noise." in k for k in sig.keys)
        ckpt_layout = "dual_expert" if (has_hi_ns and has_lo_ns) else "single_expert"
        if "high_noise" in meta_low or str(sig.metadata.get("expert_role", "")).lower() == "high":
            expert_role = "high"
        elif "low_noise" in meta_low or str(sig.metadata.get("expert_role", "")).lower() == "low":
            expert_role = "low"

        evidence: list[str] = []
        if has_vace:
            task = "vace"
            impl = "fun_vace" if (scale == "a14b" or "fun" in meta_low) else "vace"
            evidence.append("vace_blocks")
        elif has_k_img or in_ch == 36:
            task = "i2v"
            impl = "standard"
            evidence.append("i2v_conditioning")
        elif patch_shp:
            task = "t2v"
            impl = "standard"
        else:
            task = "unknown"
            impl = "standard"
        if patch_shp:
            evidence.append(f"patch_embedding:{list(patch_shp)}")

        generation = "wan2.2" if scale in ("a14b", "5b") or impl == "fun_vace" else "wan2.1_or_2.2"
        return ModelIdentity(
            family_id=self.family_id,
            generation=generation,
            model_scale=scale,
            task=task,
            implementation=impl,
            expert_role=expert_role,
            checkpoint_layout=ckpt_layout,
            evidence=tuple(evidence),
        )

    def build_workload_spec(
        self,
        sig: CheckpointSignature,
        *,
        width: int = 1280,
        height: int = 720,
        num_frames: int = 81,
    ) -> ModelWorkloadSpec:
        has_vace = _has_wan_vace_blocks(sig)
        size_gib = max(0.1, round(sig.total_bytes / (1024.0**3), 3))
        return ModelWorkloadSpec(
            family_id=self.family_id,
            variant=self.detect_subvariant(sig),
            arch_type="dense_dit",
            unet_size_gib=size_gib,
            num_blocks=sig.num_blocks or (48 if has_vace else 40),
            text_encoder_size_gib=6.5,
            video_vae_size_gib=1.2,
            audio_vae_size_gib=0.0,
            width=int(width),
            height=int(height),
            num_frames=int(num_frames),
            supports_block_streaming=True,
            supports_sage_fp8=False,
            supports_step_cache=True,
            supports_stage_isolation=True,
        )


def _is_non_dit_asset(sig: CheckpointSignature) -> bool:
    if not sig.keys:
        return False
    is_llm = any("embed_tokens." in k or ".self_attn.q_proj." in k for k in sig.keys) and any(
        "model.layers." in k for k in sig.keys
    )
    is_vae = any(k.startswith(("encoder.down_blocks.", "decoder.up_blocks.", "quant_conv.")) for k in sig.keys)
    is_lora_only = all(
        (".lora_up." in k or ".lora_down." in k or k.endswith((".lora_A", ".lora_B", ".lora_A.weight", ".lora_B.weight", ".alpha")))
        for k in sig.keys
    )
    return is_llm or is_vae or is_lora_only


class GenericDiTFamilyPlugin(ModelFamilyPlugin):
    """Generic fallback plugin so third-party / fine-tuned DiTs work without hardcoded filenames or hashes."""

    family_id = "generic_dit"
    display_name = "Generic / Third-Party Video DiT"
    arch_type = "dense_dit"
    priority = 0

    def match_signature(self, sig: CheckpointSignature) -> float:
        if _is_non_dit_asset(sig):
            return 0.0
        if sig.num_blocks > 0:
            return 0.30
        if sig.keys:
            return 0.10
        return 0.01

    def detect_subvariant(self, sig: CheckpointSignature) -> str:
        if sig.quant_formats:
            return f"generic_{sig.quant_formats[0]}"
        return "generic_finetune"

    def build_workload_spec(
        self,
        sig: CheckpointSignature,
        *,
        width: int = 1024,
        height: int = 576,
        num_frames: int = 124,
    ) -> ModelWorkloadSpec:
        size_gib = max(0.1, round(sig.total_bytes / (1024.0**3), 3))
        return ModelWorkloadSpec(
            family_id=self.family_id,
            variant=self.detect_subvariant(sig),
            arch_type="dense_dit",
            unet_size_gib=size_gib,
            num_blocks=sig.num_blocks or 32,
            text_encoder_size_gib=6.0,
            video_vae_size_gib=1.4,
            audio_vae_size_gib=0.0,
            width=int(width),
            height=int(height),
            num_frames=int(num_frames),
            supports_block_streaming=False,
            supports_sage_fp8=False,
            supports_step_cache=False,
            supports_stage_isolation=True,
        )


_MODEL_FAMILIES: dict[str, ModelFamilyPlugin] = {}


def register_model_family(plugin: ModelFamilyPlugin) -> None:
    """Register or replace a ModelFamilyPlugin by family_id."""
    key = plugin.family_id.strip().lower()
    if not key:
        raise ValueError("ModelFamilyPlugin.family_id must be non-empty")
    _MODEL_FAMILIES[key] = plugin


def unregister_model_family(family_id: str) -> bool:
    """Unregister a ModelFamilyPlugin by family_id."""
    return _MODEL_FAMILIES.pop(family_id.strip().lower(), None) is not None


def list_model_families() -> list[str]:
    """List registered model family IDs sorted by descending priority."""
    from .discovery import ensure_plugins_discovered

    ensure_plugins_discovered()
    ordered = sorted(_MODEL_FAMILIES.values(), key=lambda p: (-int(p.priority), p.family_id))
    return [p.family_id for p in ordered]


def detect_model_family(sig: CheckpointSignature) -> tuple[ModelFamilyPlugin, float]:
    """Select the highest-scoring ModelFamilyPlugin from structural checkpoint metadata."""
    from .discovery import ensure_plugins_discovered

    ensure_plugins_discovered()
    ordered = sorted(_MODEL_FAMILIES.values(), key=lambda p: (-int(p.priority), p.family_id))
    best_plugin: ModelFamilyPlugin | None = None
    best_score = 0.0
    for plugin in ordered:
        score = float(plugin.match_signature(sig))
        if score > best_score:
            best_score = score
            best_plugin = plugin
    if best_plugin is None or best_score <= 0.0:
        fallback = GenericDiTFamilyPlugin()
        return fallback, max(0.0, float(fallback.match_signature(sig)))
    return best_plugin, best_score


def get_builtin_workload_spec(
    name: str,
    *,
    width: int | None = None,
    height: int | None = None,
    num_frames: int | None = None,
) -> ModelWorkloadSpec:
    """Return a calibrated reference ModelWorkloadSpec for standard workloads without requiring files on disk."""
    catalog: dict[str, ModelWorkloadSpec] = {
        "minimax_h3_svdq_576p": ModelWorkloadSpec(
            family_id="minimax_h3_dense",
            variant="pruned_svdquant",
            arch_type="dense_dit",
            unet_size_gib=8.75,
            num_blocks=50,
            text_encoder_size_gib=14.5,
            video_vae_size_gib=1.4,
            audio_vae_size_gib=0.5,
            width=1024,
            height=576,
            num_frames=124,
        ),
        "minimax_h3_svdq_1080p": ModelWorkloadSpec(
            family_id="minimax_h3_dense",
            variant="pruned_svdquant_2k",
            arch_type="dense_dit",
            unet_size_gib=8.75,
            num_blocks=50,
            text_encoder_size_gib=14.5,
            video_vae_size_gib=1.4,
            audio_vae_size_gib=0.5,
            width=1920,
            height=1088,
            num_frames=124,
        ),
        "minimax_h3_ref2va_w4a8": ModelWorkloadSpec(
            family_id="minimax_h3_dense",
            variant="nvfp4_w4a8_ctrl",
            arch_type="dense_dit",
            unet_size_gib=11.76,
            num_blocks=50,
            text_encoder_size_gib=14.5,
            video_vae_size_gib=1.4,
            audio_vae_size_gib=0.5,
            width=1024,
            height=576,
            num_frames=124,
        ),
        "minimax_h3_int8_pruned": ModelWorkloadSpec(
            family_id="minimax_h3_dense",
            variant="int8_pruned",
            arch_type="dense_dit",
            unet_size_gib=19.62,
            num_blocks=50,
            text_encoder_size_gib=14.5,
            video_vae_size_gib=1.4,
            audio_vae_size_gib=0.5,
            width=1024,
            height=576,
            num_frames=124,
        ),
        "lingbot_moe_30b": ModelWorkloadSpec(
            family_id="lingbot_moe",
            variant="moe_sdnq_uint4",
            arch_type="moe_dit",
            unet_size_gib=44.0,
            num_blocks=48,
            text_encoder_size_gib=6.0,
            video_vae_size_gib=1.2,
            audio_vae_size_gib=0.0,
            width=832,
            height=480,
            num_frames=25,
            moe_backbone_gib=8.5,
            moe_total_experts=6144,
            moe_expert_mb=5.8,
            supports_block_streaming=False,
        ),
        "magi2_moe_114b": ModelWorkloadSpec(
            family_id="magi2_moe",
            variant="moe_nvfp4",
            arch_type="moe_dit",
            unet_size_gib=68.0,
            num_blocks=40,
            text_encoder_size_gib=12.0,
            video_vae_size_gib=1.6,
            audio_vae_size_gib=0.0,
            width=960,
            height=540,
            num_frames=49,
            moe_backbone_gib=9.941,
            moe_total_experts=36 * 64,
            moe_expert_mb=24.0,
            supports_block_streaming=False,
        ),
        "wan22_a14b": ModelWorkloadSpec(
            family_id="wan22_dense",
            variant="wan_dense_bf16",
            arch_type="dense_dit",
            unet_size_gib=26.5,
            num_blocks=40,
            text_encoder_size_gib=6.5,
            video_vae_size_gib=1.2,
            audio_vae_size_gib=0.0,
            width=1280,
            height=720,
            num_frames=81,
            supports_block_streaming=True,
            supports_sage_fp8=False,
        ),
        "hunyuan_video_15_8b": ModelWorkloadSpec(
            family_id="hunyuan_video_dense",
            variant="hunyuan_15_8b_fp8",
            arch_type="dense_dit",
            unet_size_gib=7.76,
            num_blocks=54,
            text_encoder_size_gib=9.0,
            video_vae_size_gib=2.35,
            audio_vae_size_gib=0.0,
            width=1280,
            height=720,
            num_frames=81,
            supports_block_streaming=True,
            supports_sage_fp8=False,
            supports_step_cache=True,
        ),
        "hunyuan_video_15_1080p_sr": ModelWorkloadSpec(
            family_id="hunyuan_video_dense",
            variant="hunyuan_15_1080p_sr_fp8",
            arch_type="dense_dit",
            unet_size_gib=7.76,
            num_blocks=54,
            text_encoder_size_gib=9.0,
            video_vae_size_gib=2.35,
            audio_vae_size_gib=0.0,
            width=1920,
            height=1088,
            num_frames=81,
            supports_block_streaming=True,
            supports_sage_fp8=False,
            supports_step_cache=True,
        ),
        "ltx25_22b_int8": ModelWorkloadSpec(
            family_id="ltx2_av_dit",
            variant="ltx25_22b_int8_convrot",
            arch_type="dense_dit",
            unet_size_gib=20.03,
            num_blocks=48,
            text_encoder_size_gib=14.32,
            video_vae_size_gib=1.37,
            audio_vae_size_gib=0.34,
            width=1280,
            height=720,
            num_frames=97,
            supports_block_streaming=True,
            supports_sage_fp8=False,
            supports_step_cache=True,
        ),
    }
    key = name.strip().lower()
    if key not in catalog:
        raise KeyError(f"Unknown builtin workload {name!r}; available: {sorted(catalog)}")
    base = catalog[key]
    return ModelWorkloadSpec(
        **{
            **base.to_dict(),
            "width": int(width) if width is not None else base.width,
            "height": int(height) if height is not None else base.height,
            "num_frames": int(num_frames) if num_frames is not None else base.num_frames,
        }
    )


class LoRAMapperPlugin(ABC):
    """Plugin interface mapping third-party or framework-specific LoRA keys onto model linear modules."""

    name: str = ""
    priority: int = 50

    @abstractmethod
    def build_key_map(
        self,
        dm: torch.nn.Module,
        targets: dict[str, torch.nn.Module],
    ) -> dict[str, tuple[str, tuple[int, int] | None, bool]]:
        """Return `{lora_base_key: (module_path, out_slice, swap_halves)}` mappings."""


def _add_prefixed_aliases(
    key_map: dict[str, tuple[str, tuple[int, int] | None, bool]],
    base_name: str,
    spec: tuple[str, tuple[int, int] | None, bool],
) -> None:
    add_prefixed_aliases(key_map, base_name, spec)


class GenericNativeLoRAMapper(LoRAMapperPlugin):
    """Universal native / ComfyUI / PEFT / LyCORIS / SVDQuant-wrapped LoRA mapper matching any module tree."""

    name = "generic_native"
    priority = 100

    def build_key_map_with_conflicts(
        self,
        dm: torch.nn.Module,
        targets: dict[str, torch.nn.Module],
    ) -> tuple[dict[str, tuple[str, tuple[int, int] | None, bool]], dict[str, list[tuple[str, tuple[int, int] | None, bool]]]]:
        key_map: dict[str, tuple[str, tuple[int, int] | None, bool]] = {}
        collisions: dict[str, list[tuple[str, tuple[int, int] | None, bool]]] = {}
        for mod_path in targets:
            clean_path = mod_path[:-5] if mod_path.endswith(".base") else mod_path
            flat = clean_path.replace(".", "_")
            spec = (mod_path, None, False)
            add_prefixed_aliases(key_map, clean_path, spec, collisions=collisions)
            base_alias = f"lora_unet_{flat}_base"
            if base_alias in key_map and key_map[base_alias] != spec:
                bucket = collisions.setdefault(base_alias, [key_map[base_alias]])
                if spec not in bucket:
                    bucket.append(spec)
            else:
                key_map[base_alias] = spec
        return key_map, collisions

    def build_key_map(
        self,
        dm: torch.nn.Module,
        targets: dict[str, torch.nn.Module],
    ) -> dict[str, tuple[str, tuple[int, int] | None, bool]]:
        key_map, _ = self.build_key_map_with_conflicts(dm, targets)
        return key_map


class Wan22LoRAMapper(LoRAMapperPlugin):
    """Maps Diffusers/Musubi-Tuner/WanFun LoRA keys onto ComfyUI Wan2.1/Wan2.2 attention & FFN targets."""

    name = "wan22"
    priority = 85

    def build_key_map(
        self,
        dm: torch.nn.Module,
        targets: dict[str, torch.nn.Module],
    ) -> dict[str, tuple[str, tuple[int, int] | None, bool]]:
        return Wan22KeyRules().build_lora_aliases(dm, targets)


class HunyuanVideoLoRAMapper(LoRAMapperPlugin):
    """Maps diffusion-pipe/Musubi/Diffusers LoRA keys onto HunyuanVideo 13B / 1.5 & Flux double/single blocks."""

    name = "hunyuan_video"
    priority = 84

    def build_key_map(
        self,
        dm: torch.nn.Module,
        targets: dict[str, torch.nn.Module],
    ) -> dict[str, tuple[str, tuple[int, int] | None, bool]]:
        is_flux = any(k.startswith(("vector_in.", "guidance_in.", "single_transformer_blocks.")) for k in targets)
        rules = FluxKeyRules() if is_flux else HunyuanVideoKeyRules()
        return rules.build_lora_aliases(dm, targets)


class Ltx2LoRAMapper(LoRAMapperPlugin):
    """Maps Diffusers/ComfyUI/PEFT/LyCORIS LoRA keys onto LTX-2 / LTX-2.5 audio-video DiT blocks."""

    name = "ltx2"
    priority = 83

    def build_key_map(
        self,
        dm: torch.nn.Module,
        targets: dict[str, torch.nn.Module],
    ) -> dict[str, tuple[str, tuple[int, int] | None, bool]]:
        return Ltx2KeyRules().build_lora_aliases(dm, targets)


class MiniMaxH3DiffusersLoRAMapper(LoRAMapperPlugin):
    """Maps Diffusers-format LoRA keys onto MiniMax-H3 fused qkv_proj and SwiGLU mlp.fc1 targets."""

    name = "minimax_h3_diffusers"
    priority = 80

    def build_key_map(
        self,
        dm: torch.nn.Module,
        targets: dict[str, torch.nn.Module],
    ) -> dict[str, tuple[str, tuple[int, int] | None, bool]]:
        return MiniMaxH3KeyRules().build_lora_aliases(dm, targets)


class GenericFusedQKVLoRAMapper(LoRAMapperPlugin):
    """Maps generic split to_q/to_k/to_v or q_proj/k_proj/v_proj LoRA keys onto fused qkv targets."""

    name = "generic_fused_qkv"
    priority = 60

    def build_key_map(
        self,
        dm: torch.nn.Module,
        targets: dict[str, torch.nn.Module],
    ) -> dict[str, tuple[str, tuple[int, int] | None, bool]]:
        key_map: dict[str, tuple[str, tuple[int, int] | None, bool]] = {}
        pat = re.compile(r"^(.+\.(?:attn|self_attn))\.(qkv_proj|qkv)$")
        for mod_path, mod in targets.items():
            clean_path = mod_path[:-5] if mod_path.endswith(".base") else mod_path
            m = pat.fullmatch(clean_path)
            if not m:
                continue
            attn_prefix = m.group(1)
            out_f = int(getattr(mod, "out_features", 0))
            if out_f <= 0 or out_f % 3 != 0:
                continue
            third = out_f // 3
            for sl_idx, (to_name, proj_name) in enumerate(
                (("to_q", "q_proj"), ("to_k", "k_proj"), ("to_v", "v_proj"))
            ):
                spec = (mod_path, (sl_idx * third, third), False)
                for suffix in (to_name, proj_name):
                    base_k = f"{attn_prefix}.{suffix}"
                    _add_prefixed_aliases(key_map, base_k, spec)
        return key_map


_LORA_MAPPERS: dict[str, LoRAMapperPlugin] = {}


def register_lora_mapper(plugin: LoRAMapperPlugin) -> None:
    """Register or replace a LoRAMapperPlugin by name."""
    key = plugin.name.strip().lower()
    if not key:
        raise ValueError("LoRAMapperPlugin.name must be non-empty")
    _LORA_MAPPERS[key] = plugin


def unregister_lora_mapper(name: str) -> bool:
    """Unregister a LoRAMapperPlugin by name."""
    return _LORA_MAPPERS.pop(name.strip().lower(), None) is not None


def list_lora_mappers() -> list[str]:
    """List registered LoRA mapper plugin names ordered by descending priority."""
    from .discovery import ensure_plugins_discovered

    ensure_plugins_discovered()
    ordered = sorted(_LORA_MAPPERS.values(), key=lambda p: (-int(p.priority), p.name))
    return [p.name for p in ordered]


def build_lora_key_map_from_plugins(
    model_or_dm: Any,
) -> dict[str, tuple[str, tuple[int, int] | None, bool]]:
    """Aggregate LoRA key mappings across all registered LoRAMapperPlugin instances with ambiguity disambiguation."""
    from ..dense.loader import _iter_linear_targets
    from .discovery import ensure_plugins_discovered

    ensure_plugins_discovered()

    dm = getattr(getattr(model_or_dm, "model", model_or_dm), "diffusion_model", model_or_dm)
    if hasattr(dm, "diffusion_model"):
        dm = dm.diffusion_model

    targets = _iter_linear_targets(dm)
    candidates: dict[str, list[tuple[int, str, tuple[str, tuple[int, int] | None, bool]]]] = {}
    intra_collisions: dict[str, list[tuple[str, tuple[str, tuple[int, int] | None, bool]]]] = {}
    ordered = sorted(_LORA_MAPPERS.values(), key=lambda p: (-int(p.priority), p.name))
    for mapper in ordered:
        conflict_fn = getattr(mapper, "build_key_map_with_conflicts", None)
        if callable(conflict_fn):
            m_map, m_cols = conflict_fn(dm, targets)
            for alias, specs in m_cols.items():
                for sp in specs:
                    intra_collisions.setdefault(alias, []).append((mapper.name, sp))
        else:
            m_map = mapper.build_key_map(dm, targets)
        for alias, spec in m_map.items():
            candidates.setdefault(alias, []).append((int(mapper.priority), mapper.name, spec))

    # Disambiguate when multiple mappers propose distinct targets for an alias
    is_h3_dm = any(k.startswith("token_refiner.blocks.") for k in targets)
    is_hy_dm = any(k.startswith("double_blocks.") for k in targets)
    is_wan_dm = any(k.startswith("vace_blocks.") or ".self_attn." in k for k in targets)
    is_ltx_dm = any(k.startswith("transformer_blocks.") and "audio" in k for k in targets)

    merged: dict[str, tuple[str, tuple[int, int] | None, bool]] = {}
    ambiguities: dict[str, list[tuple[str, tuple[str, tuple[int, int] | None, bool]]]] = {}
    for alias, cands in candidates.items():
        if len(cands) == 1:
            merged[alias] = cands[0][2]
            continue
        uniq_specs = {c[2] for c in cands}
        if len(uniq_specs) == 1:
            merged[alias] = cands[0][2]
            continue

        # Score candidate mappers by family match + mapper priority + exact native preference
        def _score(cand: tuple[int, str, tuple[str, tuple[int, int] | None, bool]]) -> tuple[int, int, str]:
            prio, mname, spec = cand
            fam_boost = 0
            if is_h3_dm and mname == "minimax_h3_diffusers":
                fam_boost = 100
            elif is_hy_dm and mname == "hunyuan_video":
                fam_boost = 100
            elif is_wan_dm and mname == "wan22":
                fam_boost = 100
            elif is_ltx_dm and mname == "ltx2":
                fam_boost = 100
            elif mname == "generic_native":
                fam_boost = 110
            return (fam_boost, prio, spec[0])

        best = max(cands, key=_score)
        merged[alias] = best[2]
        ambiguities[alias] = [(mname, spec) for _, mname, spec in cands]

    for alias, cols in intra_collisions.items():
        bucket = ambiguities.setdefault(alias, [])
        for entry in cols:
            if entry not in bucket:
                bucket.append(entry)

    if dm is not None:
        try:
            dm._orbit_lora_alias_ambiguities = ambiguities
        except Exception:
            pass
    return merged


for _builtin_family in (
    MiniMaxH3ImageFamilyPlugin(),
    MiniMaxH3FamilyPlugin(),
    LingBotMoEFamilyPlugin(),
    Magi2MoEFamilyPlugin(),
    HunyuanVideoFamilyPlugin(),
    FluxFamilyPlugin(),
    Ltx2FamilyPlugin(),
    Wan22FamilyPlugin(),
    GenericDiTFamilyPlugin(),
):
    register_model_family(_builtin_family)

for _builtin_mapper in (
    GenericNativeLoRAMapper(),
    Wan22LoRAMapper(),
    HunyuanVideoLoRAMapper(),
    Ltx2LoRAMapper(),
    MiniMaxH3DiffusersLoRAMapper(),
    GenericFusedQKVLoRAMapper(),
):
    register_lora_mapper(_builtin_mapper)
