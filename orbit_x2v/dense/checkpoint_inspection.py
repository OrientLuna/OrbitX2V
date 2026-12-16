"""Unified structural checkpoint inspection: block topology, quantization formats, and feature extraction."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .canonical_keys import detect_outer_transformer_prefix, strip_checkpoint_prefix

_TRUNK_BLOCK_RE = re.compile(
    r"^(blocks|transformer_blocks|single_transformer_blocks|layers|double_blocks|single_blocks)\.(\d+)\."
)
_AUX_GROUP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("token_refiner.blocks", re.compile(r"(?:^|\.)token_refiner\.(?:refiner_)?blocks\.(\d+)\.")),
    ("vace_blocks", re.compile(r"^(?:.+\.)?(vace_blocks)\.(\d+)\.")),
    ("control_blocks", re.compile(r"^(?:.+\.)?(control_blocks)\.(\d+)\.")),
    ("audio_blocks", re.compile(r"^(audio_blocks)\.(\d+)\.")),
)
MAX_GAP_SPAN = 4096


@dataclass(frozen=True)
class BlockGroup:
    """Block index inventory and gap check for one transformer block container."""

    name: str
    indices: tuple[int, ...]
    missing_indices: tuple[int, ...]
    observed_count: int
    expected_count: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "indices": list(self.indices),
            "missing_indices": list(self.missing_indices),
            "count": self.observed_count,
            "expected_count": self.expected_count,
        }


@dataclass(frozen=True)
class BlockLayout:
    """Unified trunk + auxiliary block structure extracted from checkpoint keys."""

    groups: tuple[BlockGroup, ...]
    auxiliary_groups: tuple[BlockGroup, ...]
    total_observed_blocks: int
    has_block_gap: bool

    @property
    def total_expected_blocks(self) -> int:
        return sum(int(g.expected_count or 0) for g in self.groups)

    @property
    def flat_trunk_indices(self) -> tuple[int, ...]:
        if len(self.groups) == 1:
            return self.groups[0].indices
        out: list[int] = []
        offset = 0
        for g in self.groups:
            for idx in g.indices:
                out.append(offset + idx)
            offset += (g.indices[-1] + 1) if g.indices else 0
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_observed_blocks": self.total_observed_blocks,
            "has_block_gap": self.has_block_gap,
            "groups": {g.name: g.to_dict() for g in self.groups},
            "auxiliary_groups": {g.name: g.to_dict() for g in self.auxiliary_groups},
        }


@dataclass(frozen=True)
class QuantFormatSpec:
    """Canonical quantization format specification."""

    canonical_name: str
    aliases: tuple[str, ...]
    required_sidecars: tuple[str, ...] = ()


QUANT_FORMAT_REGISTRY: tuple[QuantFormatSpec, ...] = (
    QuantFormatSpec("w3a8_int8", ("w3a8_int8", "w3a8"), (".weight_codebook", ".weight_s_rel")),
    QuantFormatSpec("asym_w4a8_int8", ("asym_w4a8_int8", "w4a8_int8"), (".weight_codebook", ".weight_s_rel")),
    QuantFormatSpec("w4a8", ("w4a8",), (".weight_codebook", ".weight_s_rel")),
    QuantFormatSpec("w6a8_int8", ("w6a8_int8", "w6a8"), (".weight_s_rel",)),
    QuantFormatSpec("fp8_e4m3fn", ("fp8_e4m3fn", "float8_e4m3fn", "fp8", "fp8_scaled"), (".weight_scale",)),
    QuantFormatSpec("fp8_e5m2", ("fp8_e5m2", "float8_e5m2"), (".weight_scale",)),
    QuantFormatSpec("int8_tensorwise", ("int8_tensorwise", "int8_convrot", "convrot-int8", "int8"), (".weight_scale",)),
    QuantFormatSpec("nvfp4", ("nvfp4",), (".weight_scale_2",)),
    QuantFormatSpec("mxfp4", ("mxfp4",), ()),
    QuantFormatSpec("bf16", ("bf16", "bfloat16"), ()),
    QuantFormatSpec("fp16", ("fp16", "float16"), ()),
)

_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _spec in QUANT_FORMAT_REGISTRY:
    for _al in _spec.aliases:
        _ALIAS_TO_CANONICAL[_al.lower()] = _spec.canonical_name


def canonicalize_quant_format_name(raw_fmt: str) -> str | None:
    """Normalize a quantization format token into a canonical registry name, or return None if unknown."""
    tok = str(raw_fmt or "").strip().lower()
    if not tok:
        return None
    if tok in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[tok]
    if "int8_tensorwise" in tok or "int8_convrot" in tok or "convrot-int8" in tok:
        return "int8_tensorwise"
    if "float8_e4m3fn" in tok or "fp8_e4m3fn" in tok:
        return "fp8_e4m3fn"
    if "float8_e5m2" in tok or "fp8_e5m2" in tok:
        return "fp8_e5m2"
    if "w3a8" in tok:
        return "w3a8_int8"
    if "asym_w4a8" in tok:
        return "asym_w4a8_int8"
    if "w6a8" in tok:
        return "w6a8_int8"
    if "nvfp4" in tok:
        return "nvfp4"
    if "mxfp4" in tok:
        return "mxfp4"
    return None


@dataclass(frozen=True)
class QuantizationSummary:
    """Clean structured quantization summary separate from model architecture features."""

    formats: tuple[str, ...]
    mixed: bool
    layer_counts: dict[str, int]
    unknown_layers: tuple[str, ...]
    layout_features: tuple[str, ...]
    legacy_quant_formats: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "formats": list(self.formats),
            "mixed": self.mixed,
            "layer_counts": dict(self.layer_counts),
            "unknown_layers": list(self.unknown_layers),
            "layout_features": list(self.layout_features),
        }


def _make_block_group(name: str, idx_set: set[int]) -> BlockGroup:
    indices = tuple(sorted(idx_set))
    if not indices:
        return BlockGroup(name=name, indices=(), missing_indices=(), observed_count=0, expected_count=0)
    expected_n = indices[-1] + 1
    missing_list: list[int] = []
    if len(indices) < expected_n:
        scan_limit = min(expected_n, MAX_GAP_SPAN * 4)
        for i in range(scan_limit):
            if i not in idx_set:
                missing_list.append(i)
                if len(missing_list) >= MAX_GAP_SPAN:
                    break
        if not missing_list:
            for pos, idx_val in enumerate(indices):
                if idx_val != pos:
                    missing_list.append(pos)
                    break
    return BlockGroup(
        name=name,
        indices=indices,
        missing_indices=tuple(missing_list),
        observed_count=len(indices),
        expected_count=expected_n,
    )


def extract_block_layout(keys: Iterable[str], *, normalized: bool = False) -> BlockLayout:
    """Extract trunk and auxiliary block topology using strict prefix & top-level boundaries."""
    raw_list = [str(k) for k in keys if str(k) != "__metadata__"]
    allow_tr = False if normalized else detect_outer_transformer_prefix(raw_list)
    trunk_sets: dict[str, set[int]] = {}
    aux_sets: dict[str, set[int]] = {}

    for raw_k in raw_list:
        nk = raw_k if normalized else strip_checkpoint_prefix(raw_k, allow_transformer_prefix=allow_tr)[0]
        matched_aux = False
        for aux_name, aux_pat in _AUX_GROUP_PATTERNS:
            ma = aux_pat.search(nk)
            if ma:
                # group 1 is index for token_refiner/audio_blocks, group 2 for named pairs
                idx_str = ma.group(2) if aux_pat.groups >= 2 else ma.group(1)
                aux_sets.setdefault(aux_name, set()).add(int(idx_str))
                matched_aux = True
                break
        if matched_aux:
            continue
        mt = _TRUNK_BLOCK_RE.match(nk)
        if mt:
            grp_name, idx_str = mt.group(1), mt.group(2)
            trunk_sets.setdefault(grp_name, set()).add(int(idx_str))

    groups = tuple(_make_block_group(name, idxs) for name, idxs in sorted(trunk_sets.items()))
    aux_groups = tuple(_make_block_group(name, idxs) for name, idxs in sorted(aux_sets.items()))
    total_blocks = sum(g.observed_count for g in groups)
    has_gap = any(bool(g.missing_indices) for g in groups)
    return BlockLayout(
        groups=groups,
        auxiliary_groups=aux_groups,
        total_observed_blocks=total_blocks,
        has_block_gap=has_gap,
    )


def has_mixed_bf16_int8_blocks(norm_keys: set[str], dtypes: Mapping[str, str]) -> bool:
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


def has_adaln_curve_grid(norm_keys: set[str], metadata: Mapping[str, Any]) -> bool:
    if any(k == "adaln_t_table" or k.endswith(".adaln_t_table") for k in norm_keys):
        return True
    if "h3_adaln_grid_size" in metadata:
        return True
    cfg_raw = metadata.get("config")
    if isinstance(cfg_raw, str) and "adaln_curve_grid" in cfg_raw:
        return True
    return False


def extract_quantization_summary(
    norm_keys: set[str],
    dtypes: Mapping[str, str],
    metadata: Mapping[str, Any],
    shapes: Mapping[str, tuple[int, ...]] | None = None,
) -> QuantizationSummary:
    """Extract canonical QuantizationSummary plus backwards-compatible legacy format tokens."""
    meta = {str(k): v for k, v in (metadata or {}).items()}
    shapes = shapes or {}

    canon_formats: list[str] = []
    seen_canon: set[str] = set()
    legacy_formats: list[str] = []
    seen_legacy: set[str] = set()
    layout_features: list[str] = []
    seen_feat: set[str] = set()
    layer_counts: Counter[str] = Counter()
    unknown_layers: list[str] = []

    def _add_canon(fmt: str) -> None:
        if fmt and fmt not in seen_canon:
            seen_canon.add(fmt)
            canon_formats.append(fmt)

    def _add_legacy(fmt: str) -> None:
        tok = fmt.strip().lower()
        if tok and tok not in seen_legacy:
            seen_legacy.add(tok)
            legacy_formats.append(tok)

    def _add_feat(feat: str) -> None:
        if feat and feat not in seen_feat:
            seen_feat.add(feat)
            layout_features.append(feat)

    def _record_raw_format(raw_fmt: str, layer_name: str | None = None) -> None:
        tok = raw_fmt.strip().lower()
        if not tok:
            return
        canon = canonicalize_quant_format_name(tok)
        if canon is None:
            if layer_name is not None:
                unknown_layers.append(f"{layer_name}:{tok}")
            return
        _add_canon(canon)
        if layer_name is not None:
            layer_counts[canon] += 1
        # Legacy compatibility mappings
        _add_legacy(tok)
        if "int8_tensorwise" in tok or "int8_convrot" in tok or "convrot-int8" in tok or "convrot" in tok:
            _add_feat("int8_convrot")
            _add_legacy("int8_convrot")
            _add_legacy("int8")
        if "asym_w4a8" in tok:
            _add_legacy("w4a8")
        if "float8" in tok or "fp8" in tok:
            _add_legacy("fp8")

    # 1. Inspect _quantization_metadata
    qmeta_raw = meta.get("_quantization_metadata")
    qmeta_obj: Mapping[str, Any] | None = None
    if isinstance(qmeta_raw, str) and qmeta_raw.strip():
        try:
            parsed = json.loads(qmeta_raw)
            if isinstance(parsed, Mapping):
                qmeta_obj = parsed
        except Exception:
            qmeta_obj = None
    elif isinstance(qmeta_raw, Mapping):
        qmeta_obj = qmeta_raw

    if qmeta_obj is not None:
        layers = qmeta_obj.get("layers", {})
        if isinstance(layers, Mapping):
            for lname, spec in layers.items():
                if isinstance(spec, Mapping) and spec.get("format"):
                    _record_raw_format(str(spec["format"]), layer_name=str(lname))

    # 2. Inspect top-level quantization & h3_quantization strings using non-overlapping longest tokens
    quant_raw = meta.get("quantization")
    if isinstance(quant_raw, str) and quant_raw.strip():
        rem_q = quant_raw.lower()
        known_tokens = sorted(
            (
                "asym_w4a8_int8",
                "int8_tensorwise",
                "convrot-int8",
                "int8_convrot",
                "fp8_e4m3fn",
                "fp8_e5m2",
                "w3a8_int8",
                "w6a8_int8",
                "nvfp4",
                "mxfp4",
                "w4a8",
                "int8",
            ),
            key=len,
            reverse=True,
        )
        for known in known_tokens:
            tok_pat = re.compile(rf"(?<![a-z0-9]){re.escape(known)}(?![a-z0-9])")
            if tok_pat.search(rem_q):
                _record_raw_format(known)
                rem_q = tok_pat.sub(" ", rem_q)

    h3_q = str(meta.get("h3_quantization", "")).lower()
    if "convrot-int8" in h3_q or "int8_convrot" in h3_q or "convrot" in h3_q:
        _add_feat("int8_convrot")
        _add_canon("int8_tensorwise")
        _add_legacy("int8_convrot")

    # 3. Structural tensor dtype / sidecar inference
    dtype_vals = set(dtypes.values())
    has_scaled_fp8 = any(k == "scaled_fp8" or k.endswith(".scaled_fp8") for k in norm_keys)
    if "F8_E4M3" in dtype_vals or has_scaled_fp8:
        _add_canon("fp8_e4m3fn")
        _add_legacy("fp8")
    if "F8_E5M2" in dtype_vals:
        _add_canon("fp8_e5m2")
        _add_legacy("fp8")

    # Codebook / s_rel inference: handle pure W3 ({8}), pure W4 ({16}), and mixed {8, 16} codebooks cleanly,
    # and never fabricate w4a8 solely from `.weight_s_rel` when no codebook is present.
    codebook_keys = [k for k in norm_keys if k.endswith(".weight_codebook")]
    has_s_rel = any(k.endswith(".weight_s_rel") for k in norm_keys)
    cb_dims = {int(shapes[k][-1]) for k in codebook_keys if k in shapes and len(shapes[k]) >= 1}
    if 8 in cb_dims:
        _add_canon("w3a8_int8")
        _add_legacy("w3a8_int8")
    if 16 in cb_dims and "asym_w4a8_int8" not in seen_canon:
        _add_canon("w4a8")
        _add_legacy("w4a8")
    if codebook_keys and not cb_dims:
        explicit_bit_known = any(f in seen_canon for f in ("w3a8_int8", "asym_w4a8_int8", "w6a8_int8", "w4a8"))
        if not explicit_bit_known:
            _add_canon("w4a8")
            _add_legacy("w4a8")
    elif has_s_rel and not codebook_keys:
        _add_feat("s_rel_quant")

    has_comfy_quant = any(k.endswith(".comfy_quant") for k in norm_keys)
    has_i8_scaled = "I8" in dtype_vals and any(k.endswith((".scale_weight", ".weight_scale")) for k in norm_keys)
    if has_i8_scaled:
        has_other_quant = any(
            k in seen_canon for k in ("w4a8", "w3a8_int8", "asym_w4a8_int8", "w6a8_int8", "nvfp4", "fp8_e4m3fn", "fp8_e5m2")
        ) or any(k.endswith((".weight_codebook", ".weight_s_rel", ".weight_scale_2")) for k in norm_keys)
        if not has_other_quant and (
            has_comfy_quant
            or ("U8" in dtype_vals and any(k.startswith("blocks.") and dtypes.get(k) == "U8" for k in norm_keys))
        ):
            _add_feat("int8_convrot")
            _add_canon("int8_tensorwise")
            _add_legacy("int8_convrot")
        elif not has_other_quant:
            _add_canon("int8_tensorwise")
        _add_legacy("int8")

    try:
        bf16_cnt = int(meta.get("h3_bf16_linear_count", 0))
        i8_cnt = int(meta.get("h3_int8_linear_count", 0))
    except (TypeError, ValueError):
        bf16_cnt, i8_cnt = 0, 0
    if (bf16_cnt > 0 and i8_cnt > 0) or has_mixed_bf16_int8_blocks(norm_keys, dtypes):
        _add_legacy("bf16_int8_convrot")
        _add_feat("int8_convrot")

    if "U8" in dtype_vals and any("nvfp4" in k or k.endswith(".weight_scale_2") for k in norm_keys):
        _add_canon("nvfp4")
        _add_legacy("nvfp4")

    if has_adaln_curve_grid(norm_keys, meta):
        _add_feat("adaln_curve_grid")
        _add_legacy("adaln_curve_grid")

    if not canon_formats:
        if "BF16" in dtype_vals:
            _add_canon("bf16")
            _add_legacy("bf16")
        elif "F16" in dtype_vals:
            _add_canon("fp16")
            _add_legacy("fp16")

    # Collapse redundant generic "w4a8" if "asym_w4a8_int8" is already in canonical formats
    if "asym_w4a8_int8" in seen_canon and "w4a8" in seen_canon:
        canon_formats = [f for f in canon_formats if f != "w4a8"]

    # Determine true mixed quantization across quant formats
    quant_only = [f for f in canon_formats if f not in ("bf16", "fp16")]
    mixed = len(quant_only) > 1 or (
        ("bf16_int8_convrot" in seen_legacy) and len(quant_only) >= 1
    )

    return QuantizationSummary(
        formats=tuple(canon_formats),
        mixed=mixed,
        layer_counts=dict(layer_counts),
        unknown_layers=tuple(unknown_layers),
        layout_features=tuple(layout_features),
        legacy_quant_formats=tuple(legacy_formats),
    )
