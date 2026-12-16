"""Two-stage strict checkpoint audit (HeaderAudit + LoadConsumptionAudit) across all DiT families."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import torch

from .canonical_keys import detect_outer_transformer_prefix, strip_checkpoint_prefix
from .checkpoint_inspection import BlockLayout, QuantizationSummary, extract_block_layout, extract_quantization_summary


class AuditStatus(str, Enum):
    """Lifecycle status of two-stage strict checkpoint audit."""

    HEADER_ONLY = "header_only"
    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    FAILED = "failed"


_HARMLESS_UNEXPECTED_SUFFIXES: tuple[str, ...] = (
    ".scaled_fp8",
    ".comfy_quant",
    ".weight_scale",
    ".input_scale",
    ".scale_weight",
    ".scale_input",
    ".weight_scale_2",
)
_HARMLESS_MISSING_SUFFIXES: tuple[str, ...] = (
    ".comfy_quant",
    ".weight_scale",
    ".input_scale",
)


def _is_allowlisted_unexpected_key(key: str, family_id: str) -> bool:
    del family_id
    ks = str(key)
    return ks == "scaled_fp8" or ks.endswith(_HARMLESS_UNEXPECTED_SUFFIXES)


def _is_allowlisted_missing_key(key: str, family_id: str) -> bool:
    del family_id
    return str(key).endswith(_HARMLESS_MISSING_SUFFIXES)


def _torch_dtype_to_token(dt: torch.dtype) -> str:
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


@dataclass(frozen=True)
class HeaderAudit:
    """Pre-payload structural, metadata, and bypass pair integrity audit."""

    family_id: str
    block_layout: BlockLayout
    quantization: QuantizationSummary
    header_ok: bool
    orphan_bypass_keys: tuple[str, ...] = ()
    metadata_errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class LoadConsumptionAudit:
    """Post-load key consumption, ComfyUI remap reconciliation, and bypass mount audit."""

    load_verified: bool
    missing_keys: tuple[str, ...] = ()
    unexpected_keys: tuple[str, ...] = ()
    unmapped_metadata: tuple[str, ...] = ()
    unresolved_bypasses: tuple[str, ...] = ()
    attached_bypasses: int = 0
    remapped_keys_count: int = 0


@dataclass(frozen=True)
class StrictLoadAudit:
    """Unified two-stage structural, quantization, and load consumption audit."""

    # Legacy fields kept for full backwards compatibility
    num_blocks: int
    block_indices: tuple[int, ...]
    uses_adaln_curves: bool
    adaln_curve_grid: int | None
    time_embed_dim: int | None
    has_s3_corrector: bool
    has_pdd_heads: bool
    has_vsa_gates: bool
    quant_formats: tuple[str, ...]
    unrecognized_quant_keys: tuple[str, ...]
    strict_ok: bool
    warnings: tuple[str, ...] = ()

    # v0.5.7 structured two-stage fields
    family_id: str = "unknown"
    block_layout: BlockLayout | None = None
    quantization: QuantizationSummary | None = None
    header_ok: bool = True
    load_verified: bool = False
    missing_keys: tuple[str, ...] = ()
    unexpected_keys: tuple[str, ...] = ()
    unmapped_metadata: tuple[str, ...] = ()
    unresolved_bypasses: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    family_features: dict[str, Any] = field(default_factory=dict)
    audit_status: str = AuditStatus.HEADER_ONLY.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_blocks": self.num_blocks,
            "block_indices": list(self.block_indices),
            "uses_adaln_curves": self.uses_adaln_curves,
            "adaln_curve_grid": self.adaln_curve_grid,
            "time_embed_dim": self.time_embed_dim,
            "has_s3_corrector": self.has_s3_corrector,
            "has_pdd_heads": self.has_pdd_heads,
            "has_vsa_gates": self.has_vsa_gates,
            "quant_formats": list(self.quant_formats),
            "unrecognized_quant_keys": list(self.unrecognized_quant_keys),
            "strict_ok": self.strict_ok,
            "audit_status": self.audit_status,
            "warnings": list(self.warnings),
            "family_id": self.family_id,
            "block_layout": self.block_layout.to_dict() if self.block_layout is not None else None,
            "quantization": self.quantization.to_dict() if self.quantization is not None else None,
            "header_ok": self.header_ok,
            "load_verified": self.load_verified,
            "missing_keys": list(self.missing_keys),
            "unexpected_keys": list(self.unexpected_keys),
            "unmapped_metadata": list(self.unmapped_metadata),
            "unresolved_bypasses": list(self.unresolved_bypasses),
            "errors": list(self.errors),
            "family_features": dict(self.family_features),
        }


def audit_checkpoint_header(
    header_or_keys: Mapping[str, Any] | None,
    metadata: Mapping[str, Any] | None,
    ckpt_path: str | Path = "",
    *,
    family_id: str | None = None,
) -> StrictLoadAudit:
    """Perform Stage-1 header/state-dict audit across all supported DiT architectures."""
    raw_map = dict(header_or_keys or {})
    meta_raw: dict[str, Any] = dict(metadata or {})
    meta_str = {str(k): (v if isinstance(v, str) else json.dumps(v)) for k, v in meta_raw.items()}

    raw_tensor_keys = [str(k) for k in raw_map if str(k) != "__metadata__"]
    allow_tr = detect_outer_transformer_prefix(raw_tensor_keys)
    norm_entries: dict[str, Any] = {}
    dtypes: dict[str, str] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    for ks in raw_tensor_keys:
        v = raw_map[ks]
        nk, _ = strip_checkpoint_prefix(ks, allow_transformer_prefix=allow_tr)
        norm_entries[nk] = v
        if torch.is_tensor(v):
            dtypes[nk] = _torch_dtype_to_token(v.dtype)
            shapes[nk] = tuple(int(x) for x in v.shape)
        elif isinstance(v, Mapping):
            if "dtype" in v:
                dtypes[nk] = str(v.get("dtype", ""))
            if "shape" in v:
                shapes[nk] = tuple(int(x) for x in v.get("shape", ()))

    norm_key_set = set(norm_entries.keys())
    block_layout = extract_block_layout(norm_key_set, normalized=True)
    quant_summary = extract_quantization_summary(norm_key_set, dtypes, meta_raw, shapes=shapes)

    warnings: list[str] = []
    errors: list[str] = []

    if family_id is None:
        try:
            from ..plugins.model_registry import CheckpointSignature, detect_model_family

            sig = CheckpointSignature(
                keys=frozenset(norm_key_set),
                shapes=shapes,
                dtypes=dtypes,
                metadata=meta_str,
                total_bytes=0,
                num_blocks=block_layout.total_expected_blocks,
                quant_formats=quant_summary.legacy_quant_formats,
                has_svdquant_bypass=any(k.endswith((".lora_A", ".lora_A.weight")) for k in norm_key_set),
                has_heterogeneous_blocks=False,
                block_layout=block_layout,
                quantization=quant_summary,
            )
            fam_plugin, _ = detect_model_family(sig)
            resolved_family = fam_plugin.family_id
        except Exception as exc:
            resolved_family = "unknown"
            logging.warning("Family detection failed during header audit: %s: %s", type(exc).__name__, exc)
            warnings.append(f"Family detection fallback during header audit ({type(exc).__name__}: {exc})")
    else:
        resolved_family = str(family_id)

    if block_layout.has_block_gap:
        gap_desc = [
            f"{g.name}(count={g.observed_count}, missing={list(g.missing_indices)[:5]})"
            for g in block_layout.groups
            if g.missing_indices
        ]
        msg = f"Non-contiguous transformer block indices detected: {', '.join(gap_desc)}"
        warnings.append(msg)
        errors.append(msg)

    # Check _quantization_metadata parseability
    qmeta_val = meta_raw.get("_quantization_metadata")
    if isinstance(qmeta_val, str) and qmeta_val.strip():
        try:
            json.loads(qmeta_val)
        except Exception as exc:
            msg = f"Malformed _quantization_metadata JSON: {exc}"
            warnings.append(msg)
            errors.append(msg)

    if quant_summary.unknown_layers:
        ckpt_label = Path(ckpt_path).name if ckpt_path else "checkpoint"
        msg = f"Unrecognized quantization format(s) in {ckpt_label}: {list(quant_summary.unknown_layers)[:5]}"
        warnings.append(msg)
        errors.append(msg)

    # Check SVDQuant pair completeness
    pair_flags: dict[str, set[str]] = {}
    for nk in norm_key_set:
        if nk.endswith(".lora_A.weight"):
            pair_flags.setdefault(nk[:-14], set()).add("A")
        elif nk.endswith(".lora_B.weight"):
            pair_flags.setdefault(nk[:-14], set()).add("B")
        elif nk.endswith(".lora_A"):
            pair_flags.setdefault(nk[:-7], set()).add("A")
        elif nk.endswith(".lora_B"):
            pair_flags.setdefault(nk[:-7], set()).add("B")
    orphan_bypasses = tuple(sorted(mod for mod, sides in pair_flags.items() if sides != {"A", "B"}))
    if orphan_bypasses:
        msg = f"Incomplete SVDQuant bypass pair(s): {list(orphan_bypasses)[:5]}"
        warnings.append(msg)
        errors.append(msg)

    # H3 / family features preserved cleanly
    adaln_entry = norm_entries.get("adaln_t_table")
    adaln_curve_grid: int | None = None
    time_embed_dim: int | None = None
    if adaln_entry is not None:
        shp: tuple[int, ...] = ()
        if torch.is_tensor(adaln_entry):
            shp = tuple(int(x) for x in adaln_entry.shape)
        elif isinstance(adaln_entry, Mapping) and "shape" in adaln_entry:
            shp = tuple(int(x) for x in adaln_entry["shape"])
        if len(shp) >= 2:
            adaln_curve_grid = int(shp[0])
            time_embed_dim = int(shp[1])
    if adaln_curve_grid is None and "h3_adaln_grid_size" in meta_str:
        try:
            adaln_curve_grid = int(meta_str["h3_adaln_grid_size"])
        except ValueError:
            pass

    cfg_raw = meta_str.get("config", "")
    uses_adaln_curves = bool(
        (adaln_entry is not None)
        or ("h3_adaln_grid_size" in meta_str)
        or ("adaln_curve_grid" in cfg_raw)
    )
    has_s3_corrector = any("corrector" in nk.lower() or "s3_corrector" in nk.lower() for nk in norm_key_set)
    has_pdd_heads = any("pdd" in nk.lower() for nk in norm_key_set) or ("pdd" in cfg_raw.lower())
    has_vsa_gates = any(
        t in nk.lower() for nk in norm_key_set for t in ("vsa_gate", "vsagate", ".vsa.", "to_gate_compress")
    )

    header_ok = (len(errors) == 0)
    family_features = {
        "uses_adaln_curves": uses_adaln_curves,
        "adaln_curve_grid": adaln_curve_grid,
        "time_embed_dim": time_embed_dim,
        "has_s3_corrector": has_s3_corrector,
        "has_pdd_heads": has_pdd_heads,
        "has_vsa_gates": has_vsa_gates,
        "auxiliary_groups": {g.name: g.observed_count for g in block_layout.auxiliary_groups},
    }

    header_status = AuditStatus.HEADER_ONLY.value if header_ok else AuditStatus.FAILED.value
    return StrictLoadAudit(
        num_blocks=block_layout.total_observed_blocks,
        block_indices=block_layout.flat_trunk_indices,
        uses_adaln_curves=uses_adaln_curves,
        adaln_curve_grid=adaln_curve_grid,
        time_embed_dim=time_embed_dim,
        has_s3_corrector=has_s3_corrector,
        has_pdd_heads=has_pdd_heads,
        has_vsa_gates=has_vsa_gates,
        quant_formats=quant_summary.formats,
        unrecognized_quant_keys=quant_summary.unknown_layers,
        strict_ok=header_ok,
        warnings=tuple(warnings),
        family_id=resolved_family,
        block_layout=block_layout,
        quantization=quant_summary,
        header_ok=header_ok,
        load_verified=False,
        unresolved_bypasses=orphan_bypasses,
        errors=tuple(errors),
        family_features=family_features,
        audit_status=header_status,
    )


def finalize_load_audit(
    header_audit: StrictLoadAudit,
    *,
    consumption: LoadConsumptionAudit,
) -> StrictLoadAudit:
    """Combine Stage-1 `header_audit` with Stage-2 actual `load_state_dict` consumption findings."""
    warnings = list(header_audit.warnings)
    errors = list(header_audit.errors)
    fam = header_audit.family_id

    fatal_missing = tuple(k for k in consumption.missing_keys if not _is_allowlisted_missing_key(k, fam))
    harmless_missing = tuple(k for k in consumption.missing_keys if _is_allowlisted_missing_key(k, fam))
    fatal_unexpected = tuple(k for k in consumption.unexpected_keys if not _is_allowlisted_unexpected_key(k, fam))
    harmless_unexpected = tuple(k for k in consumption.unexpected_keys if _is_allowlisted_unexpected_key(k, fam))

    if fatal_missing:
        msg = f"Model state_dict missing {len(fatal_missing)} required key(s): {list(fatal_missing)[:5]}"
        warnings.append(msg)
        errors.append(msg)
    elif harmless_missing:
        warnings.append(f"Model state_dict missing {len(harmless_missing)} optional sidecar key(s): {list(harmless_missing)[:5]}")

    if fatal_unexpected:
        msg = f"Model state_dict received {len(fatal_unexpected)} fatal unexpected key(s): {list(fatal_unexpected)[:5]}"
        warnings.append(msg)
        errors.append(msg)
    elif harmless_unexpected:
        warnings.append(
            f"Model state_dict left {len(harmless_unexpected)} allowlisted sidecar key(s) unconsumed: {list(harmless_unexpected)[:5]}"
        )

    if consumption.unmapped_metadata:
        msg = f"Quantization metadata layer(s) could not be reconciled onto loaded model: {list(consumption.unmapped_metadata)[:5]}"
        warnings.append(msg)
        errors.append(msg)

    if consumption.unresolved_bypasses:
        msg = f"Unresolved SVDQuant bypass target(s): {list(consumption.unresolved_bypasses)[:5]}"
        warnings.append(msg)
        errors.append(msg)

    if not consumption.load_verified:
        warnings.append("Model weight consumption could not be verified (`load_verified=False`).")

    has_hard_errors = (not header_audit.header_ok) or bool(errors)
    strict_ok = bool((not has_hard_errors) and consumption.load_verified)
    if has_hard_errors:
        audit_status = AuditStatus.FAILED.value
    elif not consumption.load_verified:
        audit_status = AuditStatus.UNVERIFIED.value
    else:
        audit_status = AuditStatus.VERIFIED.value

    return StrictLoadAudit(
        num_blocks=header_audit.num_blocks,
        block_indices=header_audit.block_indices,
        uses_adaln_curves=header_audit.uses_adaln_curves,
        adaln_curve_grid=header_audit.adaln_curve_grid,
        time_embed_dim=header_audit.time_embed_dim,
        has_s3_corrector=header_audit.has_s3_corrector,
        has_pdd_heads=header_audit.has_pdd_heads,
        has_vsa_gates=header_audit.has_vsa_gates,
        quant_formats=header_audit.quant_formats,
        unrecognized_quant_keys=header_audit.unrecognized_quant_keys,
        strict_ok=strict_ok,
        warnings=tuple(warnings),
        family_id=header_audit.family_id,
        block_layout=header_audit.block_layout,
        quantization=header_audit.quantization,
        header_ok=header_audit.header_ok,
        load_verified=consumption.load_verified,
        missing_keys=consumption.missing_keys,
        unexpected_keys=consumption.unexpected_keys,
        unmapped_metadata=consumption.unmapped_metadata,
        unresolved_bypasses=consumption.unresolved_bypasses,
        errors=tuple(errors),
        family_features={
            **header_audit.family_features,
            "attached_bypasses": consumption.attached_bypasses,
            "remapped_keys_count": consumption.remapped_keys_count,
        },
        audit_status=audit_status,
    )
