"""Canonical key-name standardization and unified remapping across checkpoints, metadata, and LoRA adapters."""

from __future__ import annotations

import math
import re
from abc import ABC
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

CHECKPOINT_PREFIXES: tuple[str, ...] = (
    "model.diffusion_model.",
    "diffusion_model.",
    "model.model.",
    "transformer.",
)

ADAPTER_PREFIXES: tuple[str, ...] = (
    "unet.base_model.model.",
    "base_model.model.",
    "lora_unet__",
    "lora_unet_",
    "lora_transformer_",
    "lycoris_",
)

_OUTER_TRANSFORMER_NEXT = (
    "blocks.",
    "transformer_blocks.",
    "single_transformer_blocks.",
    "double_blocks.",
    "single_blocks.",
    "layers.",
    "token_refiner.",
    "patch_embedding.",
    "vace_blocks.",
    "vace_patch_embedding.",
    "img_in.",
    "txt_in.",
    "time_in.",
    "vector_in.",
    "guidance_in.",
    "final_layer.",
    "audio_patchify_proj.",
)


class KeyConflictError(RuntimeError):
    """Raised when two distinct source keys collide onto the same canonical target."""


@dataclass(frozen=True)
class CanonicalTarget:
    """Target module path and optional tensor transform semantics on a DiffusionModel tree."""

    module_path: str
    parameter: str | None = None
    out_slice: tuple[int, int] | None = None
    swap_halves: bool = False
    transform: str = "identity"


@dataclass(frozen=True)
class KeyMapping:
    """Single source-to-canonical key lineage record."""

    source_key: str
    source_namespace: str
    role: str
    targets: tuple[CanonicalTarget, ...]
    rule_id: str


def _looks_like_outer_transformer_prefix(keys: Iterable[str]) -> bool:
    for k in keys:
        if k.startswith("transformer."):
            rest = k[len("transformer.") :]
            if rest.startswith(_OUTER_TRANSFORMER_NEXT):
                return True
    return False


def detect_outer_transformer_prefix(keys: Iterable[str]) -> bool:
    """Return True if keys use an outer Diffusers ``transformer.`` wrapper prefix."""
    return _looks_like_outer_transformer_prefix(keys)


def register_mapping(
    mapping: dict[str, Any],
    key: str,
    value: Any,
    *,
    source: str = "",
    allow_identical: bool = True,
) -> None:
    """Register ``key -> value`` and raise `KeyConflictError` if an incompatible target exists."""
    if key in mapping:
        if allow_identical and mapping[key] == value:
            return
        ctx = f" in {source}" if source else ""
        raise KeyConflictError(f"Mapping conflict{ctx}: {key!r} -> {mapping[key]!r} vs {value!r}")
    mapping[key] = value


def strip_checkpoint_prefix(
    key: str,
    *,
    allow_transformer_prefix: bool | None = None,
    all_keys: Iterable[str] | None = None,
) -> tuple[str, str]:
    """Strip at most one known outer checkpoint prefix on a strict boundary."""
    ks = str(key)
    for prefix in CHECKPOINT_PREFIXES:
        if not ks.startswith(prefix):
            continue
        if prefix == "transformer.":
            if allow_transformer_prefix is False:
                continue
            if allow_transformer_prefix is None:
                if all_keys is not None:
                    if not _looks_like_outer_transformer_prefix(all_keys):
                        continue
                else:
                    rest = ks[len(prefix) :]
                    if not rest.startswith(_OUTER_TRANSFORMER_NEXT):
                        continue
        return ks[len(prefix) :], prefix
    return ks, ""


def strip_known_prefixes(key: str, *, include_adapter_prefixes: bool = False) -> tuple[str, str]:
    """Strip one known checkpoint (and optionally adapter) prefix cleanly without looping."""
    stripped, rem = strip_checkpoint_prefix(key)
    if rem:
        return stripped, rem
    if include_adapter_prefixes:
        ks = str(key)
        for prefix in ADAPTER_PREFIXES:
            if ks.startswith(prefix):
                return ks[len(prefix) :], prefix
    return str(key), ""


def canonical_alias_variants(base_name: str) -> tuple[str, ...]:
    """Return standard Diffusers/ComfyUI/PEFT/LyCORIS/OneTrainer prefix aliases for a canonical key."""
    flat = base_name.replace(".", "_")
    return (
        base_name,
        f"diffusion_model.{base_name}",
        f"model.diffusion_model.{base_name}",
        f"transformer.{base_name}",
        f"base_model.model.{base_name}",
        f"unet.base_model.model.{base_name}",
        f"model.{base_name}",
        f"lora_unet_{flat}",
        f"lora_unet__{flat}",
        f"lycoris_{flat}",
        f"lora_transformer_{flat}",
    )


def add_prefixed_aliases(
    key_map: dict[str, tuple[str, tuple[int, int] | None, bool]],
    base_name: str,
    spec: tuple[str, tuple[int, int] | None, bool],
    *,
    collisions: dict[str, list[tuple[str, tuple[int, int] | None, bool]]] | None = None,
) -> None:
    """Register standard prefix aliases into a LoRA key map, optionally recording distinct collisions."""
    for alias in canonical_alias_variants(base_name):
        if alias in key_map:
            prev = key_map[alias]
            if collisions is not None and prev != spec:
                bucket = collisions.setdefault(alias, [prev])
                if spec not in bucket:
                    bucket.append(spec)
            continue
        key_map[alias] = spec


def resolve_module_path(dm: torch.nn.Module, mod_path: str) -> torch.nn.Module:
    """Resolve a dotted module path (including numeric ModuleList indices) on ``dm``."""
    cur: Any = dm
    for part in str(mod_path).split("."):
        if part.isdigit():
            cur = cur[int(part)]
        else:
            cur = getattr(cur, part)
    if not isinstance(cur, torch.nn.Module):
        raise AttributeError(f"Resolved object for {mod_path!r} is not a Module: {type(cur).__name__}")
    return cur


class FamilyKeyRules(ABC):
    """Shared per-family canonicalization and LoRA alias rules."""

    family_id: str = ""

    def canonicalize_module(self, mod_name: str) -> str:
        return str(mod_name)

    def canonicalize_tensor_key(self, key: str) -> str:
        ks = str(key)
        if "." not in ks:
            return self.canonicalize_module(ks)
        parent, suffix = ks.rsplit(".", 1)
        if suffix in ("weight", "bias", "weight_scale", "input_scale", "scale_weight", "scale_input", "comfy_quant"):
            return f"{self.canonicalize_module(parent)}.{suffix}"
        return self.canonicalize_module(ks)

    def build_lora_aliases(
        self,
        dm: torch.nn.Module,
        targets: Mapping[str, torch.nn.Module],
    ) -> dict[str, tuple[str, tuple[int, int] | None, bool]]:
        return {}


class _DualSingleStreamKeyRules(FamilyKeyRules):
    """Shared canonical module rules for dual/single-block DiTs (HunyuanVideo & Flux)."""

    # Ordered (pattern, replacement) tuples with strict dot/string boundaries (ComfyUI supported_models.py:1053-1061)
    _CANON_SEGMENT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"(?:(?<=^)|(?<=\.))txt_in\.t_embedder\.mlp\.0(?=\.|$)"), "txt_in.t_embedder.in_layer"),
        (re.compile(r"(?:(?<=^)|(?<=\.))txt_in\.t_embedder\.mlp\.2(?=\.|$)"), "txt_in.t_embedder.out_layer"),
        (re.compile(r"(?:(?<=^)|(?<=\.))txt_in\.c_embedder\.linear_1(?=\.|$)"), "txt_in.c_embedder.in_layer"),
        (re.compile(r"(?:(?<=^)|(?<=\.))txt_in\.c_embedder\.linear_2(?=\.|$)"), "txt_in.c_embedder.out_layer"),
        (re.compile(r"(?:(?<=^)|(?<=\.))(img|txt)_mod\.linear(?=\.|$)"), r"\1_mod.lin"),
        (re.compile(r"(?:(?<=^)|(?<=\.))(img|txt)_attn_qkv(?=\.|$)"), r"\1_attn.qkv"),
        (re.compile(r"(?:(?<=^)|(?<=\.))(img|txt)_attn_proj(?=\.|$)"), r"\1_attn.proj"),
        (re.compile(r"(?:(?<=^)|(?<=\.))((?:img_|txt_)?)mlp\.fc1(?=\.|$)"), r"\1mlp.0"),
        (re.compile(r"(?:(?<=^)|(?<=\.))((?:img_|txt_)?)mlp\.fc2(?=\.|$)"), r"\1mlp.2"),
        (re.compile(r"(?:(?<=^)|(?<=\.))modulation\.linear(?=\.|$)"), "modulation.lin"),
        (re.compile(r"(?:(?<=^)|(?<=\.))([a-z0-9_]+_in)\.mlp\.0(?=\.|$)"), r"\1.in_layer"),
        (re.compile(r"(?:(?<=^)|(?<=\.))([a-z0-9_]+_in)\.mlp\.2(?=\.|$)"), r"\1.out_layer"),
    )

    _UPSTREAM_SEGMENT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"(?:(?<=^)|(?<=\.))(img|txt)_mod\.lin(?=\.|$)"), r"\1_mod.linear"),
        (re.compile(r"(?:(?<=^)|(?<=\.))(img|txt)_attn\.qkv(?=\.|$)"), r"\1_attn_qkv"),
        (re.compile(r"(?:(?<=^)|(?<=\.))(img|txt)_attn\.proj(?=\.|$)"), r"\1_attn_proj"),
        (re.compile(r"(?:(?<=^)|(?<=\.))((?:img_|txt_)?)mlp\.0(?=\.|$)"), r"\1mlp.fc1"),
        (re.compile(r"(?:(?<=^)|(?<=\.))((?:img_|txt_)?)mlp\.2(?=\.|$)"), r"\1mlp.fc2"),
        (re.compile(r"(?:(?<=^)|(?<=\.))modulation\.lin(?=\.|$)"), "modulation.linear"),
    )

    def canonicalize_module(self, mod_name: str) -> str:
        out = str(mod_name)
        for pat, repl in self._CANON_SEGMENT_RULES:
            out = pat.sub(repl, out)
        return out

    def upstream_alias(self, canon_mod_name: str) -> str:
        out = str(canon_mod_name)
        for pat, repl in self._UPSTREAM_SEGMENT_RULES:
            out = pat.sub(repl, out)
        return out

    def build_lora_aliases(
        self,
        dm: torch.nn.Module,
        targets: Mapping[str, torch.nn.Module],
    ) -> dict[str, tuple[str, tuple[int, int] | None, bool]]:
        key_map: dict[str, tuple[str, tuple[int, int] | None, bool]] = {}
        pat_dbl = re.compile(r"^(double_blocks\.(\d+))\.(.+)$")
        pat_sgl = re.compile(r"^(single_blocks\.(\d+))\.(.+)$")
        for mod_path, mod in targets.items():
            clean_path = mod_path[:-5] if mod_path.endswith(".base") else mod_path
            spec = (mod_path, None, False)

            dp_alias = self.upstream_alias(clean_path)
            if dp_alias != clean_path:
                add_prefixed_aliases(key_map, dp_alias, spec)

            m_d = pat_dbl.fullmatch(clean_path)
            if m_d:
                dbl_prefix, blk_idx, rest = m_d.group(1), m_d.group(2), m_d.group(3)
                out_f = int(getattr(mod, "out_features", 0))
                if rest in ("img_attn.qkv", "txt_attn.qkv") and out_f > 0 and out_f % 3 == 0:
                    third = out_f // 3
                    is_img = rest.startswith("img_attn")
                    for sl_idx, qkv_ch in enumerate(("q", "k", "v")):
                        sl_spec = (mod_path, (sl_idx * third, third), False)
                        add_prefixed_aliases(key_map, f"{dbl_prefix}.{rest[:-4]}.to_{qkv_ch}", sl_spec)
                        if is_img:
                            add_prefixed_aliases(key_map, f"transformer_blocks.{blk_idx}.attn.to_{qkv_ch}", sl_spec)
                        else:
                            add_prefixed_aliases(
                                key_map, f"transformer_blocks.{blk_idx}.attn.add_{qkv_ch}_proj", sl_spec
                            )
                elif rest == "img_attn.proj":
                    add_prefixed_aliases(key_map, f"transformer_blocks.{blk_idx}.attn.to_out.0", spec)
                elif rest == "txt_attn.proj":
                    add_prefixed_aliases(key_map, f"transformer_blocks.{blk_idx}.attn.to_add_out", spec)
                continue

            m_s = pat_sgl.fullmatch(clean_path)
            if m_s and m_s.group(3) == "linear1":
                sgl_prefix = m_s.group(1)
                in_f = int(getattr(mod, "in_features", 0))
                out_f = int(getattr(mod, "out_features", 0))
                if in_f > 0 and out_f >= 3 * in_f:
                    qkv_spec = (mod_path, (0, 3 * in_f), False)
                    add_prefixed_aliases(key_map, f"{sgl_prefix}.linear1_qkv", qkv_spec)
                    for sl_idx, qkv_ch in enumerate(("q", "k", "v")):
                        add_prefixed_aliases(
                            key_map,
                            f"{sgl_prefix}.linear1_to_{qkv_ch}",
                            (mod_path, (sl_idx * in_f, in_f), False),
                        )
        return key_map


class HunyuanVideoKeyRules(_DualSingleStreamKeyRules):
    """Canonical module rules for HunyuanVideo 13B / 1.5."""

    family_id = "hunyuan_video_dense"


class FluxKeyRules(_DualSingleStreamKeyRules):
    """Canonical module rules for Flux dual/single-block DiTs."""

    family_id = "flux_dense"


# Backwards-compatible alias for earlier callers
HunyuanFluxKeyRules = HunyuanVideoKeyRules


class Wan22KeyRules(FamilyKeyRules):
    """Canonical & Diffusers/Musubi/WanFun alias rules for Wan2.1 / Wan2.2 / Fun-VACE."""

    family_id = "wan22_dense"

    _DIRECT_TO_DIFFUSERS: dict[str, str] = {
        "self_attn.q": "attn1.to_q",
        "self_attn.k": "attn1.to_k",
        "self_attn.v": "attn1.to_v",
        "self_attn.o": "attn1.to_out.0",
        "cross_attn.q": "attn2.to_q",
        "cross_attn.k": "attn2.to_k",
        "cross_attn.v": "attn2.to_v",
        "cross_attn.o": "attn2.to_out.0",
        "cross_attn.k_img": "attn2.add_k_proj",
        "cross_attn.v_img": "attn2.add_v_proj",
        "ffn.0": "ffn.net.0.proj",
        "ffn.2": "ffn.net.2",
    }
    _DIFFUSERS_TO_DIRECT: dict[str, str] = {
        **{v: k for k, v in _DIRECT_TO_DIFFUSERS.items()},
        "ffn.net.0": "ffn.0",
    }
    _PAT = re.compile(
        r"^((?:vace_)?blocks\.\d+)\.(self_attn\.(?:q|k|v|o)|cross_attn\.(?:q|k|v|o|k_img|v_img)|ffn\.(?:0|2))$"
    )
    _DIFF_PAT = re.compile(
        r"^((?:vace_)?blocks\.\d+)\.(attn1\.to_(?:q|k|v|out\.0)|attn2\.(?:to_q|to_k|to_v|to_out\.0|add_k_proj|add_v_proj)|ffn\.net\.(?:0\.proj|0|2))$"
    )

    def canonicalize_module(self, mod_name: str) -> str:
        m = self._DIFF_PAT.fullmatch(str(mod_name))
        if not m:
            return str(mod_name)
        blk_prefix, diff_leaf = m.group(1), m.group(2)
        return f"{blk_prefix}.{self._DIFFUSERS_TO_DIRECT[diff_leaf]}"

    def build_lora_aliases(
        self,
        dm: torch.nn.Module,
        targets: Mapping[str, torch.nn.Module],
    ) -> dict[str, tuple[str, tuple[int, int] | None, bool]]:
        key_map: dict[str, tuple[str, tuple[int, int] | None, bool]] = {}
        for mod_path in targets:
            clean_path = mod_path[:-5] if mod_path.endswith(".base") else mod_path
            m = self._PAT.fullmatch(clean_path)
            if not m:
                continue
            blk_prefix, leaf = m.group(1), m.group(2)
            diff_leaf = self._DIRECT_TO_DIFFUSERS[leaf]
            spec = (mod_path, None, False)
            add_prefixed_aliases(key_map, f"{blk_prefix}.{diff_leaf}", spec)
            if leaf == "ffn.0":
                add_prefixed_aliases(key_map, f"{blk_prefix}.ffn.net.0", spec)
        return key_map


class Ltx2KeyRules(FamilyKeyRules):
    """Canonical & Diffusers alias rules for LTX-2 / LTX-2.5."""

    family_id = "ltx2_av_dit"
    _PAT = re.compile(r"^transformer_blocks\.(\d+)\.(.+)$")

    def build_lora_aliases(
        self,
        dm: torch.nn.Module,
        targets: Mapping[str, torch.nn.Module],
    ) -> dict[str, tuple[str, tuple[int, int] | None, bool]]:
        key_map: dict[str, tuple[str, tuple[int, int] | None, bool]] = {}
        for mod_path in targets:
            clean_path = mod_path[:-5] if mod_path.endswith(".base") else mod_path
            m = self._PAT.fullmatch(clean_path)
            if not m:
                continue
            blk_idx, rest = m.group(1), m.group(2)
            spec = (mod_path, None, False)
            rest_variants = {rest, rest.replace(".to_out.0", ".to_out"), rest.replace(".net.0.proj", ".net.0")}
            for rv in rest_variants:
                add_prefixed_aliases(key_map, f"transformer_blocks.{blk_idx}.{rv}", spec)
                add_prefixed_aliases(key_map, f"blocks.{blk_idx}.{rv}", spec)
        return key_map


class MiniMaxH3KeyRules(FamilyKeyRules):
    """Canonical & Diffusers alias rules for MiniMax-H3 fused qkv_proj and SwiGLU mlp.fc1."""

    family_id = "minimax_h3_dense"

    def build_lora_aliases(
        self,
        dm: torch.nn.Module,
        targets: Mapping[str, torch.nn.Module],
    ) -> dict[str, tuple[str, tuple[int, int] | None, bool]]:
        key_map: dict[str, tuple[str, tuple[int, int] | None, bool]] = {}
        for mod_path, mod in targets.items():
            clean_path = mod_path[:-5] if mod_path.endswith(".base") else mod_path
            m_blk = re.fullmatch(r"blocks\.(\d+)\.(attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2))", clean_path)
            m_ref = re.fullmatch(
                r"token_refiner\.blocks\.(\d+)\.(attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2))",
                clean_path,
            )
            if not (m_blk or m_ref):
                continue
            idx = (m_blk or m_ref).group(1)
            leaf = (m_blk or m_ref).group(2)
            short_base = (
                f"transformer_blocks.{idx}"
                if m_blk
                else f"token_refiner.refiner_blocks.{idx}"
            )
            if leaf == "attn.qkv_proj":
                out_f = int(getattr(mod, "out_features", 0))
                if out_f > 0 and out_f % 3 == 0:
                    third = out_f // 3
                    for sl_idx, qkv_name in enumerate(("to_q", "to_k", "to_v")):
                        add_prefixed_aliases(key_map, f"{short_base}.attn.{qkv_name}", (mod_path, (sl_idx * third, third), False))
            elif leaf == "attn.out_proj":
                add_prefixed_aliases(key_map, f"{short_base}.attn.to_out.0", (mod_path, None, False))
            elif leaf == "mlp.fc1":
                add_prefixed_aliases(key_map, f"{short_base}.ff.net.0.proj", (mod_path, None, True))
            elif leaf == "mlp.fc2":
                add_prefixed_aliases(key_map, f"{short_base}.ff.net.2", (mod_path, None, False))
        return key_map


_FAMILY_KEY_RULES: dict[str, FamilyKeyRules] = {
    "hunyuan_video_dense": HunyuanVideoKeyRules(),
    "flux_dense": FluxKeyRules(),
    "wan22_dense": Wan22KeyRules(),
    "ltx2_av_dit": Ltx2KeyRules(),
    "minimax_h3_dense": MiniMaxH3KeyRules(),
    "minimax_h3_image": MiniMaxH3KeyRules(),
}


def resolve_family_key_rules(family_id: str | None) -> FamilyKeyRules | None:
    """Return registered `FamilyKeyRules` for ``family_id`` if available."""
    if not family_id:
        return None
    return _FAMILY_KEY_RULES.get(str(family_id).strip().lower())


def _infer_linear_dims(mod: torch.nn.Module) -> tuple[int | None, int | None]:
    in_f = getattr(mod, "in_features", None)
    out_f = getattr(mod, "out_features", None)
    if in_f is not None and out_f is not None:
        return int(in_f), int(out_f)
    w = getattr(mod, "weight", None)
    if torch.is_tensor(w) and w.ndim >= 2:
        return int(w.shape[1]), int(w.shape[0])
    return None, None


@dataclass(frozen=True)
class MetadataReconciliation:
    """Reconciliation report comparing declared `_quantization_metadata` layers to loaded module tree."""

    mapped_layers: tuple[str, ...]
    converted_sidecars: tuple[str, ...]
    unmapped_layers: tuple[str, ...]


@dataclass
class KeyRemapPlan:
    """Tracks checkpoint/metadata/bypass remappings and validates atomic attachment."""

    family_id: str = "unknown"
    prefix: str = ""
    observed_key_map: dict[str, str] = field(default_factory=dict)
    diffusers_key_map: dict[str, str] = field(default_factory=dict)
    quant_layer_map: dict[str, str] = field(default_factory=dict)
    bypass_map: dict[str, str] = field(default_factory=dict)
    unmapped_metadata_layers: list[str] = field(default_factory=list)

    def record_observed_map(self, mapping: Mapping[str, str], *, is_diffusers: bool = False) -> None:
        target = self.diffusers_key_map if is_diffusers else self.observed_key_map
        src_label = "diffusers_key_map" if is_diffusers else "observed_key_map"
        for src, dst in mapping.items():
            register_mapping(target, str(src), str(dst), source=src_label, allow_identical=True)

    def canonicalize_quant_metadata_layers(
        self,
        qmeta_obj: Mapping[str, Any] | None,
        *,
        rules: FamilyKeyRules | None = None,
        allow_transformer_prefix: bool | None = None,
    ) -> dict[str, Any] | None:
        """Normalize `_quantization_metadata["layers"]` keys using prefix + FamilyKeyRules with conflict detection."""
        if not isinstance(qmeta_obj, Mapping):
            return None
        layers = qmeta_obj.get("layers")
        if not isinstance(layers, Mapping):
            return dict(qmeta_obj)
        active_rules = rules if rules is not None else resolve_family_key_rules(self.family_id)
        new_layers: dict[str, Any] = {}
        seen_src: dict[str, str] = {}
        for raw_layer, spec in layers.items():
            raw_s = str(raw_layer)
            if self.prefix and raw_s.startswith(self.prefix):
                no_pref = raw_s[len(self.prefix) :]
            else:
                no_pref, _ = strip_checkpoint_prefix(raw_s, allow_transformer_prefix=allow_transformer_prefix)
            canon = active_rules.canonicalize_module(no_pref) if active_rules is not None else no_pref
            prev = seen_src.get(canon)
            if prev is not None and prev != raw_s:
                raise KeyConflictError(
                    f"Quantization metadata layer collision: {prev!r} and {raw_s!r} both map to canonical {canon!r}"
                )
            seen_src[canon] = raw_s
            self.quant_layer_map[raw_s] = canon
            new_layers[canon] = spec
        out = dict(qmeta_obj)
        out["layers"] = new_layers
        return out

    def _module_candidates_for_raw(
        self,
        raw_mod_name: str,
        *,
        rules: FamilyKeyRules | None = None,
    ) -> list[list[str]]:
        """Return prioritized candidate tiers: observed, diffusers->observed chained, family rules, raw."""
        raw_clean = str(raw_mod_name)
        if self.prefix and raw_clean.startswith(self.prefix):
            no_pref = raw_clean[len(self.prefix) :]
        else:
            no_pref, _ = strip_checkpoint_prefix(raw_clean, allow_transformer_prefix=True)

        tier_observed: list[str] = []
        tier_diffusers_chained: list[str] = []
        tier_rules: list[str] = []
        tier_raw: list[str] = []

        def _append_unique(lst: list[str], val: str) -> None:
            if val and val not in lst:
                lst.append(val)

        suffixes = (".weight", ".bias", ".comfy_quant")
        base_probes = [no_pref]
        if raw_clean != no_pref:
            base_probes.append(raw_clean)

        for base_probe in base_probes:
            for suf in suffixes:
                probe = f"{base_probe}{suf}"
                if probe in self.observed_key_map:
                    mapped = self.observed_key_map[probe]
                    if mapped.endswith(suf):
                        _append_unique(tier_observed, mapped[: -len(suf)])
                if probe in self.diffusers_key_map:
                    d_mapped = self.diffusers_key_map[probe]
                    o_chained = self.observed_key_map.get(d_mapped, d_mapped)
                    for cand_key in (o_chained, d_mapped):
                        if cand_key.endswith(suf):
                            _append_unique(tier_diffusers_chained, cand_key[: -len(suf)])

        active_rules = rules if rules is not None else resolve_family_key_rules(self.family_id)
        if active_rules is not None:
            for seed in (*tier_observed, *tier_diffusers_chained, no_pref):
                canon_seed = active_rules.canonicalize_module(seed)
                if canon_seed != seed:
                    _append_unique(tier_rules, canon_seed)

        _append_unique(tier_raw, no_pref)
        if raw_clean != no_pref:
            _append_unique(tier_raw, raw_clean)

        return [t for t in (tier_observed, tier_diffusers_chained, tier_rules, tier_raw) if t]

    def resolve_bypass_target(
        self,
        raw_mod_name: str,
        *,
        dm: torch.nn.Module,
        rules: FamilyKeyRules | None = None,
    ) -> tuple[str, torch.nn.Module] | None:
        """Resolve an extracted `.lora_A/.lora_B` module name to `(canonical_path, target_module)`."""
        tiers = self._module_candidates_for_raw(raw_mod_name, rules=rules)
        for tier in tiers:
            hits: list[tuple[str, torch.nn.Module]] = []
            for cand in tier:
                try:
                    mod = resolve_module_path(dm, cand)
                    hits.append((cand, mod))
                except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                    continue
            if not hits:
                continue
            unique_mod_ids = {id(m) for _, m in hits}
            if len(unique_mod_ids) > 1:
                cands_desc = [c for c, _ in hits]
                raise KeyConflictError(
                    f"Ambiguous SVDQuant bypass target for {raw_mod_name!r}: candidates {cands_desc!r} resolve to distinct modules"
                )
            return hits[0]
        return None

    def resolve_and_validate_bypasses(
        self,
        *,
        dm: torch.nn.Module,
        lora_pairs: Mapping[str, Mapping[str, torch.Tensor]],
        observed_key_map: Mapping[str, str] | None = None,
        svd_scale: float = 1.0,
        rules: FamilyKeyRules | None = None,
    ) -> tuple[dict[str, tuple[str, torch.nn.Module, dict[str, torch.Tensor]]], list[str]]:
        """Atomically resolve and validate ALL embedded SVDQuant bypass pairs before any module mutation."""
        if observed_key_map:
            self.record_observed_map(observed_key_map)

        issues: list[str] = []
        if not math.isfinite(float(svd_scale)):
            issues.append(f"Non-finite SVDQuant scale: {svd_scale!r}")

        resolved: dict[str, tuple[str, torch.nn.Module, dict[str, torch.Tensor]]] = {}
        target_sources: dict[str, str] = {}
        target_mod_ids: dict[int, str] = {}

        for raw_mod, pair in lora_pairs.items():
            raw_s = str(raw_mod)
            if "A" not in pair or "B" not in pair:
                issues.append(f"Incomplete SVDQuant LoRA pair for {raw_s!r}: keys={list(pair.keys())}")
                continue
            t_a = pair["A"]
            t_b = pair["B"]
            if not (torch.is_tensor(t_a) and torch.is_tensor(t_b) and t_a.ndim == 2 and t_b.ndim == 2):
                issues.append(f"Invalid SVDQuant tensor rank/ndim for {raw_s!r}")
                continue
            if not (t_a.is_floating_point() and t_b.is_floating_point()):
                issues.append(
                    f"Non-floating SVDQuant tensor dtype for {raw_s!r}: A={t_a.dtype}, B={t_b.dtype}"
                )
                continue
            rank_a = int(t_a.shape[0])
            rank_b = int(t_b.shape[1])
            if rank_a <= 0 or rank_a != rank_b or int(t_a.shape[1]) <= 0 or int(t_b.shape[0]) <= 0:
                issues.append(
                    f"Mismatched or empty SVDQuant shape for {raw_s!r}: A={tuple(t_a.shape)}, B={tuple(t_b.shape)}"
                )
                continue

            try:
                found = self.resolve_bypass_target(raw_s, dm=dm, rules=rules)
            except KeyConflictError as exc:
                issues.append(str(exc))
                continue

            if found is None:
                active_rules = rules if rules is not None else resolve_family_key_rules(self.family_id)
                canon_hint = active_rules.canonicalize_module(raw_s) if active_rules is not None else raw_s
                issues.append(
                    f"Cannot locate SVDQuant target for raw={raw_s!r} (canonical candidate={canon_hint!r}, "
                    f"family={self.family_id}, model={type(dm).__name__})"
                )
                continue

            canon_path, target_mod = found
            prev_raw = target_sources.get(canon_path)
            if prev_raw is not None and prev_raw != raw_s:
                issues.append(
                    f"Conflicting SVDQuant bypass sources {prev_raw!r} and {raw_s!r} -> {canon_path!r}"
                )
                continue
            prev_id_raw = target_mod_ids.get(id(target_mod))
            if prev_id_raw is not None and prev_id_raw != raw_s:
                issues.append(
                    f"Conflicting SVDQuant bypass sources {prev_id_raw!r} and {raw_s!r} share target module {canon_path!r}"
                )
                continue

            in_f, out_f = _infer_linear_dims(target_mod)
            if in_f is None or out_f is None:
                issues.append(
                    f"SVDQuant target module {canon_path!r} ({type(target_mod).__name__}) lacks provable 2D linear dimensions"
                )
                continue
            if int(t_a.shape[1]) != in_f:
                issues.append(
                    f"SVDQuant A shape mismatch on {canon_path!r}: A={tuple(t_a.shape)}, expected in_features={in_f}"
                )
                continue
            if int(t_b.shape[0]) != out_f:
                issues.append(
                    f"SVDQuant B shape mismatch on {canon_path!r}: B={tuple(t_b.shape)}, expected out_features={out_f}"
                )
                continue

            if getattr(target_mod, "_v", None) is not None or getattr(target_mod, "_prefetch", None) is not None:
                issues.append(f"Target module {canon_path!r} is managed by active DynamicVRAM allocation")
                continue

            target_sources[canon_path] = raw_s
            target_mod_ids[id(target_mod)] = raw_s
            self.bypass_map[raw_s] = canon_path
            resolved[canon_path] = (canon_path, target_mod, {"A": t_a, "B": t_b})

        return resolved, issues

    def reconcile_quant_metadata(
        self,
        *,
        dm: torch.nn.Module | None,
        raw_quant_metadata: Mapping[str, Any] | None,
        converted_sidecar_layers: Iterable[str] = (),
        unexpected_keys: Iterable[str] = (),
        rules: FamilyKeyRules | None = None,
    ) -> MetadataReconciliation:
        """Verify declared `_quantization_metadata['layers']` mapped onto the instantiated module tree."""
        conv_tuple = tuple(sorted({str(x) for x in converted_sidecar_layers if str(x)}))
        conv_set = set(conv_tuple)
        unexp_set = {str(x) for x in unexpected_keys}
        if not isinstance(raw_quant_metadata, Mapping):
            self.unmapped_metadata_layers = []
            return MetadataReconciliation(mapped_layers=(), converted_sidecars=conv_tuple, unmapped_layers=())

        layers = raw_quant_metadata.get("layers")
        if not isinstance(layers, Mapping):
            self.unmapped_metadata_layers = []
            return MetadataReconciliation(mapped_layers=(), converted_sidecars=conv_tuple, unmapped_layers=())

        mapped: list[str] = []
        unmapped: list[str] = []
        for raw_layer in layers.keys():
            raw_s = str(raw_layer)
            tiers = self._module_candidates_for_raw(raw_s, rules=rules)
            flat_cands = [cand for tier in tiers for cand in tier]
            is_mapped = False
            for cand in flat_cands:
                if f"{cand}.comfy_quant" in unexp_set:
                    continue
                if dm is not None:
                    try:
                        resolve_module_path(dm, cand)
                        is_mapped = True
                        break
                    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                        continue
                elif cand in conv_set:
                    is_mapped = True
                    break
            if is_mapped:
                mapped.append(raw_s)
            else:
                unmapped.append(raw_s)

        self.unmapped_metadata_layers = list(unmapped)
        return MetadataReconciliation(
            mapped_layers=tuple(mapped),
            converted_sidecars=conv_tuple,
            unmapped_layers=tuple(unmapped),
        )
