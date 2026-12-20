"""Multi-family DiT layer discovery profiles for OrbitX2V streaming quantization.

Pure-Python / zero-torch module. Preserves exact tensor key prefixes (stripping only
``model.diffusion_model.`` when present — never stripping ``double_`` or ``transformer_``).
"""

from __future__ import annotations

import re
from typing import Any

from .contracts import LayerDescriptor

_DIFFUSION_PREFIX = "model.diffusion_model."

_H3_RE = re.compile(r"^(?:model\.diffusion_model\.)?blocks\.(\d+)\.(attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2))\.weight$")
_WAN_RE = re.compile(
    r"^(?:model\.diffusion_model\.)?blocks\.(\d+)\.((?:self_attn|cross_attn)\.(?:q|k|v|o)|ffn\.(?:0|2))\.weight$"
)
_LTX_RE = re.compile(
    r"^(?:model\.diffusion_model\.)?transformer_blocks\.(\d+)\."
    r"((?:audio_)?attn[12]\.(?:to_q|to_k|to_v|to_out\.0)|"
    r"(?:audio_to_video|video_to_audio)_attn\.(?:to_q|to_k|to_v|to_out\.0)|"
    r"(?:audio_)?ff\.net\.(?:0\.proj|2))\.weight$"
)
_HY_DOUBLE_RE = re.compile(
    r"^(?:model\.diffusion_model\.)?double_blocks\.(\d+)\."
    r"(img_attn_qkv|img_attn_proj|img_mlp\.fc[12]|txt_attn_qkv|txt_attn_proj|txt_mlp\.fc[12])\.weight$"
)
_HY_SINGLE_RE = re.compile(
    r"^(?:model\.diffusion_model\.)?single_blocks\.(\d+)\.(linear[12])\.weight$"
)


def _has_diffusion_prefix(header: dict[str, Any]) -> str:
    for k in header:
        if isinstance(k, str) and k.startswith(_DIFFUSION_PREFIX):
            return _DIFFUSION_PREFIX
    return ""


def _ltx_modality(sub: str) -> str:
    if sub.startswith(("audio_to_video", "video_to_audio")):
        return "cross"
    if sub.startswith("audio_"):
        return "audio"
    return "video"


def _ltx_shared_group(block_idx: int, sub: str) -> str | None:
    if ".to_q" in sub or ".to_k" in sub or ".to_v" in sub:
        attn_name = sub.rsplit(".", 1)[0]
        # Cross-attention K/V share encoder context; self-attention Q/K/V share hidden input.
        if attn_name.endswith("attn2") or "to_video" in attn_name or "to_audio" in attn_name:
            if sub.endswith((".to_k", ".to_v")):
                return f"b{block_idx}.{attn_name}.kv"
            return None
        return f"b{block_idx}.{attn_name}.qkv"
    return None


def _wan_shared_group(block_idx: int, sub: str) -> str | None:
    if sub in ("self_attn.q", "self_attn.k", "self_attn.v"):
        return f"b{block_idx}.self_attn.qkv"
    if sub in ("cross_attn.k", "cross_attn.v"):
        return f"b{block_idx}.cross_attn.kv"
    return None


def _hy_modality(sub: str) -> str:
    if sub.startswith("txt_"):
        return "cross"
    if sub.startswith("img_"):
        return "video"
    return "shared"


def detect_dit_family(header: dict[str, Any]) -> str:
    """Detect DiT architecture family from a safetensors header dict."""
    has_ltx = False
    has_hy = False
    has_wan = False
    has_h3 = False
    for k, info in header.items():
        if not isinstance(info, dict) or not k.endswith(".weight"):
            continue
        if _LTX_RE.match(k):
            has_ltx = True
            break
        if _HY_DOUBLE_RE.match(k) or _HY_SINGLE_RE.match(k):
            has_hy = True
        elif _WAN_RE.match(k):
            has_wan = True
        elif _H3_RE.match(k):
            has_h3 = True
    if has_ltx:
        return "ltx25"
    if has_hy:
        return "hunyuan15"
    if has_wan:
        return "wan22"
    if has_h3:
        return "minimax_h3"
    return "unknown"


def discover_model_layers(
    header: dict[str, Any],
    *,
    min_features: int = 64,
) -> tuple[str, str, list[LayerDescriptor]]:
    """Return ``(family, key_prefix, layers)`` for supported DiT checkpoints.

    Only strips ``model.diffusion_model.`` as ``key_prefix``; architecture-specific
    container names (``blocks.``, ``transformer_blocks.``, ``double_blocks.``,
    ``single_blocks.``) are always kept intact inside ``LayerDescriptor.name``.
    """
    family = detect_dit_family(header)
    key_prefix = _has_diffusion_prefix(header)
    layers: list[LayerDescriptor] = []

    for key, info in header.items():
        if not isinstance(info, dict):
            continue
        shape = info.get("shape") or []
        if len(shape) != 2:
            continue
        out_f, in_f = int(shape[0]), int(shape[1])
        if out_f < min_features or in_f < min_features:
            continue
        source_dtype = str(info.get("dtype", "BF16"))
        clean_name = key[len(key_prefix) : -len(".weight")] if (key_prefix and key.startswith(key_prefix)) else key[: -len(".weight")]

        if family == "minimax_h3":
            m = _H3_RE.match(key)
            if not m:
                continue
            b_idx = int(m.group(1))
            layers.append(
                LayerDescriptor(
                    name=clean_name,
                    out_features=out_f,
                    in_features=in_f,
                    source_dtype=source_dtype,
                    block_idx=b_idx,
                    modality="shared",
                )
            )
        elif family == "ltx25":
            m = _LTX_RE.match(key)
            if not m:
                continue
            b_idx = int(m.group(1))
            sub = m.group(2)
            layers.append(
                LayerDescriptor(
                    name=clean_name,
                    out_features=out_f,
                    in_features=in_f,
                    source_dtype=source_dtype,
                    block_idx=b_idx,
                    modality=_ltx_modality(sub),
                    shared_input_group=_ltx_shared_group(b_idx, sub),
                )
            )
        elif family == "wan22":
            m = _WAN_RE.match(key)
            if not m:
                continue
            b_idx = int(m.group(1))
            sub = m.group(2)
            layers.append(
                LayerDescriptor(
                    name=clean_name,
                    out_features=out_f,
                    in_features=in_f,
                    source_dtype=source_dtype,
                    block_idx=b_idx,
                    modality="video",
                    shared_input_group=_wan_shared_group(b_idx, sub),
                )
            )
        elif family == "hunyuan15":
            m_d = _HY_DOUBLE_RE.match(key)
            m_s = _HY_SINGLE_RE.match(key) if not m_d else None
            if not m_d and not m_s:
                continue
            m = m_d or m_s
            assert m is not None
            section = "double_blocks" if m_d else "single_blocks"
            local_idx = int(m.group(1))
            sub = m.group(2)
            layers.append(
                LayerDescriptor(
                    name=clean_name,
                    out_features=out_f,
                    in_features=in_f,
                    source_dtype=source_dtype,
                    block_idx=local_idx,
                    modality=_hy_modality(sub),
                    shared_input_group=None,
                    extra={"section": section, "local_block_idx": local_idx},
                )
            )

    if family == "hunyuan15" and layers:
        # Assign monotonic execution-order global block_idx across double_blocks -> single_blocks
        # so scheduling, edge/tail W6 selection, and resume shards never collide.
        double_locals = sorted(
            {int(l.extra["local_block_idx"]) for l in layers if l.extra.get("section") == "double_blocks"}
        )
        single_locals = sorted(
            {int(l.extra["local_block_idx"]) for l in layers if l.extra.get("section") == "single_blocks"}
        )
        d_map = {loc: idx for idx, loc in enumerate(double_locals)}
        offset = len(double_locals)
        s_map = {loc: offset + idx for idx, loc in enumerate(single_locals)}
        remapped: list[LayerDescriptor] = []
        for l in layers:
            sec = l.extra.get("section")
            loc = int(l.extra["local_block_idx"])
            g_idx = d_map[loc] if sec == "double_blocks" else s_map[loc]
            remapped.append(
                LayerDescriptor(
                    name=l.name,
                    out_features=l.out_features,
                    in_features=l.in_features,
                    source_dtype=l.source_dtype,
                    block_idx=g_idx,
                    modality=l.modality,
                    shared_input_group=l.shared_input_group,
                    extra={**l.extra, "global_block_idx": g_idx},
                )
            )
        layers = remapped

    layers.sort(key=lambda x: (x.block_idx if x.block_idx is not None else -1, x.name))
    return family, key_prefix, layers
