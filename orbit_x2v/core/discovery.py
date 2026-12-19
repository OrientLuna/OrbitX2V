"""Zero-torch, zero-ComfyUI environment & checkpoint auto-discovery helpers (v0.8+)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

MODELS_DIR_PLACEHOLDER = "${ORBIT_MODELS_DIR}"
COMFYUI_DIR_PLACEHOLDER = "${ORBIT_COMFYUI_DIR}"


def _existing_dir(candidate: str | Path | None) -> str | None:
    if not candidate:
        return None
    try:
        p = Path(str(candidate)).expanduser()
        if p.is_dir():
            return str(p.resolve())
    except OSError:
        return None
    return None


def discover_models_dir(explicit: str | Path | None = None) -> str | None:
    """Locate a local models root directory without importing torch or ComfyUI."""
    if explicit:
        found = _existing_dir(explicit)
        return found if found is not None else str(Path(str(explicit)).expanduser())
    env_val = os.environ.get("ORBIT_MODELS_DIR", "").strip()
    if env_val:
        found = _existing_dir(env_val)
        if found is not None:
            return found
    home = Path.home()
    cwd = Path.cwd()
    for cand in (
        cwd / "models",
        cwd.parent / "models",
        home / "models",
        home / "external" / "orvideo" / "models",
    ):
        found = _existing_dir(cand)
        if found is not None:
            return found
    return None


def discover_comfyui_dir(explicit: str | Path | None = None) -> str | None:
    """Locate a local ComfyUI installation directory without importing torch or ComfyUI."""
    if explicit:
        found = _existing_dir(explicit)
        return found if found is not None else str(Path(str(explicit)).expanduser())
    env_val = os.environ.get("ORBIT_COMFYUI_DIR", "").strip()
    if env_val:
        found = _existing_dir(env_val)
        if found is not None:
            return found
    home = Path.home()
    cwd = Path.cwd()
    for cand in (
        cwd / "ComfyUI",
        cwd.parent / "ComfyUI",
        home / "ComfyUI",
        home / "external" / "orvideo" / "ComfyUI",
    ):
        if (cand / "comfy").is_dir() or (cand / "main.py").is_file():
            found = _existing_dir(cand)
            if found is not None:
                return found
    return None


def infer_checkpoint_defaults(checkpoint_path: str | Path) -> dict[str, Any]:
    """Infer model family, derivative variant, and sensible sampling defaults from checkpoint name."""
    name = Path(str(checkpoint_path)).name.lower()
    if "triprism" in name or "fasth3" in name or "fast_h3" in name:
        is_4s = ("4step" in name or "4-step" in name or "preview" in name) and "omni" not in name
        return {
            "family": "minimini-h3",
            "variant": "TriPrism 4s" if is_4s else "TriPrism 8s",
            "steps": 4 if is_4s else 8,
            "width": 960,
            "height": 544,
            "frames": 65,
        }
    if "regen" in name:
        return {
            "family": "minimini-h3",
            "variant": "Regen2K",
            "steps": 4,
            "width": 832,
            "height": 480,
            "frames": 56,
        }
    if "ltx" in name:
        is_dist = "distilled" in name
        return {
            "family": "ltx25",
            "variant": "22B Distilled" if is_dist else "22B",
            "steps": 8 if is_dist else 20,
            "width": 768,
            "height": 448,
            "frames": 65,
        }
    if "hunyuan" in name or "hy15" in name or "hy1.5" in name:
        is_dist = "distilled" in name
        return {
            "family": "hunyuan15",
            "variant": "480p Distilled" if is_dist else "480p",
            "steps": 8 if is_dist else 20,
            "width": 832,
            "height": 480,
            "frames": 49,
        }
    if "wan" in name:
        is_dual = "high_noise" in name or "low_noise" in name
        return {
            "family": "wan22",
            "variant": "14B Dual-Expert" if is_dual else "14B",
            "steps": 12,
            "width": 832,
            "height": 480,
            "frames": 49,
        }
    if "ref2va" in name:
        return {
            "family": "minimini-h3",
            "variant": "Ref2VA",
            "steps": 20,
            "width": 832,
            "height": 480,
            "frames": 56,
        }
    return {
        "family": "minimini-h3",
        "variant": "FL2VA/T2VA",
        "steps": 20,
        "width": 832,
        "height": 480,
        "frames": 56,
    }


def expand_spec_placeholders(
    data: Any,
    *,
    models_dir: str | Path | None = None,
    comfyui_dir: str | Path | None = None,
) -> Any:
    """Recursively expand ``${ORBIT_MODELS_DIR}`` and ``${ORBIT_COMFYUI_DIR}`` if known.

    When a directory cannot be discovered, the corresponding placeholder is left untouched
    so offline ``validate()`` still succeeds cleanly without crashing.
    """
    m_dir = discover_models_dir(models_dir) if models_dir is not None else discover_models_dir()
    c_dir = discover_comfyui_dir(comfyui_dir) if comfyui_dir is not None else discover_comfyui_dir()
    return _expand_node(data, m_dir=m_dir, c_dir=c_dir)


def _expand_node(node: Any, *, m_dir: str | None, c_dir: str | None) -> Any:
    if isinstance(node, str):
        out = node
        if m_dir is not None and MODELS_DIR_PLACEHOLDER in out:
            out = out.replace(MODELS_DIR_PLACEHOLDER, m_dir)
        if c_dir is not None and COMFYUI_DIR_PLACEHOLDER in out:
            out = out.replace(COMFYUI_DIR_PLACEHOLDER, c_dir)
        return out
    if isinstance(node, list):
        return [_expand_node(item, m_dir=m_dir, c_dir=c_dir) for item in node]
    if isinstance(node, dict):
        return {k: _expand_node(v, m_dir=m_dir, c_dir=c_dir) for k, v in node.items()}
    return node
