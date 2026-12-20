"""Static AST + runtime import-blocker gate for ComfyUI-free v0.8.0 modules."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import sys

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent / "orbit_x2v"

FORBIDDEN_TOP_LEVEL = (
    "comfy",
    "folder_paths",
    "nodes",
    "comfy_extras",
    "comfy_aimdo",
    "comfy_api",
)

CORE_FREE_TARGETS = [
    PKG_ROOT / "core",
    PKG_ROOT / "worker",
    PKG_ROOT / "tui",
    PKG_ROOT / "quantize",
    PKG_ROOT / "backends" / "torch_runtime.py",
    PKG_ROOT / "dense" / "loader_core.py",
    PKG_ROOT / "dense" / "runner_core.py",
]

CORE_FREE_MODULES = [
    "orbit_x2v.core",
    "orbit_x2v.core.contracts",
    "orbit_x2v.core.ports",
    "orbit_x2v.backends.torch_runtime",
    "orbit_x2v.dense.loader_core",
    "orbit_x2v.dense.runner_core",
    "orbit_x2v.worker",
    "orbit_x2v.worker.protocol",
    "orbit_x2v.worker.admission",
    "orbit_x2v.worker.artifacts",
    "orbit_x2v.worker.supervisor",
    "orbit_x2v.worker.entrypoint",
    "orbit_x2v.tui",
    "orbit_x2v.tui.i18n",
    "orbit_x2v.tui.preview",
    "orbit_x2v.tui.hud",
    "orbit_x2v.tui.app",
    "orbit_x2v.quantize",
    "orbit_x2v.quantize.contracts",
    "orbit_x2v.quantize.profiles",
    "orbit_x2v.quantize.allocator",
    "orbit_x2v.quantize.writer",
    "orbit_x2v.quantize.math_convrot",
    "orbit_x2v.quantize.solvers",
    "orbit_x2v.quantize.solvers_nvfp4",
    "orbit_x2v.quantize.streaming",
]


def _iter_py_files(target: Path):
    if target.is_file():
        yield target
    elif target.is_dir():
        yield from sorted(target.rglob("*.py"))


def _is_forbidden(mod: str | None) -> bool:
    if not mod:
        return False
    top = mod.split(".", 1)[0]
    return top in FORBIDDEN_TOP_LEVEL


def test_static_ast_zero_comfyui_imports_in_v08_core():
    violations: list[str] = []
    for tgt in CORE_FREE_TARGETS:
        if not tgt.exists():
            continue
        for py_file in _iter_py_files(tgt):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if _is_forbidden(alias.name):
                            violations.append(f"{py_file.relative_to(PKG_ROOT)}:{node.lineno} import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    if _is_forbidden(node.module):
                        violations.append(f"{py_file.relative_to(PKG_ROOT)}:{node.lineno} from {node.module}")
    assert not violations, "Forbidden ComfyUI imports found in v0.8 core:\n" + "\n".join(violations)


class _ComfyImportBlocker:
    """sys.meta_path hook rejecting any runtime attempt to import ComfyUI modules."""

    def find_spec(self, fullname: str, path, target=None):
        if _is_forbidden(fullname):
            raise ImportError(f"Blocked ComfyUI import during isolated core execution: {fullname}")
        return None


def test_runtime_import_blocker_allows_v08_core_modules():
    blocker = _ComfyImportBlocker()
    sys.meta_path.insert(0, blocker)
    try:
        for mod_name in CORE_FREE_MODULES:
            if mod_name in sys.modules:
                importlib.reload(sys.modules[mod_name])
            else:
                importlib.import_module(mod_name)
    finally:
        if blocker in sys.meta_path:
            sys.meta_path.remove(blocker)


def test_comfy_managed_model_refuses_destructive_dispose():
    from orbit_x2v.backends.torch_runtime import dispose_owned_model
    from orbit_x2v.core.contracts import Ownership, OwnershipError
    from orbit_x2v.core.ports import ModelHandle

    handle = ModelHandle(name="test_comfy_model", model=object(), ownership=Ownership.COMFY_MANAGED)
    with pytest.raises(OwnershipError):
        dispose_owned_model(handle, use_meta=True)
    assert handle.model is not None and not handle.is_disposed


def test_tui_zero_torch_import_static_and_subprocess():
    import subprocess

    tui_dir = PKG_ROOT / "tui"
    violations: list[str] = []
    for py_file in _iter_py_files(tui_dir):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".", 1)[0] == "torch":
                        violations.append(f"{py_file.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".", 1)[0] == "torch":
                violations.append(f"{py_file.name}:{node.lineno} from {node.module}")
    assert not violations, "TUI must never import torch:\n" + "\n".join(violations)

    code = "import sys, orbit_x2v.tui, orbit_x2v.tui.i18n, orbit_x2v.tui.preview, orbit_x2v.tui.hud, orbit_x2v.tui.app; assert 'torch' not in sys.modules"
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert p.returncode == 0, f"stderr={p.stderr}"
