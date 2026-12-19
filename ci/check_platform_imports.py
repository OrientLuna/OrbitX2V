#!/usr/bin/env python3
"""Static AST guard for Unix-only APIs + isolated cold-import checks for orbit-x2v."""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "orbit_x2v"

UNIX_ONLY_MODULES = frozenset({"resource", "fcntl", "termios", "pwd", "grp"})

BASE_MODULES = [
    "orbit_x2v",
    "orbit_x2v.cli",
    "orbit_x2v.core.discovery",
]

FULL_MODULES = BASE_MODULES + [
    "orbit_x2v.core",
    "orbit_x2v.worker.supervisor",
    "orbit_x2v.tui.app",
    "orbit_x2v.tui.hud",
    "orbit_x2v.hardware",
    "orbit_x2v.runtime_primitives",
    "orbit_x2v.pinned_memory",
    "orbit_x2v.residency",
    "orbit_x2v.dense.loader",
    "orbit_x2v.dense.text_encoder",
    "orbit_x2v.dense.streaming",
]


def _is_guarded(parents: list[ast.AST]) -> bool:
    for node in parents:
        if isinstance(node, ast.Try):
            for h in node.handlers:
                if h.type is None:
                    return True
                if isinstance(h.type, ast.Name) and h.type.id in ("ImportError", "ModuleNotFoundError", "Exception", "OSError"):
                    return True
                if isinstance(h.type, ast.Tuple) and any(
                    isinstance(e, ast.Name) and e.id in ("ImportError", "ModuleNotFoundError", "Exception", "OSError")
                    for e in h.type.elts
                ):
                    return True
        if isinstance(node, ast.If):
            src = ast.unparse(node.test)
            if any(tok in src for tok in ("sys.platform", "os.name", "hasattr")):
                return True
    return False


def _scan_ast_guards() -> list[str]:
    violations: list[str] = []

    def walk(node: ast.AST, parents: list[ast.AST], rel: str) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in UNIX_ONLY_MODULES and not _is_guarded(parents):
                    violations.append(f"{rel}:{node.lineno}: unguarded import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            if top in UNIX_ONLY_MODULES and not _is_guarded(parents):
                violations.append(f"{rel}:{node.lineno}: unguarded from {node.module} import ...")
        elif isinstance(node, ast.Call):
            func = node.func
            is_cdll = (
                isinstance(func, ast.Attribute)
                and func.attr == "CDLL"
                and isinstance(func.value, ast.Name)
                and func.value.id == "ctypes"
            )
            if is_cdll and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value is None:
                if not _is_guarded(parents):
                    violations.append(f"{rel}:{node.lineno}: unguarded ctypes.CDLL(None)")

        next_parents = [*parents, node]
        for child in ast.iter_child_nodes(node):
            walk(child, next_parents, rel)

    for py_file in sorted(PKG_ROOT.rglob("*.py")):
        rel = str(py_file.relative_to(REPO_ROOT))
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        walk(tree, [], rel)
    return violations


def _run_cold_imports(modules: list[str]) -> None:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("PYTHONPATH", None)
    for mod in modules:
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", "-c", f"import {mod}"],
            cwd=str(REPO_ROOT.parent),
            env=env,
            capture_output=True,
            encoding="utf-8", errors="replace",
            timeout=60,
        )
        if proc.returncode != 0:
            raise AssertionError(f"Cold import failed for {mod}:\n{proc.stderr or proc.stdout}")

    if os.name == "nt":
        win_probe = (
            "from orbit_x2v import pinned_memory as pm; "
            "assert pm._get_libc() is None; "
            "assert pm.fadvise_sequential('unused') is False; "
            "assert pm.fadvise_dontneed('unused') is False; "
            "assert pm.malloc_trim() is False"
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", "-c", win_probe],
            cwd=str(REPO_ROOT.parent),
            env=env,
            capture_output=True,
            encoding="utf-8", errors="replace",
            timeout=60,
        )
        if proc.returncode != 0:
            raise AssertionError(f"Windows pinned_memory probe failed:\n{proc.stderr or proc.stdout}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("base", "full"), default="full")
    args = parser.parse_args()

    violations = _scan_ast_guards()
    if violations:
        raise AssertionError("Platform guard AST violations:\n" + "\n".join(violations))

    mods = BASE_MODULES if args.mode == "base" else FULL_MODULES
    _run_cold_imports(mods)
    print(f"PLATFORM_IMPORT_CHECK_OK: mode={args.mode} modules={len(mods)} ast_violations=0")


if __name__ == "__main__":
    main()
