#!/usr/bin/env python3
"""Verify orbit-x2v version consistency across pyproject.toml, __init__.py, CHANGELOG.md, and optional git tag."""

from __future__ import annotations

import argparse
import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_init_version() -> str:
    txt = (REPO_ROOT / "orbit_x2v" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', txt, re.MULTILINE)
    if not m:
        raise AssertionError("Could not find __version__ in orbit_x2v/__init__.py")
    return m.group(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="", help="Optional git tag name (e.g. v0.5.5)")
    parser.add_argument("--strict-semver", action="store_true", help="Require strict X.Y.Z SemVer")
    args = parser.parse_args()

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pkg_ver = str(pyproject["project"]["version"])
    init_ver = _read_init_version()
    if pkg_ver != init_ver:
        raise AssertionError(f"Version mismatch: pyproject.toml={pkg_ver!r} vs __init__.py={init_ver!r}")

    if args.strict_semver and not re.fullmatch(r"\d+\.\d+\.\d+", pkg_ver):
        raise AssertionError(f"Version {pkg_ver!r} does not match strict X.Y.Z SemVer")

    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    if f"## [{pkg_ver}]" not in changelog:
        raise AssertionError(f"CHANGELOG.md missing heading '## [{pkg_ver}]'")

    if args.tag:
        norm_tag = args.tag.strip()
        if not norm_tag.startswith("v"):
            raise AssertionError(f"Release tag {norm_tag!r} must start with 'v'")
        if norm_tag[1:] != pkg_ver:
            raise AssertionError(f"Tag {norm_tag!r} does not match pyproject.toml version {pkg_ver!r}")

    print(f"VERSION_CHECK_OK: orbit-x2v {pkg_ver}")


if __name__ == "__main__":
    main()
