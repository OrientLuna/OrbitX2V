#!/usr/bin/env python3
"""Verify installed orbit-x2v wheel/sdist in an isolated environment outside the source tree."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-torch", action="store_true", help="Also exercise torch-dependent CLI/module checks")
    args = parser.parse_args()

    import orbit_x2v

    dist_ver = importlib.metadata.version("orbit-x2v")
    if orbit_x2v.__version__ != dist_ver:
        raise AssertionError(f"Version mismatch: __version__={orbit_x2v.__version__!r} vs metadata={dist_ver!r}")

    prefix_resolved = Path(sys.prefix).resolve()
    mod_path = Path(orbit_x2v.__file__).resolve()
    if not mod_path.is_relative_to(prefix_resolved):
        raise AssertionError(f"orbit_x2v imported from outside sys.prefix ({prefix_resolved}): {mod_path}")

    configs_dir = prefix_resolved / "share" / "orbit-x2v" / "configs"
    cfg_files = sorted(configs_dir.glob("*.json")) if configs_dir.is_dir() else []
    if not cfg_files:
        raise AssertionError(f"Expected installed configs under {configs_dir}, found none")
    for cf in cfg_files:
        json.loads(cf.read_text(encoding="utf-8"))

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("PYTHONPATH", None)
    cli_exe = Path(sys.executable).parent / ("orbit-x2v.exe" if os.name == "nt" else "orbit-x2v")
    cli_cmd = [str(cli_exe)] if cli_exe.is_file() else [sys.executable, "-m", "orbit_x2v.cli"]

    cmds = [["--help"], ["magi2-plan", "--help"], ["magi2-plan"]]

    for cli_args in cmds:
        proc = subprocess.run(
            cli_cmd + cli_args,
            env=env,
            capture_output=True,
            encoding="utf-8", errors="replace",
            timeout=60,
        )
        if proc.returncode != 0:
            raise AssertionError(f"CLI {cli_cmd + cli_args} failed ({proc.returncode}):\n{proc.stderr or proc.stdout}")

    # Smoke-test v0.8 zero-torch discovery and JobSpec validate subcommand
    import tempfile

    import orbit_x2v.core.discovery  # noqa: F401
    if "torch" in sys.modules:
        raise AssertionError("orbit_x2v.core.discovery imported torch unexpectedly")
    with tempfile.TemporaryDirectory(prefix="orbit_smoke_") as td:
        jp = Path(td) / "probe.json"
        jp.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "job_id": "smoke-probe-01",
                    "operation": "probe",
                    "execution": {"device": "cpu"},
                    "output": {"directory": str(Path(td) / "out")},
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            cli_cmd + ["validate", str(jp)],
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if proc.returncode != 0:
            raise AssertionError(f"CLI validate failed ({proc.returncode}):\n{proc.stderr or proc.stdout}")
        if not json.loads(proc.stdout).get("ok"):
            raise AssertionError(f"CLI validate returned ok=False: {proc.stdout}")

    if args.with_torch:
        import orbit_x2v.pinned_memory as pm
        import orbit_x2v.runtime_primitives  # noqa: F401
        if os.name == "nt":
            assert pm._get_libc() is None
            assert pm.fadvise_sequential("unused") is False
            assert pm.malloc_trim() is False

    print(f"SMOKE_INSTALLED_OK: version={dist_ver} configs={len(cfg_files)} with_torch={args.with_torch}")


if __name__ == "__main__":
    main()
