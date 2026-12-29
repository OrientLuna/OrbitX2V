"""Unit tests for pure-stdlib ``orbit_x2v.quantize.model_card`` and ``--emit-card`` CLI flag."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from orbit_x2v.quantize.model_card import (
    ORBIT_BADGE_MD,
    ORBIT_COMMUNITY_HF_URL,
    render_quantize_model_card,
    write_quantize_model_card,
)


def test_import_has_no_torch_dependency() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import orbit_x2v.quantize.model_card; assert 'torch' not in sys.modules",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_render_run_report_hybrid_w6_no_nvfp4_fabrication() -> None:
    rep = {
        "output": "/tmp/out/my_model_hybrid_w6.safetensors",
        "output_gib": 12.839,
        "family": "minimax_h3",
        "solver": "convrot_ldlq",
        "target_format": "hybrid_w6",
        "format_counts": {"w6a8_int8": 48, "asym_w4a8_int8": 152},
        "provenance": {"version": "0.9.2", "solver": "convrot_ldlq"},
        "timings": {"total_s": 4056.9},
        "memory": {"peak_rss_gib": 11.77, "peak_vram_gib": 3.70},
    }
    md = render_quantize_model_card(rep, mode="run")
    assert ORBIT_BADGE_MD in md
    assert ORBIT_COMMUNITY_HF_URL in md
    assert "  - orbit-x2v" in md
    assert "  - minimax-h3" in md
    assert "  - w4a8" in md
    assert "  - w6a8" in md
    assert "nvfp4" not in md.lower()
    assert "`12.839 GiB`" in md
    assert "`asym_w4a8_int8`: 152" in md
    assert "`w6a8_int8`: 48" in md
    assert "`200`" in md
    assert "peak RSS `11.77 GiB`" in md


def test_render_and_write_verify_report(tmp_path: Path) -> None:
    rep = {
        "path": "/tmp/out/my_model_w4a8.safetensors",
        "gib": 11.762,
        "ok": True,
        "n_quantized_layers": 200,
        "format_counts": {"asym_w4a8_int8": 200},
        "provenance": {"version": "0.9.2", "solver": "rtn"},
        "errors": [],
        "warnings": [],
        "source_comparison": {
            "n_compared": 200,
            "mean_sqnr_db": 22.715,
            "min_sqnr_db": 22.678,
            "mean_cosine": 0.997321,
        },
    }
    out_p = tmp_path / "cards" / "MODEL_CARD_SNIPPET.md"
    written = write_quantize_model_card(rep, out_p, mode="verify", model_name="Custom-Title")
    assert written == out_p
    txt = out_p.read_text(encoding="utf-8")
    assert "# Custom-Title" in txt
    assert "`ok=True`, errors=`0`, warnings=`0`" in txt
    assert "mean SQNR `22.715 dB`" in txt
    assert "mean cos `0.997321`" in txt
    assert "completely optional under Apache-2.0" in txt


def test_cli_help_exposes_emit_card() -> None:
    for subcmd in ("run", "verify"):
        proc = subprocess.run(
            [sys.executable, "-m", "orbit_x2v.cli", "quantize", subcmd, "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "--emit-card" in proc.stdout
