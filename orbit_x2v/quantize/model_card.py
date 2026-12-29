"""Pure-stdlib model-card snippet generator for ``orbit-x2v quantize --emit-card``.

Zero ``torch`` / ComfyUI dependency so it can be imported on any CPU host or CI runner.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

ORBIT_REPO_URL = "https://github.com/OrientLuna/OrbitX2V"
ORBIT_BADGE_MD = (
    "[![Quantized with OrbitX2V]"
    "(https://img.shields.io/badge/Quantized%20with-OrbitX2V-0F172A?style=flat-square)]"
    f"({ORBIT_REPO_URL})"
)
ORBIT_COMMUNITY_HF_URL = "https://huggingface.co/models?other=orbit-x2v"


def _fmt_num(val: Any, digits: int = 3) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{val:.{digits}f}"
    return "—"


def _extract_tags(report: dict[str, Any], fmt_counts: dict[str, Any]) -> list[str]:
    tags: list[str] = ["orbit-x2v", "quantization", "comfyui"]
    fam = str(report.get("family") or "").strip().lower()
    if fam:
        tags.append(fam.replace("_", "-"))
    keys_low = " ".join(str(k).lower() for k in fmt_counts.keys())
    target_fmt = str(report.get("target_format") or report.get("format") or "").lower()
    for tag, needles in (
        ("w4a8", ("w4a8",)),
        ("w6a8", ("w6a8", "hybrid_w6")),
        ("nvfp4", ("nvfp4",)),
    ):
        if any(n in keys_low or n in target_fmt for n in needles):
            if tag not in tags:
                tags.append(tag)
    prov = report.get("provenance") if isinstance(report.get("provenance"), dict) else {}
    solver = str(report.get("solver") or prov.get("solver") or "").strip().lower()
    if "ldlq" in solver and "ldlq" not in tags:
        tags.append("ldlq")
    if "convrot" in solver and "convrot" not in tags:
        tags.append("convrot")
    return tags


def render_quantize_model_card(
    report: dict[str, Any],
    *,
    mode: str = "run",
    model_name: str | None = None,
) -> str:
    """Render a copy-ready Markdown model-card snippet from a ``run`` or ``verify`` report."""
    out_raw = report.get("output") or report.get("path") or "model_quantized.safetensors"
    file_name = Path(str(out_raw)).name
    title = model_name or Path(file_name).stem

    prov = report.get("provenance") if isinstance(report.get("provenance"), dict) else {}
    fmt_counts = report.get("format_counts") if isinstance(report.get("format_counts"), dict) else {}
    tags = _extract_tags(report, fmt_counts)

    solver = str(report.get("solver") or prov.get("solver") or "unknown")
    engine_ver = str(prov.get("version") or report.get("engine_version") or "unknown")
    size_gib = report.get("output_gib")
    if size_gib is None:
        size_gib = report.get("gib")
    if size_gib is None and isinstance(report.get("bytes"), int):
        size_gib = report["bytes"] / (1024**3)
    size_str = f"{_fmt_num(size_gib, 3)} GiB" if isinstance(size_gib, (int, float)) else "—"

    n_layers = report.get("n_quantized_layers")
    if n_layers is None:
        n_layers = sum(int(v) for v in fmt_counts.values() if isinstance(v, (int, float))) or None
    fmt_summary = ", ".join(f"`{k}`: {v}" for k, v in sorted(fmt_counts.items())) or "—"

    lines: list[str] = [
        "<!-- Suggested YAML tags (copy into your README frontmatter) -->",
        "<!--",
        "tags:",
    ]
    for t in tags:
        lines.append(f"  - {t}")
    lines.extend(
        [
            "-->",
            "",
            ORBIT_BADGE_MD,
            "",
            f"# {title}",
            "",
            f"Quantized checkpoint generated with [OrbitX2V]({ORBIT_REPO_URL}) (`{engine_ver}`, `{solver}`). "
            "Compatible with **stock ComfyUI** (`Load Diffusion Model`, zero custom nodes required for standard int8/w4a8/w6a8 layouts).",
            "",
            "## Quantization Summary",
            "",
            "| Field | Value |",
            "| :--- | :--- |",
            f"| File | `{file_name}` |",
            f"| Size | `{size_str}` |",
            f"| Solver | `{solver}` |",
            f"| Quantized Layers | `{n_layers if n_layers is not None else '—'}` |",
            f"| Layer Formats | {fmt_summary} |",
        ]
    )

    if mode == "verify" or "ok" in report:
        ok_val = report.get("ok")
        errs = report.get("errors") if isinstance(report.get("errors"), list) else []
        warns = report.get("warnings") if isinstance(report.get("warnings"), list) else []
        lines.append(f"| Integrity Check | `ok={ok_val}`, errors=`{len(errs)}`, warnings=`{len(warns)}` |")

    sc = report.get("source_comparison")
    if isinstance(sc, dict) and sc:
        n_cmp = sc.get("n_compared", "—")
        lines.append(
            f"| Weight Fidelity (`{n_cmp}` layers FP64) | "
            f"mean SQNR `{_fmt_num(sc.get('mean_sqnr_db'), 3)} dB`, "
            f"min `{_fmt_num(sc.get('min_sqnr_db'), 3)} dB`, "
            f"mean cos `{_fmt_num(sc.get('mean_cosine'), 6)}` |"
        )

    mem = report.get("memory") if isinstance(report.get("memory"), dict) else {}
    timings = report.get("timings") if isinstance(report.get("timings"), dict) else {}
    if timings.get("total_s") is not None or mem.get("peak_rss_gib") is not None:
        parts = []
        if timings.get("total_s") is not None:
            parts.append(f"total `{_fmt_num(timings['total_s'], 1)} s`")
        if mem.get("peak_rss_gib") is not None:
            parts.append(f"peak RSS `{_fmt_num(mem['peak_rss_gib'], 2)} GiB`")
        if mem.get("peak_vram_gib") is not None:
            parts.append(f"peak VRAM `{_fmt_num(mem['peak_vram_gib'], 2)} GiB`")
        if parts:
            lines.append(f"| Quantize Telemetry | {', '.join(parts)} |")

    lines.extend(
        [
            "",
            "## Reproduce & Verify",
            "",
            "```bash",
            "orbit-x2v quantize prep-calib model.safetensors -o ./calib",
            f"orbit-x2v quantize run model.safetensors -o ./{file_name} --solver {solver}",
            f"orbit-x2v quantize verify ./{file_name} --compare-source model.safetensors --emit-card MODEL_CARD_SNIPPET.md",
            "```",
            "",
            "## Optional Attribution",
            "",
            f"*Built and published with OrbitX2V? Feel free to keep the `orbit-x2v` tag or badge above so others can "
            f"reproduce and discover your checkpoint ([browse community models]({ORBIT_COMMUNITY_HF_URL})) "
            "— completely optional under Apache-2.0.*",
            "",
        ]
    )
    return "\n".join(lines)


def write_quantize_model_card(
    report: dict[str, Any],
    out_path: Path | str,
    *,
    mode: str = "run",
    model_name: str | None = None,
) -> Path:
    """Write the rendered model-card Markdown snippet to ``out_path`` (UTF-8)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_quantize_model_card(report, mode=mode, model_name=model_name), encoding="utf-8")
    return p
