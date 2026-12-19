"""Isolated subprocess worker entrypoint for OrbitX2V v0.8+ (zero ComfyUI imports)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

from ..backends.torch_runtime import TorchRuntime, malloc_trim_if_supported, query_memory_snapshot
from ..core.contracts import JobResult, JobSpec, JobStatus, Ownership
from .admission import check_job_admission
from .artifacts import load_artifact_safetensors, save_artifact_safetensors
from .protocol import EventLog, atomic_write_json


def _resolve_logical_cuda_index(spec: JobSpec) -> tuple[str, int]:
    """Resolve ``(device_str, logical_device_index)`` honoring isolated worker pinning."""
    device_str = str(spec.execution.get("device", "cuda:0")).strip().lower()
    if device_str == "cpu":
        return "cpu", 0
    if os.environ.get("ORBIT_ISOLATED_WORKER") == "1":
        return "cuda:0", 0
    if device_str.startswith("cuda:"):
        try:
            idx = int(device_str.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError(f"Invalid CUDA device specifier: {device_str!r}") from exc
        if idx < 0:
            raise ValueError(f"Invalid CUDA device index: {idx}")
        return f"cuda:{idx}", idx
    return "cuda:0", 0


def _run_probe(spec: JobSpec, events: EventLog, runtime: TorchRuntime) -> dict[str, Any]:
    import torch

    device_str, dev_idx = _resolve_logical_cuda_index(spec)
    use_cuda = device_str != "cpu" and torch.cuda.is_available()
    events.emit("cuda_ready", cuda_available=use_cuda, device=device_str)
    runtime.check_cancelled()
    mem = query_memory_snapshot(dev_idx if use_cuda else 0)
    dev_name = torch.cuda.get_device_name(dev_idx) if use_cuda else "cpu"
    cap = list(torch.cuda.get_device_capability(dev_idx)) if use_cuda else None
    return {
        "device_requested": str(spec.execution.get("device", "cuda:0")),
        "device_used": f"cuda:{dev_idx}" if use_cuda else "cpu",
        "device_name": dev_name,
        "capability": cap,
        "torch_version": torch.__version__,
        "memory": mem,
    }


def _run_synthetic_smoke(spec: JobSpec, job_dir: Path, events: EventLog, runtime: TorchRuntime) -> dict[str, Any]:
    import torch

    device_str, dev_idx = _resolve_logical_cuda_index(spec)
    use_cuda = device_str != "cpu" and torch.cuda.is_available()
    events.emit("cuda_ready", cuda_available=use_cuda, device=device_str)
    sleep_s = float(spec.input.get("sleep_s", 0.0))
    if sleep_s > 0.0:
        steps = max(1, int(sleep_s / 0.1))
        for i in range(steps):
            runtime.check_cancelled()
            time.sleep(0.1)
            events.emit("progress", step=i + 1, total=steps)

    if bool(spec.input.get("force_crash", False)):
        raise RuntimeError("injected_worker_crash")

    dev = f"cuda:{dev_idx}" if use_cuda else "cpu"
    seed = int(spec.input.get("seed", 42))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cond = torch.randn((1, 8, 16), generator=gen, dtype=torch.float32)

    events.emit("stage_start", stage="encode", device=dev)
    enc_manifest = save_artifact_safetensors(job_dir / "artifacts", "encode", {"cond": cond}, model_id="synthetic", layout="BTD")
    events.emit("stage_end", stage="encode")
    runtime.check_cancelled()

    events.emit("stage_start", stage="denoise", device=dev)
    enc_t, _ = load_artifact_safetensors(job_dir / "artifacts", "encode")
    preview_enabled = str(spec.execution.get("preview", "off")).strip().lower() in ("on", "true", "1", "auto")
    preview_mode = str(spec.execution.get("preview_mode", "single")).strip().lower()
    demo_delay_s = float(spec.input.get("preview_demo_delay_s", 0.0))
    if preview_enabled:
        import numpy as np
        from ..tui.preview import project_latent_to_rgb, save_preview_png_atomic

        n_steps = 6
        h, w = 24, 42
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn, yn = xx / max(w - 1, 1), yy / max(h - 1, 1)
        # Deterministic retro sunset / horizon scene evolving from pure noise to sharp bands.
        sky = np.stack([0.2 + 0.7 * yn, 0.15 + 0.45 * (1.0 - np.abs(yn - 0.55)), 0.55 - 0.35 * yn], axis=0)
        sun = np.exp(-(((xn - 0.5) * 2.2) ** 2 + ((yn - 0.42) * 3.0) ** 2))
        sky[0] += 0.9 * sun
        sky[1] += 0.65 * sun
        ground = (yn > 0.65).astype(np.float32)
        target = sky * (1.0 - ground[None]) + np.array([-0.5, -0.3, -0.1], dtype=np.float32)[:, None, None] * ground[None]
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 1.0, size=(3, h, w)).astype(np.float32)
        for i in range(n_steps):
            runtime.check_cancelled()
            alpha = float(i + 1) / float(n_steps)
            cur = (1.0 - alpha) * noise + (alpha**0.85) * target
            img = project_latent_to_rgb(cur, family="synthetic", mode=preview_mode, target_width=96)
            save_preview_png_atomic(img, job_dir / "preview.png")
            events.emit("step_preview", step=i + 1, total=n_steps, preview="preview.png", stage="denoise")
            if demo_delay_s > 0.0:
                time.sleep(demo_delay_s)

    with torch.no_grad():
        x = enc_t["cond"].to(dev)
        if dev.startswith("cuda"):
            torch.cuda.synchronize(dev_idx)
        y = (x * 0.5 + 0.25).cpu()
    den_manifest = save_artifact_safetensors(job_dir / "artifacts", "denoise", {"latent": y}, model_id="synthetic", layout="BTD")
    events.emit("stage_end", stage="denoise")

    if dev.startswith("cuda"):
        del x
        torch.cuda.empty_cache()

    return {
        "device_used": dev,
        "latent_shape": list(y.shape),
        "latent_mean": round(float(y.mean().item()), 6),
        "encode_manifest": str(job_dir / "artifacts" / f"{enc_manifest.stage}.manifest.json"),
        "denoise_manifest": str(job_dir / "artifacts" / f"{den_manifest.stage}.manifest.json"),
    }


def _run_generate(spec: JobSpec, job_dir: Path, events: EventLog, runtime: TorchRuntime) -> dict[str, Any]:
    """Dispatch real generation through explicit runtime bridge when requested."""
    import torch

    device_str, dev_idx = _resolve_logical_cuda_index(spec)
    if device_str.startswith("cuda:") and torch.cuda.is_available() and dev_idx != 0 and torch.cuda.device_count() > 1:
        raise ValueError(
            f"Legacy H3 bridge requires single visible GPU (got device={device_str!r} with "
            f"{torch.cuda.device_count()} visible GPUs); use isolation='job' or pin CUDA_VISIBLE_DEVICES."
        )
    events.emit("cuda_ready", cuda_available=torch.cuda.is_available(), device=device_str)
    runtime.check_cancelled()
    family = str(spec.model.get("family", "")).strip().lower()
    comfyui_dir = os.environ.get("ORBIT_COMFYUI_DIR") or spec.execution.get("comfyui_dir")

    family_map = {
        "minimini-h3": "minimini-h3",
        "minimax-h3": "minimini-h3",
        "h3": "minimini-h3",
        "ltx25": "ltx25",
        "ltx-2.5": "ltx25",
        "ltxv": "ltx25",
        "hunyuan15": "hunyuan15",
        "hunyuan-1.5": "hunyuan15",
        "hy15": "hunyuan15",
        "wan22": "wan22",
        "wan-2.2": "wan22",
        "wan": "wan22",
    }
    norm_family = family_map.get(family)
    if norm_family is None:
        raise NotImplementedError(
            f"Unsupported worker generate family={family!r}; "
            "supported: 'minimini-h3', 'ltx25', 'hunyuan15', 'wan22'."
        )
    if not comfyui_dir:
        raise RuntimeError(
            f"Worker generation for family={norm_family!r} currently requires execution.comfyui_dir / --comfyui-dir."
        )

    from ..comfy_bridge.runners import (
        run_h3_family,
        run_hunyuan15_family,
        run_ltx25_family,
        run_wan22_family,
    )

    dispatch = {
        "minimini-h3": run_h3_family,
        "ltx25": run_ltx25_family,
        "hunyuan15": run_hunyuan15_family,
        "wan22": run_wan22_family,
    }

    raw_fname = str(spec.output.get("filename", "output.mp4"))
    protocol_names = {
        "job.json",
        "resolved.json",
        "result.json",
        "metrics.json",
        "events.jsonl",
        "stderr.log",
        "cancel.request",
        "preview.png",
        ".orbit_job.lock",
    }
    if (
        not raw_fname
        or raw_fname in (".", "..")
        or any(sep in raw_fname for sep in ("/", "\\", "\x00"))
        or Path(raw_fname).name != raw_fname
        or raw_fname in protocol_names
    ):
        raise ValueError(f"Unsafe or reserved output.filename: {raw_fname!r}")
    out_mp4 = (job_dir / raw_fname).resolve()
    if out_mp4.parent != job_dir.resolve():
        raise ValueError(f"output.filename escapes job directory: {raw_fname!r}")

    preview_enabled = str(spec.execution.get("preview", "off")).strip().lower() in ("on", "true", "1", "auto")
    preview_mode = str(spec.execution.get("preview_mode", "single")).strip().lower()
    save_history = bool(spec.execution.get("save_preview_history", False))
    preview_path = job_dir / "preview.png"
    hist_dir = job_dir / "preview_steps"
    if preview_path.is_symlink():
        raise ValueError(f"Refusing to follow symlink for preview.png: {preview_path}")
    if save_history and hist_dir.is_symlink():
        raise ValueError(f"Refusing to follow symlink for preview_steps: {hist_dir}")

    stage_cb = None
    if preview_enabled:
        from ..tui.preview import extract_final_video_preview, project_latent_to_rgb, save_preview_png_atomic

        def _on_stage(stage_name: str, info: dict[str, Any]) -> None:
            events.emit("stage_start", stage=stage_name, **info)

        def _on_step(step: int, x0: Any, x: Any, total_steps: int) -> None:
            del x
            runtime.check_cancelled()
            img = project_latent_to_rgb(x0, family=norm_family, mode=preview_mode, target_width=320 if preview_mode == "strip" else 256)
            save_preview_png_atomic(img, preview_path)
            if save_history:
                if hist_dir.is_symlink():
                    raise ValueError(f"Refusing to follow symlink for preview_steps: {hist_dir}")
                hist_dir.mkdir(parents=True, exist_ok=True)
                save_preview_png_atomic(img, hist_dir / f"step_{int(step) + 1:03d}.png")
            events.emit(
                "step_preview",
                step=int(step) + 1,
                total=int(total_steps),
                preview="preview.png",
                stage="denoise",
            )

        step_cb = _on_step
        stage_cb = _on_stage
    else:
        # Always enforce cooperative step-level cancellation even when preview is off.
        def _cancel_only_step(step: int, x0: Any, x: Any, total_steps: int) -> None:
            del step, x0, x, total_steps
            runtime.check_cancelled()

        step_cb = _cancel_only_step

    from ..perf_telemetry import clear_perf_history, get_all_last_perf_lines

    clear_perf_history()
    events.emit("stage_start", stage=f"{norm_family}_generate", family=norm_family)
    out = dispatch[norm_family](
        spec,
        job_dir,
        out_mp4,
        comfyui_dir=str(comfyui_dir),
        step_callback=step_cb,
        stage_callback=stage_cb,
    )
    perf_lines: list[str] = list(get_all_last_perf_lines().values())
    single_pl = out.get("perf_line")
    if isinstance(single_pl, str) and single_pl and single_pl not in perf_lines:
        perf_lines.append(single_pl)
    if perf_lines:
        out["perf_lines"] = perf_lines
        for pl in perf_lines:
            events.emit("perf", line=pl)
    if preview_enabled:
        try:
            if extract_final_video_preview(out_mp4, preview_path, mode=preview_mode, target_width=640):
                events.emit(
                    "step_preview",
                    step=int(spec.sampling.get("steps", 20)),
                    total=int(spec.sampling.get("steps", 20)),
                    preview="preview.png",
                    stage="complete",
                    final=True,
                )
        except Exception:
            pass
    events.emit("stage_end", stage=f"{norm_family}_generate", output_mp4=str(out_mp4))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="OrbitX2V isolated worker entrypoint")
    ap.add_argument("--job", required=True, help="Path to job.json")
    args = ap.parse_args()

    job_path = Path(args.job).resolve()
    job_dir = Path(os.environ.get("ORBIT_JOB_DIR", str(job_path.parent))).resolve()
    result_path = Path(os.environ.get("ORBIT_RESULT_PATH", str(job_dir / "result.json")))
    exec_id = os.environ.get("ORBIT_EXEC_ID", "")
    origin_s = os.environ.get("ORBIT_ORIGIN_MONOTONIC")
    origin_mono = float(origin_s) if origin_s else time.monotonic()
    events = EventLog(job_dir / "events.jsonl", origin_monotonic=origin_mono)
    events.emit("python_ready", pid=os.getpid(), exec_id=exec_id)

    spec = JobSpec.load_json(job_path)
    errors = spec.validate()
    if errors:
        res = JobResult(
            job_id=spec.job_id,
            status=JobStatus.FAILED.value,
            exit_code=2,
            metrics={"exec_id": exec_id} if exec_id else {},
            error="; ".join(errors),
        )
        atomic_write_json(result_path, res.to_dict())
        return 2

    use_trim = os.environ.get("ORBIT_MALLOC_TRIM") == "1"
    runtime = TorchRuntime(ownership=Ownership.WORKER_OWNED, malloc_trim_on_release=use_trim)

    try:
        import torch  # noqa: F401

        events.emit("torch_imported")
        # Full VRAM + UMA admission runs after torch import and before loading any model.
        if spec.execution.get("skip_admission") is not True and spec.operation != "probe":
            _, dev_idx = _resolve_logical_cuda_index(spec)
            adm = check_job_admission(spec, device_index=dev_idx, require_cuda_snapshot=True)
            events.emit("admission", phase="worker_post_torch", **adm.to_dict())
            if not adm.ok:
                res = JobResult(
                    job_id=spec.job_id,
                    status=JobStatus.OOM.value,
                    exit_code=2,
                    metrics={"exec_id": exec_id, "admission_phase": "worker_post_torch"},
                    error=adm.reason,
                )
                atomic_write_json(result_path, res.to_dict())
                return 2

        if spec.operation == "probe":
            outputs = _run_probe(spec, events, runtime)
        elif spec.operation == "synthetic_smoke":
            outputs = _run_synthetic_smoke(spec, job_dir, events, runtime)
        elif spec.operation == "generate":
            outputs = _run_generate(spec, job_dir, events, runtime)
        else:
            raise ValueError(f"Unknown operation: {spec.operation!r}")

        if use_trim:
            malloc_trim_if_supported()

        events.emit("output_committed", operation=spec.operation)
        res = JobResult(
            job_id=spec.job_id,
            status=JobStatus.SUCCEEDED.value,
            exit_code=0,
            outputs=outputs,
            metrics={"exec_id": exec_id} if exec_id else {},
        )
        atomic_write_json(result_path, res.to_dict())
        return 0
    except InterruptedError as exc:
        res = JobResult(
            job_id=spec.job_id,
            status=JobStatus.CANCELLED.value,
            exit_code=130,
            metrics={"exec_id": exec_id} if exec_id else {},
            error=str(exc),
        )
        atomic_write_json(result_path, res.to_dict())
        return 130
    except Exception as exc:
        tb = traceback.format_exc()
        sys.stderr.write(tb + "\n")
        is_oom = (
            isinstance(exc, MemoryError)
            or type(exc).__name__ == "OutOfMemoryError"
            or "out of memory" in str(exc).lower()
        )
        status = JobStatus.OOM.value if is_oom else JobStatus.FAILED.value
        res = JobResult(
            job_id=spec.job_id,
            status=status,
            exit_code=1,
            metrics={"exec_id": exec_id} if exec_id else {},
            error=f"{type(exc).__name__}: {exc}",
        )
        atomic_write_json(result_path, res.to_dict())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
