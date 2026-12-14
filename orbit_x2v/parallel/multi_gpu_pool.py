"""Data-parallel Multi-GPU resident worker pool with per-worker CPU core affinity pinning."""

from __future__ import annotations

import multiprocessing as mp
import os
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence


@dataclass
class DenseJob:
    unet_path: str | Path
    prompt: str
    output_mp4: str | Path
    job_id: str = ""
    first_frame: str | Path | None = None
    last_frame: str | Path | None = None
    task: str = "fl2va"
    ref_images: list[str | Path] | None = None
    ref_audios: list[str | Path] | None = None
    ref_image_size: str = "match"
    width: int = 1024
    height: int = 576
    length: int = 124
    steps: int = 20
    sampler_name: str = "euler"
    scheduler_name: str = "simple"
    seed: int = 9202
    clip_name: str = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    video_vae_name: str = "minimax_h3_video_vae_fp16.safetensors"
    audio_vae_name: str = "minimax_h3_audio_vae_fp32.safetensors"
    fast_video_vae_path: str | Path | None = None
    pruned_loader: bool = True
    keep_gpu_blocks: int | str | None = None
    mlp_chunk_size: int | None = None
    runtime_paradigm: str | None = None
    sage_fp8_attention: bool = False
    step_cache_thresh: float = 0.0
    step_cache_warmup: int = 4
    step_cache_tail: int = 3
    step_cache_max_skips: int = 2
    step_cache_mode: str = "residual_k0"
    step_cache_video_damping: float = 0.0
    step_cache_audio_damping: float = 0.25
    step_cache_offload_to_cpu: bool | None = None
    parallel_workers: int = 8
    ffmpeg_preset: str = "fast"


@dataclass
class MultiGPUJobOutcome:
    index: int
    job_id: str
    gpu_id: int
    cpu_cores: tuple[int, ...]
    result: dict[str, Any] | None = None
    error: str | None = None


@dataclass
class MultiGPUBatchSummary:
    outcomes: list[MultiGPUJobOutcome] = field(default_factory=list)
    wall_seconds: float = 0.0
    total_frames: int = 0
    videos_per_hour: float = 0.0
    effective_fps: float = 0.0
    per_gpu_jobs: dict[int, int] = field(default_factory=dict)
    per_gpu_peak_vram_mb: dict[int, float] = field(default_factory=dict)


def _apply_cpu_affinity(cores: Sequence[int] | None) -> tuple[int, ...]:
    if not cores:
        return ()
    core_tuple = tuple(sorted({int(c) for c in cores}))
    if core_tuple and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(core_tuple))
    return core_tuple


def _worker_loop(
    gpu_id: int,
    cpu_cores: tuple[int, ...],
    runner_kwargs: dict[str, Any],
    job_q: Any,
    res_q: Any,
    visible_devices_env_var: str = "CUDA_VISIBLE_DEVICES",
) -> None:
    if visible_devices_env_var:
        os.environ[visible_devices_env_var] = str(int(gpu_id))
    if runner_kwargs.get("offline", True):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    pinned = _apply_cpu_affinity(cpu_cores)

    from ..dense.runner import MiniMaxH3Runner

    runner = MiniMaxH3Runner(resident=True, **runner_kwargs)
    try:
        runner._bootstrap()
        res_q.put(("ready", int(gpu_id), pinned))
        while True:
            item = job_q.get()
            if item is None:
                break
            idx, job_dict = item
            job_id = str(job_dict.pop("job_id", f"job-{idx}"))
            try:
                gen = runner.generate(**job_dict)
                res_q.put(("done", idx, job_id, int(gpu_id), pinned, asdict(gen), None))
            except Exception:
                res_q.put(("done", idx, job_id, int(gpu_id), pinned, None, traceback.format_exc()))
    finally:
        runner.close()


class MultiGPUDenseWorkerPool:
    """Persistent DP worker pool running 1 resident MiniMaxH3Runner per GPU with CPU affinity pinning."""

    def __init__(
        self,
        *,
        gpu_ids: Sequence[int] = (0, 1),
        cpu_affinity_map: dict[int, Sequence[int]] | None = None,
        comfyui_root: str | Path | None = None,
        models_dir: str | Path | None = None,
        vram_budget_gb: float = 48.0,
        offline: bool = True,
    ) -> None:
        self.gpu_ids = [int(g) for g in gpu_ids]
        if not self.gpu_ids:
            raise ValueError("gpu_ids must contain at least one GPU index")
        self.cpu_affinity_map: dict[int, tuple[int, ...]] = {
            g: tuple(sorted({int(c) for c in (cpu_affinity_map or {}).get(g, ())}))
            for g in self.gpu_ids
        }
        self._runner_kwargs: dict[str, Any] = {
            "vram_budget_gb": float(vram_budget_gb),
            "offline": bool(offline),
        }
        if comfyui_root is not None:
            self._runner_kwargs["comfyui_root"] = str(comfyui_root)
        if models_dir is not None:
            self._runner_kwargs["models_dir"] = str(models_dir)

        self._ctx = mp.get_context("spawn")
        from ..backends.runtime import get_device_runtime

        self._visible_env_var = get_device_runtime("auto").visible_devices_env_var
        self._job_q: Any = None
        self._res_q: Any = None
        self._procs: list[mp.Process] = []
        self._started = False

    def start(self) -> "MultiGPUDenseWorkerPool":
        if self._started:
            return self
        self._job_q = self._ctx.Queue()
        self._res_q = self._ctx.Queue()
        for gid in self.gpu_ids:
            p = self._ctx.Process(
                target=_worker_loop,
                args=(
                    gid,
                    self.cpu_affinity_map[gid],
                    dict(self._runner_kwargs),
                    self._job_q,
                    self._res_q,
                    self._visible_env_var,
                ),
                daemon=False,
            )
            p.start()
            self._procs.append(p)

        ready_count = 0
        deadline = time.monotonic() + 300.0
        while ready_count < len(self.gpu_ids):
            try:
                msg = self._res_q.get(timeout=0.5)
                if msg[0] != "ready":
                    self.close()
                    raise RuntimeError(f"Unexpected worker startup message: {msg}")
                ready_count += 1
            except Exception as exc:
                if exc.__class__.__name__ != "Empty":
                    raise
                dead = [p for p in self._procs if not p.is_alive() and p.exitcode not in (0, None)]
                if dead:
                    codes = [(p.pid, p.exitcode) for p in dead]
                    self.close()
                    raise RuntimeError(f"Worker process died during startup: {codes}")
                if time.monotonic() > deadline:
                    self.close()
                    raise TimeoutError("Timed out waiting for MultiGPUDenseWorkerPool workers")
        self._started = True
        return self

    def map_jobs(self, jobs: Sequence[DenseJob | dict[str, Any]]) -> MultiGPUBatchSummary:
        if not self._started:
            self.start()
        job_list = list(jobs)
        t0 = time.perf_counter()
        for idx, job in enumerate(job_list):
            payload = asdict(job) if isinstance(job, DenseJob) else dict(job)
            payload.setdefault("job_id", f"job-{idx}")
            self._job_q.put((idx, payload))

        outcomes: list[MultiGPUJobOutcome] = [None] * len(job_list)  # type: ignore[list-item]
        per_gpu_jobs: dict[int, int] = {g: 0 for g in self.gpu_ids}
        per_gpu_peak: dict[int, float] = {g: 0.0 for g in self.gpu_ids}
        total_frames = 0
        received = 0
        while received < len(job_list):
            try:
                msg = self._res_q.get(timeout=0.5)
            except Exception as exc:
                if exc.__class__.__name__ != "Empty":
                    raise
                dead = [p for p in self._procs if not p.is_alive() and p.exitcode not in (0, None)]
                if dead:
                    codes = [(p.pid, p.exitcode) for p in dead]
                    self.close()
                    raise RuntimeError(f"MultiGPUDenseWorkerPool worker died mid-batch: {codes}")
                if self._procs and not any(p.is_alive() for p in self._procs):
                    self.close()
                    raise RuntimeError("All MultiGPUDenseWorkerPool workers exited before batch completed")
                continue

            kind, idx, job_id, gid, pinned, result, err = msg
            if kind != "done":
                raise RuntimeError(f"Unexpected worker message: {kind}")
            outcomes[idx] = MultiGPUJobOutcome(
                index=idx,
                job_id=job_id,
                gpu_id=gid,
                cpu_cores=pinned,
                result=result,
                error=err,
            )
            per_gpu_jobs[gid] = per_gpu_jobs.get(gid, 0) + 1
            if result is not None:
                total_frames += int(result.get("frames", 0))
                peak_mb = float(result.get("torch_peak_allocated_mb", 0.0))
                per_gpu_peak[gid] = max(per_gpu_peak.get(gid, 0.0), peak_mb)
            received += 1

        wall_s = max(1e-6, time.perf_counter() - t0)
        ok_count = sum(1 for o in outcomes if o.error is None)
        return MultiGPUBatchSummary(
            outcomes=outcomes,
            wall_seconds=round(wall_s, 3),
            total_frames=total_frames,
            videos_per_hour=round((ok_count / wall_s) * 3600.0, 2),
            effective_fps=round(total_frames / wall_s, 3),
            per_gpu_jobs=per_gpu_jobs,
            per_gpu_peak_vram_mb={g: round(v, 2) for g, v in per_gpu_peak.items()},
        )

    def close(self) -> None:
        if self._started or self._procs:
            for p in self._procs:
                if p.is_alive() and self._job_q is not None:
                    try:
                        self._job_q.put(None)
                    except Exception:
                        pass
            for p in self._procs:
                p.join(timeout=10.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5.0)
            self._procs.clear()
            for q in (self._job_q, self._res_q):
                if q is not None:
                    try:
                        q.close()
                        q.join_thread()
                    except Exception:
                        pass
            self._job_q = None
            self._res_q = None
            self._started = False

    def __enter__(self) -> "MultiGPUDenseWorkerPool":
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.close()
