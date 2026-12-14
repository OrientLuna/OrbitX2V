"""Dual-GPU Disaggregated Stage Residency Pipeline (GPU 0: DiT, GPU 1: Encoder + VAEs).

Overlaps Scene k DiT denoising (GPU 0) with Scene k+1 Stage-1 conditioning encode and
Scene k-1 Video/Audio VAE decode (GPU 1) while maintaining a BoundedConditioningCache
for repeated text/multimodal prompts without intra-GPU model swapping bubbles.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from ..conditioning_cache import BoundedConditioningCache, build_conditioning_cache_key


@dataclass
class DisaggregatedStageConfig:
    """Configuration for Dual-GPU Disaggregated Stage Residency."""

    dit_gpu_id: int = 0
    enc_vae_gpu_id: int = 1
    cond_cache_max_bytes: int = 2 * (1024**3)
    cond_cache_max_entries: int = 32
    max_inflight: int = 2
    visible_devices_env_var: str = "CUDA_VISIBLE_DEVICES"
    startup_timeout_s: float = 300.0


@dataclass
class DisaggregatedSceneJob:
    """Single scene input submitted to ``DisaggregatedDualGPUPipeline``."""

    scene_id: str
    prompt: str
    cache_key: str | None = None
    seed: int = 5201
    width: int = 832
    height: int = 480
    length: int = 64
    steps: int = 8
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class DisaggregatedSceneOutcome:
    """Per-scene timing and decoded summary produced by ``DisaggregatedDualGPUPipeline``."""

    index: int
    scene_id: str
    cache_hit: bool
    t_encode_s: float
    t_dit_s: float
    t_decode_s: float
    cond_xfer_ms: float
    lat_xfer_ms: float
    output: Any = None
    error: str | None = None


@dataclass
class DisaggregatedBatchSummary:
    """End-to-end batch summary for disaggregated multi-scene execution."""

    outcomes: list[DisaggregatedSceneOutcome] = field(default_factory=list)
    wall_seconds: float = 0.0
    cache_stats: dict[str, int] = field(default_factory=dict)
    gpu0_load_s: float = 0.0
    gpu1_load_s: float = 0.0


def _dit_worker_loop(
    gpu_id: int,
    visible_env_var: str,
    setup_dit_fn: Callable[[], Any],
    dit_fn: Callable[[Any, DisaggregatedSceneJob, Any], Any],
    cond_q: Any,
    lat_q: Any,
    rep_q: Any,
    shutdown_fn: Callable[[Any], None] | None = None,
) -> None:
    if visible_env_var:
        os.environ[visible_env_var] = str(int(gpu_id))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    state = None
    try:
        t0 = time.perf_counter()
        state = setup_dit_fn()
        rep_q.put(("dit_ready", round(time.perf_counter() - t0, 3)))
        while True:
            item = cond_q.get()
            if item is None:
                lat_q.put(None)
                break
            idx, job, cond_payload, meta, t_sent = item
            t_recv = time.perf_counter()
            td0 = time.perf_counter()
            lat_payload = dit_fn(state, job, cond_payload)
            td1 = time.perf_counter()
            meta = dict(meta)
            meta["cond_xfer_ms"] = round((t_recv - t_sent) * 1000.0, 2)
            meta["t_dit_s"] = round(td1 - td0, 4)
            lat_q.put((idx, job, lat_payload, meta, time.perf_counter()))
    except Exception:
        rep_q.put(("dit_error", traceback.format_exc()))
        try:
            lat_q.put(None)
        except Exception:
            pass
    finally:
        if state is not None and shutdown_fn is not None:
            try:
                shutdown_fn(state)
            except Exception:
                pass


def _enc_vae_worker_loop(
    gpu_id: int,
    visible_env_var: str,
    cache_max_bytes: int,
    cache_max_entries: int,
    setup_enc_vae_fn: Callable[[], Any],
    encode_fn: Callable[[Any, DisaggregatedSceneJob], Any],
    decode_fn: Callable[[Any, DisaggregatedSceneJob, Any], Any],
    job_in_q: Any,
    cond_q: Any,
    lat_q: Any,
    rep_q: Any,
    shutdown_fn: Callable[[Any], None] | None = None,
) -> None:
    if visible_env_var:
        os.environ[visible_env_var] = str(int(gpu_id))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    state = None
    try:
        t0 = time.perf_counter()
        state = setup_enc_vae_fn()
        cond_cache = BoundedConditioningCache(max_bytes=cache_max_bytes, max_entries=cache_max_entries)
        rep_q.put(("enc_vae_ready", round(time.perf_counter() - t0, 3)))

        def _decode_one(lat_item: Any) -> None:
            idx, job, lat_payload, meta, t_lat_sent = lat_item
            t_lr = time.perf_counter()
            tv0 = time.perf_counter()
            decoded = decode_fn(state, job, lat_payload)
            tv1 = time.perf_counter()
            outcome = DisaggregatedSceneOutcome(
                index=int(idx),
                scene_id=job.scene_id,
                cache_hit=bool(meta["cache_hit"]),
                t_encode_s=float(meta["t_encode_s"]),
                t_dit_s=float(meta["t_dit_s"]),
                t_decode_s=round(tv1 - tv0, 4),
                cond_xfer_ms=float(meta["cond_xfer_ms"]),
                lat_xfer_ms=round((t_lr - t_lat_sent) * 1000.0, 2),
                output=decoded,
            )
            rep_q.put(("outcome", outcome))

        def _drain_completed_latents() -> int:
            drained = 0
            while True:
                try:
                    lat_item = lat_q.get_nowait()
                except queue.Empty:
                    return drained
                if lat_item is None:
                    return drained
                _decode_one(lat_item)
                drained += 1

        while True:
            batch_item = job_in_q.get()
            if batch_item is None:
                break
            batch_jobs: list[tuple[int, DisaggregatedSceneJob]] = batch_item
            expected = len(batch_jobs)
            decoded_here = 0
            for idx, job in batch_jobs:
                decoded_here += _drain_completed_latents()
                ckey = job.cache_key or build_conditioning_cache_key(
                    encoder_identity="disagg_stage1",
                    prompt=job.prompt,
                    conditioning_cfg={"w": job.width, "h": job.height, "l": job.length, **job.extra},
                )
                te0 = time.perf_counter()
                cached = cond_cache.get(ckey)
                if cached is not None:
                    cond_payload = cached
                    cache_hit = True
                else:
                    cond_payload = encode_fn(state, job)
                    cond_cache.put(ckey, cond_payload)
                    cache_hit = False
                te1 = time.perf_counter()
                cond_q.put((
                    idx,
                    job,
                    cond_payload,
                    {"cache_hit": cache_hit, "t_encode_s": round(te1 - te0, 4)},
                    time.perf_counter(),
                ))

            rep_q.put(("enc_batch_submitted", expected, cond_cache.stats()))
            while decoded_here < expected:
                lat_item = lat_q.get()
                if lat_item is None:
                    break
                _decode_one(lat_item)
                decoded_here += 1
            rep_q.put(("batch_done", decoded_here, cond_cache.stats()))
    except Exception:
        rep_q.put(("enc_vae_error", traceback.format_exc()))
    finally:
        if state is not None and shutdown_fn is not None:
            try:
                shutdown_fn(state)
            except Exception:
                pass


class DisaggregatedDualGPUPipeline:
    """Persistent Dual-GPU Disaggregated Stage Residency orchestrator."""

    def __init__(
        self,
        *,
        setup_dit_fn: Callable[[], Any],
        dit_fn: Callable[[Any, DisaggregatedSceneJob, Any], Any],
        setup_enc_vae_fn: Callable[[], Any],
        encode_fn: Callable[[Any, DisaggregatedSceneJob], Any],
        decode_fn: Callable[[Any, DisaggregatedSceneJob, Any], Any],
        shutdown_dit_fn: Callable[[Any], None] | None = None,
        shutdown_enc_vae_fn: Callable[[Any], None] | None = None,
        config: DisaggregatedStageConfig | None = None,
    ) -> None:
        self.cfg = config or DisaggregatedStageConfig()
        self._setup_dit_fn = setup_dit_fn
        self._dit_fn = dit_fn
        self._setup_enc_vae_fn = setup_enc_vae_fn
        self._encode_fn = encode_fn
        self._decode_fn = decode_fn
        self._shutdown_dit_fn = shutdown_dit_fn
        self._shutdown_enc_vae_fn = shutdown_enc_vae_fn

        self._ctx = mp.get_context("spawn")
        self._job_in_q: Any = None
        self._cond_q: Any = None
        self._lat_q: Any = None
        self._rep_q: Any = None
        self._procs: list[mp.Process] = []
        self._started = False
        self.gpu0_load_s = 0.0
        self.gpu1_load_s = 0.0

    def start(self) -> "DisaggregatedDualGPUPipeline":
        if self._started:
            return self
        self._job_in_q = self._ctx.Queue()
        self._cond_q = self._ctx.Queue(maxsize=max(1, int(self.cfg.max_inflight)))
        self._lat_q = self._ctx.Queue()
        self._rep_q = self._ctx.Queue()

        p0 = self._ctx.Process(
            target=_dit_worker_loop,
            args=(
                self.cfg.dit_gpu_id,
                self.cfg.visible_devices_env_var,
                self._setup_dit_fn,
                self._dit_fn,
                self._cond_q,
                self._lat_q,
                self._rep_q,
                self._shutdown_dit_fn,
            ),
            daemon=False,
        )
        p1 = self._ctx.Process(
            target=_enc_vae_worker_loop,
            args=(
                self.cfg.enc_vae_gpu_id,
                self.cfg.visible_devices_env_var,
                self.cfg.cond_cache_max_bytes,
                self.cfg.cond_cache_max_entries,
                self._setup_enc_vae_fn,
                self._encode_fn,
                self._decode_fn,
                self._job_in_q,
                self._cond_q,
                self._lat_q,
                self._rep_q,
                self._shutdown_enc_vae_fn,
            ),
            daemon=False,
        )
        p0.start()
        p1.start()
        self._procs = [p0, p1]

        ready: set[str] = set()
        deadline = time.monotonic() + float(self.cfg.startup_timeout_s)
        while len(ready) < 2:
            try:
                msg = self._rep_q.get(timeout=0.5)
            except queue.Empty as exc:
                if time.monotonic() > deadline:
                    self.close()
                    raise TimeoutError("DisaggregatedDualGPUPipeline timed out starting workers") from exc
                dead = [p for p in self._procs if not p.is_alive() and p.exitcode not in (0, None)]
                if dead:
                    self.close()
                    raise RuntimeError(f"Worker crashed on startup: {[(p.pid, p.exitcode) for p in dead]}") from exc
                continue
            tag = msg[0]
            if tag in ("dit_error", "enc_vae_error"):
                self.close()
                raise RuntimeError(f"Worker startup failed ({tag}):\n{msg[1]}")
            if tag == "dit_ready":
                self.gpu0_load_s = float(msg[1])
                ready.add("dit")
            elif tag == "enc_vae_ready":
                self.gpu1_load_s = float(msg[1])
                ready.add("enc_vae")
        self._started = True
        return self

    def run_batch(self, jobs: list[DisaggregatedSceneJob]) -> DisaggregatedBatchSummary:
        if not self._started:
            self.start()
        if not jobs:
            return DisaggregatedBatchSummary(gpu0_load_s=self.gpu0_load_s, gpu1_load_s=self.gpu1_load_s)

        t0 = time.perf_counter()
        indexed = list(enumerate(jobs))
        # Tell GPU 1 worker to emit BATCH_END marker via GPU 0 after enqueueing all scenes cleanly?
        # Wait: GPU 0 only sees cond_q! So enqueueing a per-batch sentinel on cond_q requires GPU 0
        # to echo BATCH_END to lat_q when item == "BATCH_END"! Let's keep that crisp protocol.
        self._job_in_q.put(indexed)

        outcomes: list[DisaggregatedSceneOutcome] = []
        cache_stats: dict[str, int] = {}
        while len(outcomes) < len(jobs):
            try:
                msg = self._rep_q.get(timeout=0.5)
            except queue.Empty as exc:
                dead = [p for p in self._procs if not p.is_alive() and p.exitcode not in (0, None)]
                if dead:
                    self.close()
                    raise RuntimeError(f"Worker crashed during batch: {[(p.pid, p.exitcode) for p in dead]}") from exc
                continue
            tag = msg[0]
            if tag in ("dit_error", "enc_vae_error"):
                self.close()
                raise RuntimeError(f"Disaggregated worker error ({tag}):\n{msg[1]}")
            if tag == "outcome":
                outcomes.append(msg[1])
            elif tag == "enc_batch_submitted":
                cache_stats = dict(msg[2])
        # Wait for batch_done or return directly when outcomes == len(jobs)
        outcomes.sort(key=lambda o: o.index)
        return DisaggregatedBatchSummary(
            outcomes=outcomes,
            wall_seconds=round(time.perf_counter() - t0, 4),
            cache_stats=cache_stats,
            gpu0_load_s=self.gpu0_load_s,
            gpu1_load_s=self.gpu1_load_s,
        )

    def close(self) -> None:
        if self._job_in_q is not None:
            try:
                self._job_in_q.put(None)
            except Exception:
                pass
        if self._cond_q is not None:
            try:
                self._cond_q.put(None)
            except Exception:
                pass
        for p in self._procs:
            try:
                p.join(timeout=15.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5.0)
            except Exception:
                pass
        self._procs.clear()
        self._started = False

    def __enter__(self) -> "DisaggregatedDualGPUPipeline":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "DisaggregatedBatchSummary",
    "DisaggregatedDualGPUPipeline",
    "DisaggregatedSceneJob",
    "DisaggregatedSceneOutcome",
    "DisaggregatedStageConfig",
]
