"""Intra-GPU SharedWeightInferencePool using multi-CUDA-stream concurrent execution."""

from __future__ import annotations

from contextlib import nullcontext
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Iterable

import torch

from ..backends.base import SharedWeightWorkerPool
from ..backends.runtime import get_device_runtime


def _record_tree_stream(obj: Any, stream: Any) -> None:
    """Recursively notify CUDA caching allocator that ``stream`` consumes tensors in ``obj``."""
    if torch.is_tensor(obj):
        if obj.is_cuda:
            obj.record_stream(stream)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _record_tree_stream(item, stream)
    elif isinstance(obj, dict):
        for item in obj.values():
            _record_tree_stream(item, stream)


class SharedWeightInferencePool:
    """Serve multiple concurrent requests against one read-only resident model on dedicated accelerator streams."""

    def __init__(
        self,
        model: Any,
        *,
        max_workers: int = 2,
        device: str | torch.device | None = None,
        capacity_spec: SharedWeightWorkerPool | None = None,
    ) -> None:
        self.model = model
        self.runtime = get_device_runtime(device if device is not None else "auto")
        self.device = self.runtime.normalize_device(device)
        self.is_cuda = self.device.type == "cuda"
        cap = capacity_spec.max_concurrent_workers if capacity_spec is not None else int(max_workers)
        self.max_workers = max(1, min(int(max_workers), int(cap)))

        self._streams: list[Any]
        if self.is_cuda:
            with self.runtime.device_context(self.device):
                self._streams = [self.runtime.create_stream(self.device) for _ in range(self.max_workers)]
        else:
            self._streams = [None] * self.max_workers
        self._slot_q: queue.Queue[int] = queue.Queue()
        for idx in range(self.max_workers):
            self._slot_q.put(idx)

        self._pool = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="orbit-sw-pool")
        self._lock = threading.Lock()
        self._completed = 0
        self._isolated_lora_requests = 0
        self._total_worker_ms = 0.0
        self._peak_alloc_bytes = 0
        self._closed = False

    @property
    def stats(self) -> dict[str, Any]:
        with self._lock:
            avg_ms = (self._total_worker_ms / self._completed) if self._completed > 0 else 0.0
            return {
                "max_workers": self.max_workers,
                "device": str(self.device),
                "completed_requests": self._completed,
                "isolated_lora_requests": self._isolated_lora_requests,
                "avg_worker_ms": round(avg_ms, 3),
                "peak_allocated_mib": round(self._peak_alloc_bytes / (1024.0**2), 2),
            }

    def submit(
        self,
        fn: Callable[..., Any],
        *args: Any,
        lora_context: Any = None,
        ready_event: Any = None,
        **kwargs: Any,
    ) -> Future[Any]:
        if self._closed:
            raise RuntimeError("SharedWeightInferencePool has been closed")

        prep_event = ready_event
        if self.is_cuda and prep_event is None:
            with self.runtime.device_context(self.device):
                caller_stream = self.runtime.current_stream(self.device)
                if caller_stream is not None:
                    evt = self.runtime.create_event()
                    if evt is not None:
                        evt.record(caller_stream)
                        prep_event = evt

        def _task() -> Any:
            slot = self._slot_q.get()
            t0 = time.perf_counter()
            try:
                stream = self._streams[slot]
                lora_cm = lora_context if lora_context is not None else nullcontext()
                if self.is_cuda and stream is not None:
                    with self.runtime.device_context(self.device):
                        if prep_event is not None:
                            stream.wait_event(prep_event)
                        _record_tree_stream(args, stream)
                        _record_tree_stream(kwargs, stream)
                        if lora_context is not None:
                            _record_tree_stream(getattr(lora_context, "_entries", None), stream)
                        try:
                            with self.runtime.stream_context(stream):
                                with torch.inference_mode():
                                    with lora_cm:
                                        res = fn(self.model, *args, **kwargs)
                        finally:
                            stream.synchronize()
                        alloc = self.runtime.max_memory_allocated(self.device)
                else:
                    with torch.inference_mode():
                        with lora_cm:
                            res = fn(self.model, *args, **kwargs)
                    alloc = 0
                dt_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._completed += 1
                    if lora_context is not None:
                        self._isolated_lora_requests += 1
                    self._total_worker_ms += dt_ms
                    self._peak_alloc_bytes = max(self._peak_alloc_bytes, alloc)
                return res
            finally:
                self._slot_q.put(slot)

        return self._pool.submit(_task)

    def map_concurrent(self, fn: Callable[[Any, Any], Any], payloads: Iterable[Any]) -> list[Any]:
        futures = [self.submit(fn, payload) for payload in payloads]
        return [f.result() for f in futures]

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._pool.shutdown(wait=True)
            self._streams.clear()

    def __enter__(self) -> "SharedWeightInferencePool":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
