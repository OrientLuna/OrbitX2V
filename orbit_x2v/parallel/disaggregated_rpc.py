"""Lightweight HTTP + safetensors binary RPC for LAN disaggregated UMA <-> GPU serving."""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import urlparse

import torch
from safetensors.torch import load as st_load_bytes
from safetensors.torch import save as st_save_bytes


def pack_tensor_bundle(
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str] | None = None,
) -> bytes:
    """Serialize a dict of tensors into contiguous safetensors wire bytes (zero temp files)."""
    cpu_dict = {str(k): v.detach().cpu().contiguous() for k, v in tensors.items()}
    meta = {str(k): str(v) for k, v in (metadata or {}).items()} or None
    return st_save_bytes(cpu_dict, metadata=meta)


def unpack_tensor_bundle(blob: bytes) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Deserialize safetensors wire bytes into ``(tensors, metadata)``."""
    if len(blob) < 8:
        raise ValueError(f"Corrupt safetensors wire payload ({len(blob)} bytes)")
    hdr_len = struct.unpack("<Q", blob[:8])[0]
    if hdr_len == 0 or hdr_len > len(blob) - 8:
        raise ValueError(f"Corrupt safetensors header length ({hdr_len} bytes for {len(blob)}-byte payload)")
    try:
        header = json.loads(blob[8 : 8 + hdr_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupt safetensors JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("Corrupt safetensors header: expected JSON object")
    raw_meta = header.get("__metadata__", {}) or {}
    if not isinstance(raw_meta, dict):
        raise ValueError("Corrupt safetensors header: __metadata__ must be an object")
    metadata = {str(k): str(v) for k, v in raw_meta.items()}
    has_tensors = any(k != "__metadata__" for k in header)
    try:
        tensors = st_load_bytes(blob) if has_tensors else {}
    except Exception as exc:
        raise ValueError(f"Corrupt safetensors wire payload: {exc}") from exc
    return tensors, metadata


StageHandler = Callable[[dict[str, torch.Tensor], dict[str, str]], tuple[dict[str, torch.Tensor], dict[str, str] | None] | dict[str, torch.Tensor]]


class StageRPCServer:
    """Multi-threaded HTTP tensor-bundle RPC server exposing ``POST /stage/{name}``."""

    def __init__(
        self,
        handlers: dict[str, StageHandler],
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        max_payload_bytes: int = 2 * (1024**3),
        max_inflight: int = 4,
        request_timeout_s: float = 30.0,
        max_buffered_bytes: int | None = None,
    ) -> None:
        self.handlers = dict(handlers)
        self.max_payload_bytes = max(1, int(max_payload_bytes))
        self.max_inflight = max(1, int(max_inflight))
        self.request_timeout_s = max(0.05, float(request_timeout_s))
        self._max_buffered_bytes_override = (
            max(1, int(max_buffered_bytes)) if max_buffered_bytes is not None else None
        )
        self._inflight_sem = threading.Semaphore(self.max_inflight)
        self._buf_lock = threading.Lock()
        self._buffered_bytes = 0
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self) -> None:
                super().setup()
                self.connection.settimeout(parent.request_timeout_s)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if code >= 400:
                    self.close_connection = True
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

            def do_GET(self) -> None:  # noqa: N802
                if urlparse(self.path).path == "/health":
                    self._send_json(200, {"ok": True, "stages": sorted(parent.handlers.keys())})
                else:
                    self._send_json(404, {"ok": False, "error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if not path.startswith("/stage/"):
                    self._send_json(404, {"ok": False, "error": "unknown_route"})
                    return
                stage_name = path[len("/stage/") :]
                fn = parent.handlers.get(stage_name)
                if fn is None:
                    self._send_json(404, {"ok": False, "error": f"unknown_stage:{stage_name}"})
                    return

                try:
                    content_len = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(400, {"ok": False, "error": "invalid_content_length"})
                    return
                if content_len <= 0:
                    self._send_json(400, {"ok": False, "error": "empty_or_negative_content_length"})
                    return
                if content_len > parent.max_payload_bytes:
                    self._send_json(
                        413,
                        {
                            "ok": False,
                            "error": "payload_too_large",
                            "content_length": content_len,
                            "max_payload_bytes": parent.max_payload_bytes,
                            "max_buffered_bytes": parent.max_buffered_bytes,
                        },
                    )
                    return
                min_needed = content_len * 2 if content_len > 8192 else content_len
                if min_needed > parent.max_buffered_bytes:
                    self._send_json(
                        413,
                        {
                            "ok": False,
                            "error": "payload_too_large",
                            "content_length": content_len,
                            "max_payload_bytes": parent.max_payload_bytes,
                            "max_buffered_bytes": parent.max_buffered_bytes,
                        },
                    )
                    return

                reserved = 0
                chunks: list[bytes] = []
                read_fn = getattr(self.rfile, "read1", self.rfile.read)
                try:
                    remaining = content_len
                    read_deadline = time.monotonic() + parent.request_timeout_s
                    try:
                        while remaining > 0:
                            rem_t = read_deadline - time.monotonic()
                            if rem_t <= 0:
                                self._send_json(408, {"ok": False, "error": "request_timeout"})
                                return
                            self.connection.settimeout(max(0.01, rem_t))
                            step = min(65536, remaining)
                            if not parent._try_reserve_buffer(step):
                                self._send_json(503, {"ok": False, "error": "server_busy"})
                                return
                            reserved += step
                            try:
                                chunk = read_fn(step)
                            except (TimeoutError, socket.timeout):
                                self._send_json(408, {"ok": False, "error": "request_timeout"})
                                return
                            except OSError:
                                self.close_connection = True
                                return
                            unused = step - len(chunk)
                            if unused > 0:
                                parent._release_buffer(unused)
                                reserved -= unused
                            if time.monotonic() > read_deadline:
                                self._send_json(408, {"ok": False, "error": "request_timeout"})
                                return
                            if not chunk:
                                self._send_json(400, {"ok": False, "error": "truncated_request_body"})
                                return
                            remaining -= len(chunk)
                            chunks.append(chunk)
                            chunk = b""
                    finally:
                        chunk = b""
                        try:
                            self.connection.settimeout(parent.request_timeout_s)
                        except OSError:
                            pass
                    if len(chunks) == 1:
                        req_bytes = chunks.pop()
                    else:
                        if not parent._try_reserve_buffer(content_len):
                            self._send_json(503, {"ok": False, "error": "server_busy"})
                            return
                        try:
                            req_bytes = b"".join(chunks)
                            chunks.clear()
                            chunk = b""
                        finally:
                            parent._release_buffer(content_len)
                    try:
                        tensors, meta = unpack_tensor_bundle(req_bytes)
                    except ValueError as exc:
                        self._send_json(400, {"ok": False, "error": str(exc)})
                        return
                    finally:
                        req_bytes = b""
                    with parent._inflight_sem:
                        t0 = time.perf_counter()
                        try:
                            result = fn(tensors, meta)
                            if isinstance(result, tuple):
                                out_tensors, out_meta = result
                            else:
                                out_tensors, out_meta = result, None
                            resp_bytes = pack_tensor_bundle(out_tensors, out_meta)
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                        except Exception as exc:
                            self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                            return
                    del tensors
                finally:
                    if reserved > 0:
                        parent._release_buffer(reserved)
                        reserved = 0

                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.send_header("X-Stage-Elapsed-Ms", f"{dt_ms:.3f}")
                self.end_headers()
                self.wfile.write(resp_bytes)

        self._httpd = ThreadingHTTPServer((host, int(port)), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def max_buffered_bytes(self) -> int:
        if self._max_buffered_bytes_override is not None:
            return self._max_buffered_bytes_override
        max_p = max(1, int(self.max_payload_bytes))
        floor = 2 * max_p if max_p > 8192 else max_p
        return max(1, max(max_p * max(1, int(self.max_inflight)), floor))

    def _try_reserve_buffer(self, nbytes: int) -> bool:
        if nbytes <= 0:
            return True
        with self._buf_lock:
            if self._buffered_bytes + nbytes > self.max_buffered_bytes:
                return False
            self._buffered_bytes += nbytes
            return True

    def _release_buffer(self, nbytes: int) -> None:
        if nbytes <= 0:
            return
        with self._buf_lock:
            self._buffered_bytes = max(0, self._buffered_bytes - nbytes)

    @property
    def host(self) -> str:
        return str(self._httpd.server_address[0])

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3.0)

    def __enter__(self) -> "StageRPCServer":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class StageRPCClient:
    """HTTP client calling remote ``StageRPCServer`` stages with payload/bandwidth telemetry."""

    def __init__(self, base_url: str, *, timeout_s: float = 60.0, bypass_proxy: bool = True) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.bypass_proxy = bool(bypass_proxy)
        self._opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if self.bypass_proxy
            else urllib.request.build_opener()
        )

    def health(self, timeout_s: float | None = None) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/health", method="GET")
        with self._opener.open(req, timeout=timeout_s or self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def call_stage(
        self,
        stage_name: str,
        tensors: dict[str, torch.Tensor],
        *,
        metadata: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        payload = pack_tensor_bundle(tensors, metadata)
        t0 = time.perf_counter()
        req = urllib.request.Request(
            f"{self.base_url}/stage/{stage_name}",
            data=payload,
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(payload))},
            method="POST",
        )
        with self._opener.open(req, timeout=timeout_s or self.timeout_s) as resp:
            resp_bytes = resp.read()
            server_ms = float(resp.headers.get("X-Stage-Elapsed-Ms", "0.0"))
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        out_tensors, out_meta = unpack_tensor_bundle(resp_bytes)
        total_mb = (len(payload) + len(resp_bytes)) / (1024.0**2)
        bw_mb_s = total_mb / max(1e-6, rtt_ms / 1000.0)
        stats = {
            "stage": stage_name,
            "tx_bytes": len(payload),
            "rx_bytes": len(resp_bytes),
            "rtt_ms": round(rtt_ms, 3),
            "server_ms": round(server_ms, 3),
            "throughput_mb_s": round(bw_mb_s, 2),
            "metadata": out_meta,
        }
        return out_tensors, stats
