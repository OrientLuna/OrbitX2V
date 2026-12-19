"""Cross-platform isolated WorkerSupervisor for OrbitX2V v0.8+ (no torch import in parent)."""

from __future__ import annotations

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import uuid

from ..backends.torch_runtime import read_host_mem_available_bytes
from ..core.contracts import JobResult, JobSpec, JobStatus, MemoryAdmissionError
from .admission import GIB, check_job_admission, sample_process_tree_rss_mib
from .protocol import EventLog, atomic_write_json, build_resolved_record

_IS_POSIX_PG = hasattr(os, "killpg")
_SUPERVISOR_PROTECTED_ENV = frozenset(
    {
        "ORBIT_CANCEL_FILE",
        "ORBIT_JOB_DIR",
        "ORBIT_EXEC_ID",
        "ORBIT_RESULT_PATH",
        "ORBIT_ISOLATED_WORKER",
        "ORBIT_ORIGIN_MONOTONIC",
        "CUDA_VISIBLE_DEVICES",
    }
)


def _acquire_file_lock(fh: Any, *, nonblocking: bool = False) -> None:
    """Acquire an exclusive advisory lock on ``fh`` across POSIX and Windows."""
    if fcntl is not None:
        flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0)
        fcntl.flock(fh.fileno(), flags)
        return
    if os.name == "nt":
        import msvcrt

        fh.seek(0)
        mode = msvcrt.LK_NBLCK if nonblocking else msvcrt.LK_LOCK
        if nonblocking:
            try:
                msvcrt.locking(fh.fileno(), mode, 1)
            except OSError as exc:
                raise BlockingIOError(str(exc)) from exc
        else:
            # msvcrt.LK_LOCK retries ~10s before raising OSError; loop until acquired.
            while True:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    return
                except OSError:
                    time.sleep(0.05)


def _release_file_lock(fh: Any) -> None:
    """Release an exclusive advisory lock on ``fh`` across POSIX and Windows."""
    if fcntl is not None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return
    if os.name == "nt":
        import msvcrt

        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass


def _kill_process_group(pgid: int, sig: int) -> None:
    """Send signal to a POSIX process group or terminate/kill a Windows process tree."""
    if _IS_POSIX_PG:
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        return
    try:
        import psutil

        proc = psutil.Process(int(pgid))
        targets = [*proc.children(recursive=True), proc]
        is_force = sig != signal.SIGTERM
        for p in targets:
            try:
                if is_force:
                    p.kill()
                else:
                    p.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except Exception:
        try:
            os.kill(int(pgid), sig)
        except OSError:
            pass


def _pgid_alive(pgid: int) -> bool:
    if _IS_POSIX_PG:
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    try:
        import psutil

        if not psutil.pid_exists(int(pgid)):
            return False
        p = psutil.Process(int(pgid))
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except Exception:
        return False


def _hard_kill_sig() -> int:
    return int(getattr(signal, "SIGKILL", signal.SIGTERM))


def _reject_symlink(path: Path, label: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to follow symlink for {label}: {path}")


def _write_text_nofollow(path: Path, content: str) -> None:
    _reject_symlink(path, path.name)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(content)


def _read_tail_bounded(path: Path, max_bytes: int = 4096, *, keep_chars: int = 400) -> str:
    """Read at most the trailing ``max_bytes`` from ``path`` without loading large logs."""
    if not path.is_file() or path.is_symlink():
        return ""
    try:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            data = fh.read(max_bytes)
        return data.decode("utf-8", errors="ignore")[-keep_chars:]
    except OSError:
        return ""


def _resolve_device_binding(
    device_str: str,
    device_env_uuid: str | None,
) -> tuple[str, int, str | None]:
    """Return ``(lock_key, logical_idx_for_check, cuda_visible_devices_value)``."""
    ds = str(device_str).strip()
    if ds == "cpu":
        return "cpu", 0, ""
    dev_idx = 0
    if ds.startswith("cuda:"):
        try:
            dev_idx = int(ds.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError(f"Invalid CUDA device specifier: {ds!r}") from exc
        if dev_idx < 0:
            raise ValueError(f"Invalid CUDA device index: {dev_idx}")
    if device_env_uuid:
        u = str(device_env_uuid).strip()
        key = f"cuda:{u}" if u.isdigit() else u
        return key, 0, u
    existing_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if existing_cvd:
        tokens = [t.strip() for t in existing_cvd.split(",") if t.strip()]
        if dev_idx >= len(tokens):
            raise ValueError(
                f"Requested device {ds!r} is out of range for CUDA_VISIBLE_DEVICES={existing_cvd!r}"
            )
        tok = tokens[dev_idx]
        key = f"cuda:{tok}" if tok.isdigit() else tok
        return key, dev_idx, tok
    return f"cuda:{dev_idx}", dev_idx, str(dev_idx)


def _enforce_exit_code_invariant(status: str, rc: int) -> int:
    if status == JobStatus.SUCCEEDED.value:
        return 0
    if rc != 0:
        return rc
    if status == JobStatus.CANCELLED.value:
        return 130
    if status == JobStatus.OOM.value:
        return 137
    return 1


def _load_worker_result(path: Path, expected_job_id: str) -> dict[str, Any] | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    if str(raw.get("job_id") or "") != expected_job_id:
        return None
    return raw


class WorkerSupervisor:
    """Spawns a fresh interpreter per job, monitors RAM/cancel, and enforces clean exit."""

    def __init__(
        self,
        *,
        python_executable: str | None = None,
        sample_interval_s: float = 0.15,
        cancel_grace_s: float = 5.0,
        sigterm_grace_s: float = 5.0,
        emergency_cancel_grace_s: float = 0.25,
        emergency_sigterm_grace_s: float = 0.5,
        lock_dir: str | Path | None = None,
    ) -> None:
        self.python_executable = python_executable or sys.executable
        self.sample_interval_s = max(0.05, float(sample_interval_s))
        self.cancel_grace_s = max(0.1, float(cancel_grace_s))
        self.sigterm_grace_s = max(0.1, float(sigterm_grace_s))
        self.emergency_cancel_grace_s = max(0.05, float(emergency_cancel_grace_s))
        self.emergency_sigterm_grace_s = max(0.05, float(emergency_sigterm_grace_s))
        self.lock_dir = Path(lock_dir) if lock_dir is not None else Path(tempfile.gettempdir())

    def _device_lock_path(self, device: str) -> Path:
        safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in device)
        return self.lock_dir / f"orbit_x2v_gpu_{safe}.lock"

    def run_job(
        self,
        spec: JobSpec,
        *,
        comfyui_dir: str | None = None,
        malloc_trim: bool = False,
        device_env_uuid: str | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> JobResult:
        errors = spec.validate()
        if errors:
            raise ValueError("Invalid JobSpec: " + "; ".join(errors))

        raw_job_dir = Path(spec.output["directory"]).expanduser()
        _reject_symlink(raw_job_dir, "output.directory")
        job_dir = raw_job_dir.resolve()
        job_dir.mkdir(parents=True, exist_ok=True)
        artifacts_dir = job_dir / "artifacts"
        _reject_symlink(artifacts_dir, "artifacts")
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        # Acquire exclusive non-blocking job-directory lock before mutating any file.
        job_lock_path = job_dir / ".orbit_job.lock"
        _reject_symlink(job_lock_path, ".orbit_job.lock")
        job_lock_fd = os.open(
            job_lock_path,
            os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        job_lock_fh = os.fdopen(job_lock_fd, "a+")
        try:
            _acquire_file_lock(job_lock_fh, nonblocking=True)
        except BlockingIOError as exc:
            job_lock_fh.close()
            raise RuntimeError(f"Job directory is already locked by another execution: {job_dir}") from exc

        # Initialize all cleanup state BEFORE entering the outer try/finally block.
        lock_fh = None
        proc: subprocess.Popen[str] | None = None
        pgid: int | None = None
        installed_signals = False
        prev_sigint: Any = None
        prev_sigterm: Any = None
        received_signal: list[int] = []
        stop_evt = threading.Event()
        exec_id = uuid.uuid4().hex[:12]
        origin_mono = time.monotonic()
        job_json_path = job_dir / "job.json"
        resolved_path = job_dir / "resolved.json"
        result_path = job_dir / "result.json"
        exec_result_path = job_dir / f".result.{exec_id}.json"
        metrics_path = job_dir / "metrics.json"
        stderr_path = job_dir / "stderr.log"
        cancel_path = job_dir / "cancel.request"
        events: EventLog | None = None
        hard_kill = _hard_kill_sig()

        try:
            for p in (job_json_path, resolved_path, result_path, metrics_path, stderr_path, cancel_path, job_dir / "events.jsonl"):
                _reject_symlink(p, p.name)

            # Clear stale artifacts from any previous run in this locked directory.
            for stale in (cancel_path, result_path, metrics_path):
                if stale.exists() and not stale.is_symlink():
                    stale.unlink()

            events = EventLog(job_dir / "events.jsonl", origin_monotonic=origin_mono)
            atomic_write_json(job_json_path, spec.to_dict())
            events.emit("queued", job_id=spec.job_id, exec_id=exec_id, status=JobStatus.QUEUED.value)

            device_str = str(spec.execution.get("device", "cuda:0"))
            lock_key, dev_idx, cvd_val = _resolve_device_binding(device_str, device_env_uuid)
            skip_admission = spec.execution.get("skip_admission") is True

            # Pre-flight host admission (parent stays torch-free; full VRAM/UMA runs inside worker).
            if not skip_admission:
                adm = check_job_admission(spec, device_index=dev_idx, require_cuda_snapshot=False)
                events.emit("admission", phase="parent_preflight", **adm.to_dict())
                if not adm.ok:
                    err_res = JobResult(
                        job_id=spec.job_id,
                        status=JobStatus.OOM.value,
                        exit_code=2,
                        metrics={"exec_id": exec_id, "admission_phase": "parent_preflight"},
                        error=adm.reason,
                    )
                    atomic_write_json(result_path, err_res.to_dict())
                    raise MemoryAdmissionError(adm.reason)

            # Optional exclusive per-device lock
            use_lock = bool(spec.execution.get("use_device_lock", True)) and device_str != "cpu"
            if use_lock:
                self.lock_dir.mkdir(parents=True, exist_ok=True)
                lock_path = self._device_lock_path(lock_key)
                _reject_symlink(lock_path, lock_path.name)
                lock_fd = os.open(
                    lock_path,
                    os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                )
                lock_fh = os.fdopen(lock_fd, "a+")
                _acquire_file_lock(lock_fh, nonblocking=False)
                events.emit("lock_acquired", lock_path=str(lock_path), device_key=lock_key)

            # Re-check host admission after waiting on device lock.
            if not skip_admission:
                adm2 = check_job_admission(spec, device_index=dev_idx, require_cuda_snapshot=False)
                events.emit("admission", phase="post_lock", **adm2.to_dict())
                if not adm2.ok:
                    err_res = JobResult(
                        job_id=spec.job_id,
                        status=JobStatus.OOM.value,
                        exit_code=2,
                        metrics={"exec_id": exec_id, "admission_phase": "post_lock"},
                        error=adm2.reason,
                    )
                    atomic_write_json(result_path, err_res.to_dict())
                    raise MemoryAdmissionError(adm2.reason)

            pre_mem_b = read_host_mem_available_bytes()
            pre_mem_gib = round(pre_mem_b / GIB, 3) if pre_mem_b is not None else None

            worker_env = os.environ.copy()
            # Apply caller extra_env first so supervisor-managed keys cannot be clobbered.
            if extra_env:
                for k, v in extra_env.items():
                    ks = str(k)
                    if ks not in _SUPERVISOR_PROTECTED_ENV:
                        worker_env[ks] = str(v)
            worker_env["ORBIT_CANCEL_FILE"] = str(cancel_path)
            worker_env["ORBIT_JOB_DIR"] = str(job_dir)
            worker_env["ORBIT_EXEC_ID"] = exec_id
            worker_env["ORBIT_RESULT_PATH"] = str(exec_result_path)
            worker_env["ORBIT_ISOLATED_WORKER"] = "1"
            worker_env["ORBIT_ORIGIN_MONOTONIC"] = f"{origin_mono:.6f}"
            if cvd_val is not None:
                worker_env["CUDA_VISIBLE_DEVICES"] = cvd_val
            if comfyui_dir:
                worker_env["ORBIT_COMFYUI_DIR"] = str(comfyui_dir)
            if malloc_trim:
                worker_env["ORBIT_MALLOC_TRIM"] = "1"
            # Match nvidia-smi PCI bus order when numeric CUDA indices are pinned.
            if (
                device_str.startswith("cuda:")
                and cvd_val is not None
                and cvd_val.isdigit()
                and not worker_env.get("CUDA_DEVICE_ORDER")
            ):
                worker_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

            atomic_write_json(
                resolved_path,
                build_resolved_record(
                    spec.to_dict(),
                    extra={
                        "exec_id": exec_id,
                        "device_lock_key": lock_key,
                        "cuda_visible_devices": cvd_val,
                        "cuda_device_order": worker_env.get("CUDA_DEVICE_ORDER"),
                        "comfyui_dir": comfyui_dir,
                        "malloc_trim": bool(malloc_trim),
                        "pre_host_mem_avail_gib": pre_mem_gib,
                    },
                ),
            )

            cmd = [
                self.python_executable,
                "-u",
                "-m",
                "orbit_x2v.worker.entrypoint",
                "--job",
                str(job_json_path),
            ]

            peak_tree_rss_mib = 0.0
            min_mem_avail_gib = pre_mem_gib
            cancel_seen_at: float | None = None
            sigterm_sent_at: float | None = None
            sigkill_sent = False
            emergency_cancelled = False
            emergency_thresh_gib = spec.execution.get("emergency_host_min_gib", None)

            if threading.current_thread() is threading.main_thread():
                def _on_termination_signal(signum: int, _frame: Any) -> None:
                    received_signal.append(signum)
                    stop_evt.set()

                prev_sigint = signal.getsignal(signal.SIGINT)
                prev_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGINT, _on_termination_signal)
                if hasattr(signal, "SIGTERM"):
                    signal.signal(signal.SIGTERM, _on_termination_signal)
                installed_signals = True

            events.emit("spawn", cmd=cmd, exec_id=exec_id)
            err_fd = os.open(
                stderr_path,
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            err_fh = os.fdopen(err_fd, "w", encoding="utf-8")
            popen_kwargs: dict[str, Any] = {
                "stdout": subprocess.PIPE,
                "stderr": err_fh,
                "text": True,
                "errors": "replace",
                "env": worker_env,
            }
            if _IS_POSIX_PG:
                popen_kwargs["start_new_session"] = True
            else:
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

            with err_fh:
                proc = subprocess.Popen(cmd, **popen_kwargs)
                pgid = proc.pid

                def _drain_stdout() -> None:
                    assert proc is not None and proc.stdout is not None
                    while True:
                        try:
                            chunk = proc.stdout.readline(4096)
                        except Exception:
                            break
                        if not chunk:
                            break
                        line_s = chunk.strip()
                        if line_s:
                            try:
                                events.emit("worker_stdout", line=line_s[:500])
                            except Exception:
                                pass

                t_out = threading.Thread(target=_drain_stdout, daemon=True)
                t_out.start()

                while proc.poll() is None:
                    rss_mib, avail_gib = sample_process_tree_rss_mib(proc.pid)
                    if rss_mib > peak_tree_rss_mib:
                        peak_tree_rss_mib = rss_mib
                    if avail_gib is not None and (min_mem_avail_gib is None or avail_gib < min_mem_avail_gib):
                        min_mem_avail_gib = avail_gib

                    # Parent SIGINT/SIGTERM forwarder -> immediate cancel.request + SIGTERM -> SIGKILL
                    if received_signal:
                        now = time.monotonic()
                        sig_num = received_signal[0]
                        sig_name = "SIGINT" if sig_num == signal.SIGINT else "SIGTERM"
                        if cancel_seen_at is None:
                            cancel_seen_at = now
                            try:
                                _write_text_nofollow(cancel_path, f"signal_cancel:{sig_name}\n")
                            except OSError:
                                pass
                            events.emit("cancelling", reason=f"signal:{sig_name}")
                        if sigterm_sent_at is None:
                            sigterm_sent_at = now
                            events.emit("sigterm_pgid", pgid=pgid, reason=f"signal:{sig_name}")
                            _kill_process_group(pgid, signal.SIGTERM)
                        elif not sigkill_sent and (
                            len(received_signal) >= 2
                            or (now - sigterm_sent_at) >= min(self.sigterm_grace_s, 3.0)
                        ):
                            sigkill_sent = True
                            events.emit("sigkill_pgid", pgid=pgid, reason=f"signal_escalation:{sig_name}")
                            _kill_process_group(pgid, hard_kill)
                        # Use time.sleep (not stop_evt.wait) so permanently-set stop_evt never busy-spins.
                        time.sleep(min(self.sample_interval_s, 0.1))
                        continue

                    # Emergency host low-RAM guard (0-Swap fast-kill path)
                    if (
                        emergency_thresh_gib is not None
                        and avail_gib is not None
                        and avail_gib < float(emergency_thresh_gib)
                        and not emergency_cancelled
                    ):
                        emergency_cancelled = True
                        _write_text_nofollow(cancel_path, "emergency_low_host_ram\n")
                        events.emit("emergency_cancel", avail_gib=avail_gib, thresh_gib=float(emergency_thresh_gib))

                    # Cooperative cancel -> SIGTERM pgid -> SIGKILL pgid escalation
                    if cancel_path.is_file() and not cancel_path.is_symlink():
                        now = time.monotonic()
                        c_grace = self.emergency_cancel_grace_s if emergency_cancelled else self.cancel_grace_s
                        t_grace = self.emergency_sigterm_grace_s if emergency_cancelled else self.sigterm_grace_s
                        if cancel_seen_at is None:
                            cancel_seen_at = now
                            events.emit("cancelling", reason="emergency_low_host_ram" if emergency_cancelled else "cancel.request")
                        elif (now - cancel_seen_at) >= c_grace and sigterm_sent_at is None:
                            sigterm_sent_at = now
                            events.emit("sigterm_pgid", pgid=pgid)
                            _kill_process_group(pgid, signal.SIGTERM)
                        elif sigterm_sent_at is not None and (now - sigterm_sent_at) >= t_grace and not sigkill_sent:
                            sigkill_sent = True
                            events.emit("sigkill_pgid", pgid=pgid)
                            _kill_process_group(pgid, hard_kill)

                    stop_evt.wait(self.sample_interval_s)

                rc = proc.wait()
                # Clean up any surviving descendants after leader exit before releasing locks.
                if _pgid_alive(pgid):
                    events.emit("pgid_survivor_cleanup", pgid=pgid)
                    if sigterm_sent_at is None:
                        sigterm_sent_at = time.monotonic()
                        _kill_process_group(pgid, signal.SIGTERM)
                    t_grace = self.emergency_sigterm_grace_s if emergency_cancelled else self.sigterm_grace_s
                    deadline = time.monotonic() + t_grace
                    while _pgid_alive(pgid) and time.monotonic() < deadline:
                        time.sleep(0.05)
                    if _pgid_alive(pgid):
                        events.emit("sigkill_pgid", pgid=pgid, reason="post_leader_exit")
                        _kill_process_group(pgid, hard_kill)
                        kill_deadline = time.monotonic() + 2.0
                        while _pgid_alive(pgid) and time.monotonic() < kill_deadline:
                            time.sleep(0.05)

                pgid_still_alive = _pgid_alive(pgid)
                t_out.join(timeout=2.0)
                events.emit("process_exited", returncode=rc, pgid_alive=pgid_still_alive)

            # External memory recovery check after process-group exit
            t_rec0 = time.monotonic()
            post_mem_b = read_host_mem_available_bytes()
            post_mem_gib = round(post_mem_b / GIB, 3) if post_mem_b is not None else None
            if pre_mem_gib is not None and post_mem_gib is not None:
                while post_mem_gib < (pre_mem_gib - 2.0) and (time.monotonic() - t_rec0) < 5.0:
                    time.sleep(0.05)
                    b2 = read_host_mem_available_bytes()
                    post_mem_gib = round(b2 / GIB, 3) if b2 is not None else post_mem_gib
            recovery_s = round(time.monotonic() - t_rec0, 4)
            host_sample_avail = (pre_mem_gib is not None and post_mem_gib is not None)
            recovered = bool(host_sample_avail and post_mem_gib >= (pre_mem_gib - 2.0) and not pgid_still_alive)
            events.emit(
                "memory_recovered",
                pre_host_mem_avail_gib=pre_mem_gib,
                post_host_mem_avail_gib=post_mem_gib,
                host_sample_available=host_sample_avail,
                recovered=recovered,
                pgid_alive=pgid_still_alive,
                recovery_poll_s=recovery_s,
            )

            metrics = {
                "job_id": spec.job_id,
                "exec_id": exec_id,
                "returncode": rc,
                "subprocess_rc": rc,
                "total_wall_s": round(time.monotonic() - origin_mono, 4),
                "peak_tree_rss_mib": round(peak_tree_rss_mib, 2),
                "pre_host_mem_avail_gib": pre_mem_gib,
                "min_host_mem_avail_gib": min_mem_avail_gib,
                "post_host_mem_avail_gib": post_mem_gib,
                "host_sample_available": host_sample_avail,
                "recovered": recovered,
                "pgid_alive": pgid_still_alive,
                "recovery_poll_s": recovery_s,
                "cancelled": cancel_seen_at is not None,
                "emergency_cancelled": emergency_cancelled,
            }
            atomic_write_json(metrics_path, metrics)

            worker_raw = _load_worker_result(exec_result_path, spec.job_id)
            merged_metrics = dict((worker_raw or {}).get("metrics") or {})
            merged_metrics.update(metrics)
            merged_outputs = dict((worker_raw or {}).get("outputs") or {})
            worker_error = str((worker_raw or {}).get("error") or "")
            worker_status = str((worker_raw or {}).get("status") or "")

            if worker_raw is not None and rc == 0 and not emergency_cancelled and cancel_seen_at is None:
                status = worker_status or JobStatus.SUCCEEDED.value
                err = worker_error
            elif cancel_seen_at is not None:
                status = JobStatus.OOM.value if emergency_cancelled else JobStatus.CANCELLED.value
                reason = "emergency_low_host_ram" if emergency_cancelled else "cancelled_by_request"
                err = f"{reason}; {worker_error}" if worker_error else reason
            elif rc in (-9, 137):
                status = JobStatus.OOM.value
                base_err = f"worker_killed_sigkill_or_oom_unknown_cause (rc={rc})"
                err = f"{base_err}; {worker_error}" if worker_error else base_err
            elif worker_raw is not None:
                valid_non_ok = {JobStatus.FAILED.value, JobStatus.OOM.value, JobStatus.CANCELLED.value}
                status = worker_status if worker_status in valid_non_ok else JobStatus.FAILED.value
                err = worker_error or f"worker_failed (rc={rc})"
            else:
                status = JobStatus.FAILED.value
                tail = _read_tail_bounded(stderr_path, max_bytes=4096, keep_chars=400)
                err = f"worker_failed_without_result (rc={rc})" + (f": {tail}" if tail else "")

            final_exit_code = _enforce_exit_code_invariant(status, rc)
            if received_signal and not emergency_cancelled:
                status = JobStatus.CANCELLED.value
                final_exit_code = 130 if received_signal[0] == signal.SIGINT else 143
            res = JobResult(
                job_id=spec.job_id,
                status=status,
                exit_code=final_exit_code,
                outputs=merged_outputs,
                metrics=merged_metrics,
                error=err,
            )
            atomic_write_json(result_path, res.to_dict())
            return res
        finally:
            if installed_signals:
                try:
                    signal.signal(signal.SIGINT, prev_sigint)
                    if hasattr(signal, "SIGTERM") and prev_sigterm is not None:
                        signal.signal(signal.SIGTERM, prev_sigterm)
                except Exception:
                    pass
            try:
                if exec_result_path.exists() and not exec_result_path.is_symlink():
                    exec_result_path.unlink()
            except OSError:
                pass
            if pgid is not None and _pgid_alive(pgid):
                _kill_process_group(pgid, hard_kill)
                kill_deadline = time.monotonic() + 2.0
                while _pgid_alive(pgid) and time.monotonic() < kill_deadline:
                    time.sleep(0.05)
            if proc is not None and proc.poll() is None:
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
            if lock_fh is not None:
                try:
                    _release_file_lock(lock_fh)
                finally:
                    lock_fh.close()
                if events is not None:
                    try:
                        events.emit("lock_released")
                    except Exception:
                        pass
            try:
                _release_file_lock(job_lock_fh)
            finally:
                job_lock_fh.close()
