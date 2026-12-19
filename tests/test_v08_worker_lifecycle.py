"""Lifecycle, cancellation, artifact, admission, and zero-CUDA-init tests for v0.8 worker."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest
import torch

from orbit_x2v.core.contracts import JobSpec, JobStatus, MemoryAdmissionError
from orbit_x2v.worker.admission import check_job_admission
from orbit_x2v.worker.artifacts import load_artifact_safetensors, save_artifact_safetensors
from orbit_x2v.worker.supervisor import WorkerSupervisor


def test_job_spec_validation_and_roundtrip(tmp_path: Path):
    spec = JobSpec(
        job_id="test-job-01",
        operation="synthetic_smoke",
        input={"seed": 7},
        execution={"device": "cpu", "isolation": "job"},
        output={"directory": str(tmp_path / "job01")},
    )
    assert spec.validate() == []
    p = tmp_path / "job.json"
    p.write_text(spec.to_json(), encoding="utf-8")
    loaded = JobSpec.load_json(p)
    assert loaded.to_dict() == spec.to_dict()

    bad = JobSpec(job_id="../escape", operation="generate", output={"directory": ""})
    errs = bad.validate()
    assert any("unsafe path" in e for e in errs)
    assert any("model.family" in e for e in errs)
    assert any("output.directory" in e for e in errs)


def test_artifact_safetensors_roundtrip_and_cuda_rejection(tmp_path: Path):
    t = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    manifest = save_artifact_safetensors(tmp_path, "encode", {"cond": t}, model_id="unit", layout="BTD")
    assert manifest.tensor_keys == ["cond"]
    loaded, m2 = load_artifact_safetensors(tmp_path, "encode")
    assert m2.shapes == {"cond": [1, 3, 8]}
    assert torch.equal(loaded["cond"], t)

    with pytest.raises(TypeError):
        save_artifact_safetensors(tmp_path, "bad", {"obj": {"not": "tensor"}})


def test_admission_checks_discrete_and_uma(tmp_path: Path):
    spec = JobSpec(
        job_id="adm-01",
        operation="generate",
        model={"family": "minimini-h3", "checkpoint": "/fake.safetensors"},
        execution={"estimated_host_peak_gib": 20.0, "estimated_vram_peak_gib": 14.0, "host_margin_gib": 4.0, "vram_margin_gib": 2.0},
        output={"directory": str(tmp_path)},
    )
    d_ok = check_job_admission(spec, host_avail_bytes_override=28 * (1024**3), vram_free_bytes_override=20 * (1024**3), is_uma_override=False)
    assert d_ok.ok is True
    d_fail_ram = check_job_admission(spec, host_avail_bytes_override=10 * (1024**3), vram_free_bytes_override=20 * (1024**3), is_uma_override=False)
    assert d_fail_ram.ok is False and "MemAvailable" in d_fail_ram.reason
    # UMA unified pool must NOT add host+vram together
    d_fail_uma = check_job_admission(spec, host_avail_bytes_override=20 * (1024**3), vram_free_bytes_override=20 * (1024**3), is_uma_override=True)
    assert d_fail_uma.ok is False and "UMA unified pool" in d_fail_uma.reason


def test_worker_supervisor_probe_and_synthetic_smoke(tmp_path: Path):
    sup = WorkerSupervisor(sample_interval_s=0.05)

    p_dir = tmp_path / "probe_job"
    res_p = sup.run_job(
        JobSpec(
            job_id="probe-01",
            operation="probe",
            execution={"device": "cpu", "use_device_lock": False},
            output={"directory": str(p_dir)},
        )
    )
    assert res_p.status == JobStatus.SUCCEEDED.value
    assert (p_dir / "events.jsonl").is_file()
    assert (p_dir / "resolved.json").is_file()
    assert (p_dir / "metrics.json").is_file()
    ev_names = [json.loads(ln)["event"] for ln in (p_dir / "events.jsonl").read_text().splitlines()]
    for required in ("queued", "spawn", "python_ready", "torch_imported", "cuda_ready", "output_committed", "process_exited", "memory_recovered"):
        assert required in ev_names

    s_dir = tmp_path / "smoke_job"
    res_s = sup.run_job(
        JobSpec(
            job_id="smoke-01",
            operation="synthetic_smoke",
            input={"seed": 99},
            execution={"device": "cpu", "use_device_lock": False},
            output={"directory": str(s_dir)},
        )
    )
    assert res_s.status == JobStatus.SUCCEEDED.value
    assert res_s.outputs["latent_shape"] == [1, 8, 16]


def test_worker_supervisor_crash_and_cancel_cleanup(tmp_path: Path):
    sup = WorkerSupervisor(sample_interval_s=0.05, cancel_grace_s=0.5, sigterm_grace_s=0.5)

    c_dir = tmp_path / "crash_job"
    res_c = sup.run_job(
        JobSpec(
            job_id="crash-01",
            operation="synthetic_smoke",
            input={"force_crash": True},
            execution={"device": "cpu", "use_device_lock": False},
            output={"directory": str(c_dir)},
        )
    )
    assert res_c.status == JobStatus.FAILED.value
    assert res_c.exit_code != 0
    assert "RuntimeError: injected_worker_crash" in res_c.error

    k_dir = tmp_path / "cancel_job"

    def _trigger_cancel():
        for _ in range(50):
            if (k_dir / "events.jsonl").is_file():
                k_dir.mkdir(parents=True, exist_ok=True)
                (k_dir / "cancel.request").write_text("user_cancel\n", encoding="utf-8")
                return
            time.sleep(0.05)

    t = threading.Thread(target=_trigger_cancel, daemon=True)
    t.start()
    res_k = sup.run_job(
        JobSpec(
            job_id="cancel-01",
            operation="synthetic_smoke",
            input={"sleep_s": 5.0},
            execution={"device": "cpu", "use_device_lock": False},
            output={"directory": str(k_dir)},
        )
    )
    t.join(timeout=2.0)
    assert res_k.status == JobStatus.CANCELLED.value


def test_cli_parent_validate_does_not_import_torch(tmp_path: Path):
    job_p = tmp_path / "job.json"
    job_p.write_text(
        JobSpec(
            job_id="cli-val-01",
            operation="probe",
            execution={"device": "cpu"},
            output={"directory": str(tmp_path / "out")},
        ).to_json(),
        encoding="utf-8",
    )
    code = (
        "import sys; sys.argv=['orbit-x2v', 'validate', "
        + repr(str(job_p))
        + "]; import orbit_x2v.cli as c; c.main(); "
        "assert 'torch' not in sys.modules, 'CLI validate must not import torch!'"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert p.returncode == 0, f"stdout={p.stdout}\nstderr={p.stderr}"


def test_path_traversal_and_dtype_mismatch_rejection(tmp_path: Path):
    bad_out = JobSpec(
        job_id="bad-out-01",
        operation="probe",
        output={"directory": str(tmp_path), "filename": "../escape.mp4"},
    )
    errs = bad_out.validate()
    assert any("output.filename" in e for e in errs)

    t = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
    with pytest.raises(ValueError, match="Unsafe artifact stage"):
        save_artifact_safetensors(tmp_path, "../evil", {"x": t})
    with pytest.raises(ValueError, match="Unsafe artifact filename"):
        save_artifact_safetensors(tmp_path, "ok", {"x": t}, filename="../evil.safetensors")

    save_artifact_safetensors(tmp_path, "dtypechk", {"x": t})
    mpath = tmp_path / "dtypechk.manifest.json"
    mdata = json.loads(mpath.read_text(encoding="utf-8"))
    mdata["dtypes"]["x"] = "torch.float16"
    mpath.write_text(json.dumps(mdata), encoding="utf-8")
    with pytest.raises(ValueError, match="dtype mismatch"):
        load_artifact_safetensors(tmp_path, "dtypechk")

    mdata["artifact_file"] = "../escape.safetensors"
    mpath.write_text(json.dumps(mdata), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe manifest.artifact_file"):
        load_artifact_safetensors(tmp_path, "dtypechk")


def test_run_generate_extracts_dense_result_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace
    from orbit_x2v.backends.torch_runtime import TorchRuntime
    from orbit_x2v.comfy_bridge import legacy as legacy_mod
    from orbit_x2v.core.contracts import Ownership
    from orbit_x2v.worker.entrypoint import _run_generate
    from orbit_x2v.worker.protocol import EventLog

    fake_res = SimpleNamespace(
        torch_peak_allocated_mb=16384.0,
        torch_peak_reserved_mb=18432.0,
        total_seconds=42.5,
        stage1_encode_s=3.1,
        stage2_denoise_s=33.2,
        stage3_decode_s=6.2,
        cache_skipped_steps=4,
        cache_total_steps=20,
        sage_fp8=True,
    )

    class _FakeRunner:
        def generate(self, **kwargs):
            Path(kwargs["output_mp4"]).write_bytes(b"fake")
            return fake_res

    monkeypatch.setattr(legacy_mod, "create_h3_runner_v07", lambda **kwargs: _FakeRunner())

    spec = JobSpec(
        job_id="gen-metrics-01",
        operation="generate",
        model={"family": "minimini-h3", "checkpoint": str(tmp_path / "m.safetensors")},
        execution={"comfyui_dir": str(tmp_path)},
        output={"directory": str(tmp_path), "filename": "clip.mp4"},
    )
    events = EventLog(tmp_path / "events.jsonl")
    rt = TorchRuntime(ownership=Ownership.WORKER_OWNED)
    out = _run_generate(spec, tmp_path, events, rt)
    assert out["peak_vram_gb"] == 16.0
    assert out["total_time_s"] == 42.5
    assert out["torch_peak_allocated_mb"] == 16384.0
    assert out["torch_peak_reserved_mb"] == 18432.0
    assert out["stage1_encode_s"] == 3.1
    assert out["stage2_denoise_s"] == 33.2
    assert out["stage3_decode_s"] == 6.2
    assert out["cache_skipped_steps"] == 4
    assert out["cache_total_steps"] == 20
    assert out["sage_fp8"] is True


def test_codex_p1_device_binding_and_exit_invariant(monkeypatch: pytest.MonkeyPatch):
    from orbit_x2v.worker.supervisor import _enforce_exit_code_invariant, _resolve_device_binding

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert _resolve_device_binding("cuda:1", None) == ("cuda:1", 1, "1")
    assert _resolve_device_binding("cpu", None) == ("cpu", 0, "")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b")
    assert _resolve_device_binding("cuda:1", None) == ("GPU-b", 1, "GPU-b")
    assert _resolve_device_binding("cuda:0", "GPU-override") == ("GPU-override", 0, "GPU-override")
    with pytest.raises(ValueError, match="out of range"):
        _resolve_device_binding("cuda:2", None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert _resolve_device_binding("cuda:0", None) == ("cuda:0", 0, "0")

    assert _enforce_exit_code_invariant(JobStatus.SUCCEEDED.value, 0) == 0
    assert _enforce_exit_code_invariant(JobStatus.CANCELLED.value, 0) == 130
    assert _enforce_exit_code_invariant(JobStatus.OOM.value, 0) == 137
    assert _enforce_exit_code_invariant(JobStatus.FAILED.value, 0) == 1
    assert _enforce_exit_code_invariant(JobStatus.FAILED.value, 1) == 1


def test_codex_p1_admission_requires_cuda_snapshot_when_requested(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from orbit_x2v.worker import admission as adm_mod

    monkeypatch.setattr(
        adm_mod,
        "query_memory_snapshot",
        lambda device_index=0: {
            "is_uma": False,
            "host_avail_bytes": 32 * (1024**3),
            "cuda_free_bytes": None,
            "cuda_total_bytes": None,
            "effective_device_pool_bytes": None,
        },
    )
    spec = JobSpec(
        job_id="adm-nocuda-01",
        operation="generate",
        model={"family": "minimini-h3", "checkpoint": "/fake.safetensors"},
        execution={"device": "cuda:0", "estimated_vram_peak_gib": 14.0, "estimated_host_peak_gib": 8.0},
        output={"directory": str(tmp_path)},
    )
    # Parent zero-torch preflight checks host RAM only
    assert adm_mod.check_job_admission(spec, require_cuda_snapshot=False).ok is True
    # Worker/inproc post-torch check rejects missing CUDA snapshot
    d_strict = adm_mod.check_job_admission(spec, require_cuda_snapshot=True)
    assert d_strict.ok is False and "CUDA VRAM snapshot unavailable" in d_strict.reason


def test_codex_p1_symlink_job_lock_stale_cancel_and_immutable_artifacts(tmp_path: Path):
    from orbit_x2v.worker.protocol import EventLog, atomic_write_json
    from orbit_x2v.worker.supervisor import _acquire_file_lock, _release_file_lock

    # Symlink rejection
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    link_json = tmp_path / "bad.json"
    link_json.symlink_to(victim)
    with pytest.raises(ValueError, match="symlink"):
        atomic_write_json(link_json, {"x": 1})
    with pytest.raises(ValueError, match="symlink"):
        EventLog(link_json)
    assert victim.read_text(encoding="utf-8") == "keep"

    sup = WorkerSupervisor(sample_interval_s=0.05)
    sym_dir = tmp_path / "sym_job_dir"
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    sym_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        sup.run_job(
            JobSpec(job_id="sym-01", operation="probe", execution={"device": "cpu", "use_device_lock": False}, output={"directory": str(sym_dir)})
        )

    # Exclusive job-directory lock blocks concurrent reuse
    busy_dir = tmp_path / "busy"
    busy_dir.mkdir()
    with open(busy_dir / ".orbit_job.lock", "a+") as fh:
        _acquire_file_lock(fh, nonblocking=True)
        try:
            with pytest.raises(RuntimeError, match="already locked"):
                sup.run_job(
                    JobSpec(job_id="busy-01", operation="probe", execution={"device": "cpu", "use_device_lock": False}, output={"directory": str(busy_dir)})
                )
        finally:
            _release_file_lock(fh)

    # Stale cancel.request from a previous run is cleared before spawning
    retry_dir = tmp_path / "retry"
    retry_dir.mkdir()
    (retry_dir / "cancel.request").write_text("stale\n", encoding="utf-8")
    res_retry = sup.run_job(
        JobSpec(job_id="retry-01", operation="probe", execution={"device": "cpu", "use_device_lock": False}, output={"directory": str(retry_dir)})
    )
    assert res_retry.status == JobStatus.SUCCEEDED.value
    assert res_retry.exit_code == 0
    assert not (retry_dir / "cancel.request").exists()

    # Immutable safetensors artifact + strict stage/key/sha256 validation
    t = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
    art_dir = tmp_path / "arts"
    m = save_artifact_safetensors(art_dir, "enc", {"a": t})
    assert m.artifact_file.startswith("enc.") and m.artifact_file.endswith(".safetensors")
    assert "sha256" in m.extra
    loaded, _ = load_artifact_safetensors(art_dir, "enc")
    assert torch.equal(loaded["a"], t)

    mpath = art_dir / "enc.manifest.json"
    bad_stage = json.loads(mpath.read_text(encoding="utf-8"))
    bad_stage["stage"] = "other"
    mpath.write_text(json.dumps(bad_stage), encoding="utf-8")
    with pytest.raises(ValueError, match="stage mismatch"):
        load_artifact_safetensors(art_dir, "enc")

    bad_keys = json.loads(mpath.read_text(encoding="utf-8"))
    bad_keys["stage"] = "enc"
    bad_keys["tensor_keys"] = []
    mpath.write_text(json.dumps(bad_keys), encoding="utf-8")
    with pytest.raises(ValueError, match="key mismatch"):
        load_artifact_safetensors(art_dir, "enc")


def test_codex_p1_cli_inproc_rejects_emergency_ram_guard(tmp_path: Path):
    job_p = tmp_path / "inproc_emg.json"
    job_p.write_text(
        JobSpec(
            job_id="inproc-emg-01",
            operation="probe",
            execution={"device": "cpu", "isolation": "inproc", "emergency_host_min_gib": 2.0},
            output={"directory": str(tmp_path / "out")},
        ).to_json(),
        encoding="utf-8",
    )
    code = f"import sys; sys.argv=['orbit-x2v', 'job', 'run', {str(job_p)!r}]; import orbit_x2v.cli as c; c.main()"
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert p.returncode == 2
    payload = json.loads(p.stdout)
    assert payload["status"] == JobStatus.FAILED.value
    assert "emergency_host_min_gib" in payload["error"]


def test_supervisor_sets_pci_bus_id_order_for_numeric_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    fake_worker = tmp_path / "fake_py.py"
    fake_worker.write_text(
        "import json, os\n"
        "res = {'job_id': 'cuda-order-01', 'status': 'SUCCEEDED', 'exit_code': 0, "
        "'outputs': {'cvd': os.environ.get('CUDA_VISIBLE_DEVICES'), 'order': os.environ.get('CUDA_DEVICE_ORDER'), "
        "'result_path': os.environ.get('ORBIT_RESULT_PATH'), 'custom': os.environ.get('ORBIT_CUSTOM_TEST')}}\n"
        "open(os.environ['ORBIT_RESULT_PATH'], 'w').write(json.dumps(res))\n",
        encoding="utf-8",
    )
    wrapper = tmp_path / "run_fake.py"
    wrapper.write_text(
        f"import runpy, sys\nrunpy.run_path({str(fake_worker)!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        pytest.skip("executable script shim is POSIX-only; covered via python_executable on Linux")
    fake_sh = tmp_path / "fake_py.sh"
    fake_sh.write_text(f"#!/usr/bin/env bash\nexec '{sys.executable}' '{wrapper}' \"$@\"\n", encoding="utf-8")
    fake_sh.chmod(0o755)
    sup = WorkerSupervisor(python_executable=str(fake_sh), sample_interval_s=0.05)
    jd = tmp_path / "cuda_order_job"
    res = sup.run_job(
        JobSpec(
            job_id="cuda-order-01",
            operation="probe",
            execution={"device": "cuda:1", "use_device_lock": False, "skip_admission": True},
            output={"directory": str(jd)},
        ),
        extra_env={
            "CUDA_VISIBLE_DEVICES": "99",
            "ORBIT_RESULT_PATH": str(tmp_path / "hijacked.json"),
            "ORBIT_CUSTOM_TEST": "kept",
        },
    )
    assert res.status == JobStatus.SUCCEEDED.value
    assert res.outputs["cvd"] == "1"
    assert res.outputs["order"] == "PCI_BUS_ID"
    assert res.outputs["custom"] == "kept"
    assert not (tmp_path / "hijacked.json").exists()
    resolved = json.loads((jd / "resolved.json").read_text(encoding="utf-8"))
    assert resolved["cuda_visible_devices"] == "1"
    assert resolved["cuda_device_order"] == "PCI_BUS_ID"


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group SIGINT test")
def test_cli_sigint_cancels_isolated_worker_cleanly(tmp_path: Path):
    import os
    import signal
    import time

    jd = tmp_path / "sigint_job"
    jd.mkdir()
    job_p = jd / "job.json"
    job_p.write_text(
        JobSpec(
            job_id="sigint-cancel-01",
            operation="synthetic_smoke",
            input={"sleep_s": 10.0, "seed": 7},
            execution={"device": "cpu", "isolation": "job", "use_device_lock": False, "skip_admission": True},
            output={"directory": str(jd)},
        ).to_json(),
        encoding="utf-8",
    )
    code = (
        "import sys; sys.argv=['orbit-x2v', 'job', 'run', "
        f"{str(job_p)!r}, '--preview', 'off', '--no-stay']; "
        "import orbit_x2v.cli as c; c.main()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    # Wait until the worker is actually spawned and running.
    ev_path = jd / "events.jsonl"
    deadline = time.monotonic() + 10.0
    worker_spawned = False
    while time.monotonic() < deadline:
        if ev_path.is_file() and '"event": "cuda_ready"' in ev_path.read_text(encoding="utf-8", errors="ignore"):
            worker_spawned = True
            break
        if proc.poll() is not None:
            break
        time.sleep(0.05)
    assert worker_spawned, f"Worker never reached cuda_ready; rc={proc.poll()}"

    t_sig = time.monotonic()
    os.killpg(proc.pid, signal.SIGINT)
    stdout, stderr = proc.communicate(timeout=5.0)
    elapsed_s = time.monotonic() - t_sig

    assert elapsed_s < 5.0, f"SIGINT cleanup took {elapsed_s:.2f}s"
    assert proc.returncode == 130, f"Expected rc=130, got {proc.returncode}; stdout={stdout!r}; stderr={stderr!r}"
    res = json.loads((jd / "result.json").read_text(encoding="utf-8"))
    assert res["status"] == JobStatus.CANCELLED.value
    assert res["exit_code"] == 130
    ev_lines = [json.loads(line) for line in ev_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ev_names = {e["event"] for e in ev_lines}
    assert "cancelling" in ev_names
    assert "sigterm_pgid" in ev_names
    # Verify worker pgid / process is completely gone.
    for e in ev_lines:
        if e["event"] == "sigterm_pgid":
            wpgid = int(e["pgid"])
            with pytest.raises(ProcessLookupError):
                os.killpg(wpgid, 0)


def test_supervisor_admission_failure_preserves_error_and_releases_locks(tmp_path: Path):
    from orbit_x2v.core.contracts import MemoryAdmissionError

    jd = tmp_path / "adm_retry"
    sup = WorkerSupervisor(sample_interval_s=0.05)
    bad_spec = JobSpec(
        job_id="adm-fail-01",
        operation="probe",
        execution={"device": "cpu", "use_device_lock": False, "host_margin_gib": 999999.0},
        output={"directory": str(jd)},
    )
    with pytest.raises(MemoryAdmissionError):
        sup.run_job(bad_spec)

    res_fail = json.loads((jd / "result.json").read_text(encoding="utf-8"))
    assert res_fail["status"] == JobStatus.OOM.value
    assert res_fail["exit_code"] == 2

    # Same directory MUST be immediately unlocked and retryable (and stale result cleared).
    ok_spec = JobSpec(
        job_id="adm-ok-02",
        operation="probe",
        execution={"device": "cpu", "use_device_lock": False},
        output={"directory": str(jd)},
    )
    res_ok = sup.run_job(ok_spec)
    assert res_ok.status == JobStatus.SUCCEEDED.value
    assert res_ok.exit_code == 0


def test_admission_enforces_base_vram_margin_when_est_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from orbit_x2v.worker import admission as adm_mod

    monkeypatch.setattr(
        adm_mod,
        "query_memory_snapshot",
        lambda device_index=0: {
            "is_uma": False,
            "host_avail_bytes": 32 * (1024**3),
            "cuda_free_bytes": 1 * (1024**3),
            "cuda_total_bytes": 16 * (1024**3),
            "effective_device_pool_bytes": 1 * (1024**3),
        },
    )
    spec = JobSpec(
        job_id="adm-base-margin-01",
        operation="generate",
        model={"family": "minimini-h3", "checkpoint": "/fake.safetensors"},
        execution={"device": "cuda:0", "vram_margin_gib": 2.0},
        output={"directory": str(tmp_path)},
    )
    dec = adm_mod.check_job_admission(spec, require_cuda_snapshot=True)
    assert dec.ok is False
    assert "GPU free VRAM" in dec.reason


def test_entrypoint_step_cancel_preview_off_and_path_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from orbit_x2v.backends.torch_runtime import TorchRuntime
    from orbit_x2v.comfy_bridge import runners as runners_mod
    from orbit_x2v.core.contracts import Ownership
    from orbit_x2v.worker.entrypoint import _run_generate
    from orbit_x2v.worker.protocol import EventLog

    # 1. Reserved protocol filename rejected
    bad_fname = JobSpec(
        job_id="bad-fname-01",
        operation="generate",
        model={"family": "minimini-h3", "checkpoint": str(tmp_path / "m.safetensors")},
        execution={"comfyui_dir": str(tmp_path), "preview": "off"},
        output={"directory": str(tmp_path), "filename": "result.json"},
    )
    with pytest.raises(ValueError, match="reserved"):
        _run_generate(bad_fname, tmp_path, EventLog(tmp_path / "events.jsonl"), TorchRuntime(ownership=Ownership.WORKER_OWNED))

    # 2. preview_steps symlink rejected
    sym_dir = tmp_path / "sym_steps_dir"
    target_dir = tmp_path / "real_steps_target"
    target_dir.mkdir()
    hist_link = tmp_path / "preview_steps"
    hist_link.symlink_to(target_dir)
    sym_spec = JobSpec(
        job_id="sym-steps-01",
        operation="generate",
        model={"family": "minimini-h3", "checkpoint": str(tmp_path / "m.safetensors")},
        execution={"comfyui_dir": str(tmp_path), "preview": "on", "save_preview_history": True},
        output={"directory": str(tmp_path), "filename": "out.mp4"},
    )
    with pytest.raises(ValueError, match="symlink"):
        _run_generate(sym_spec, tmp_path, EventLog(tmp_path / "events.jsonl"), TorchRuntime(ownership=Ownership.WORKER_OWNED))
    hist_link.unlink()

    # 3. Preview OFF still provides step_callback that enforces cancellation
    cancel_file = tmp_path / "cancel.request"
    monkeypatch.setenv("ORBIT_CANCEL_FILE", str(cancel_file))

    def _fake_runner(spec, job_dir, out_mp4, *, step_callback=None, **kwargs):
        assert step_callback is not None
        cancel_file.write_text("stop\n", encoding="utf-8")
        step_callback(0, None, None, 4)
        return {"output_mp4": str(out_mp4)}

    monkeypatch.setattr(runners_mod, "run_h3_family", _fake_runner)
    cancel_spec = JobSpec(
        job_id="cancel-noprev-01",
        operation="generate",
        model={"family": "minimini-h3", "checkpoint": str(tmp_path / "m.safetensors")},
        execution={"comfyui_dir": str(tmp_path), "preview": "off"},
        output={"directory": str(tmp_path), "filename": "out.mp4"},
    )
    with pytest.raises(InterruptedError):
        _run_generate(cancel_spec, tmp_path, EventLog(tmp_path / "events.jsonl"), TorchRuntime(ownership=Ownership.WORKER_OWNED))


def test_memory_error_classified_as_oom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from orbit_x2v.worker import entrypoint as ep_mod

    jd = tmp_path / "memerr_job"
    jd.mkdir()
    jp = jd / "job.json"
    jp.write_text(
        JobSpec(
            job_id="memerr-01",
            operation="probe",
            execution={"device": "cpu", "skip_admission": True},
            output={"directory": str(jd)},
        ).to_json(),
        encoding="utf-8",
    )
    res_p = jd / "result.json"
    monkeypatch.setenv("ORBIT_JOB_DIR", str(jd))
    monkeypatch.setenv("ORBIT_RESULT_PATH", str(res_p))
    monkeypatch.setattr(ep_mod, "_run_probe", lambda *a, **kw: (_ for _ in ()).throw(MemoryError()))
    monkeypatch.setattr(sys, "argv", ["orbit_x2v.worker.entrypoint", "--job", str(jp)])
    rc = ep_mod.main()
    assert rc == 1
    payload = json.loads(res_p.read_text(encoding="utf-8"))
    assert payload["status"] == JobStatus.OOM.value
