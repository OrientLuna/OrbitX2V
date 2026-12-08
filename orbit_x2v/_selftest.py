"""In-package pure-CPU self-test runner (works identically from editable checkouts or pip wheel installs)."""

from __future__ import annotations

import time
from typing import Any


def run_selftest() -> dict[str, Any]:
    """Run core pure-CPU checks across UMA, cgroup parsing, runtime abstractions, registry, and recommender."""
    t0 = time.perf_counter()
    checks: list[tuple[str, bool, str]] = []

    def _run(name: str, fn) -> None:
        try:
            fn()
            checks.append((name, True, "ok"))
        except Exception as exc:
            checks.append((name, False, f"{type(exc).__name__}: {exc}"))

    def _chk_uma() -> None:
        from orbit_x2v.uma import classify_uma_hardware

        is_uma, _ = classify_uma_hardware(
            gpu_name="NVIDIA GB10",
            is_integrated=True,
            gpu_total_bytes=128 * (1024**3),
            host_total_bytes=128 * (1024**3),
        )
        assert is_uma is True
        is_disc, _ = classify_uma_hardware(
            gpu_name="NVIDIA H100 80GB HBM3",
            is_integrated=False,
            gpu_total_bytes=80 * (1024**3),
            host_total_bytes=80 * (1024**3),
        )
        assert is_disc is False

    def _chk_budgets() -> None:
        from orbit_x2v.dense.runner import resolve_keep_gpu_blocks, resolve_stage_reserve_vram_gb

        assert resolve_stage_reserve_vram_gb(15.48, 16.0, stage=1, runtime_paradigm="discrete_offload") == 3.5
        assert resolve_stage_reserve_vram_gb(8.0, 8.0, stage=2, runtime_paradigm="discrete_offload") > 0.0
        keep_16g = resolve_keep_gpu_blocks(16.0, 50, unet_size_gib=26.42, width=1024, height=576, length=124)
        assert 0 <= keep_16g < 50

    def _chk_runtime() -> None:
        from orbit_x2v.backends.runtime import CommBackend, KernelDispatcher, get_device_runtime, get_host_memory_manager

        rt = get_device_runtime("cpu")
        hm = get_host_memory_manager("cpu")
        assert rt.backend_name == "cpu"
        assert hm.alloc_pinned(64, pin=False).numel() == 64
        assert KernelDispatcher.supports_sage_fp8("cpu") is False
        assert CommBackend.resolve_dist_backend("rocm") == "rccl"

    def _chk_registry_and_recommender() -> None:
        import torch
        from orbit_x2v.plugins import (
            detect_model_family,
            get_builtin_workload_spec,
            inspect_state_dict_signature,
            probe_hardware,
            recommend_execution_plan,
        )

        hw = probe_hardware(preferred_backend="cpu")
        spec = get_builtin_workload_spec("minimax_h3_svdq_576p")
        plans = recommend_execution_plan(hw, spec)
        assert len(plans) >= 1

        sd = {
            "token_refiner.blocks.0.attn.qkv_proj.weight": torch.zeros(16, 16, dtype=torch.bfloat16),
            "blocks.0.attn.qkv_proj.weight": torch.zeros(16, 16, dtype=torch.bfloat16),
            "final_layer.video_out.weight": torch.zeros(4, 16, dtype=torch.bfloat16),
        }
        fam, conf = detect_model_family(inspect_state_dict_signature(sd))
        assert fam.family_id == "minimax_h3_dense" and conf > 0.9

    def _chk_step_cache_cfg() -> None:
        import torch
        from orbit_x2v.dense.step_cache import DenseStepCache

        dummy_dm = type("DummyDM", (), {"blocks": [torch.nn.Identity(), torch.nn.Identity()], "_run_blocks": lambda *a, **kw: None})()
        sc = DenseStepCache(dummy_dm, thresh=0.05)
        k_cond = sc._resolve_branch_key({"cond_or_uncond": [0]})
        k_uncond = sc._resolve_branch_key({"cond_or_uncond": [1]})
        assert k_cond != k_uncond

    _run("uma_classification", _chk_uma)
    _run("budget_solvers", _chk_budgets)
    _run("runtime_abstractions", _chk_runtime)
    _run("registry_and_recommender", _chk_registry_and_recommender)
    _run("step_cache_cfg_isolation", _chk_step_cache_cfg)

    passed_n = sum(1 for _, ok, _ in checks if ok)
    total_n = len(checks)
    all_ok = passed_n == total_n
    dt = time.perf_counter() - t0
    failures = [f"{n}: {msg}" for n, ok, msg in checks if not ok]
    summary = (
        f"{passed_n}/{total_n} in-package self-tests passed in {dt:.2f}s"
        if all_ok
        else f"{passed_n}/{total_n} passed; failures: {failures}"
    )
    return {
        "passed": all_ok,
        "returncode": 0 if all_ok else 1,
        "summary": summary,
        "checks": [{"name": n, "passed": ok, "detail": msg} for n, ok, msg in checks],
    }
