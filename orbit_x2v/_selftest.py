"""In-package pure-CPU self-test runner (safe under python -O and wheel installs)."""

from __future__ import annotations

import time
from typing import Any


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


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
        _check(is_uma is True, "expected GB10 integrated to classify as UMA")
        is_disc, _ = classify_uma_hardware(
            gpu_name="NVIDIA H100 80GB HBM3",
            is_integrated=False,
            gpu_total_bytes=80 * (1024**3),
            host_total_bytes=80 * (1024**3),
        )
        _check(is_disc is False, "expected discrete 80G GPU not to classify as UMA")

    def _chk_budgets() -> None:
        from orbit_x2v.dense.runner import resolve_keep_gpu_blocks, resolve_stage_reserve_vram_gb

        r16 = resolve_stage_reserve_vram_gb(15.48, 16.0, stage=1, runtime_paradigm="discrete_offload")
        _check(r16 == 3.5, f"expected 3.5 reserve on 16G stage 1, got {r16}")
        r8 = resolve_stage_reserve_vram_gb(8.0, 8.0, stage=2, runtime_paradigm="discrete_offload")
        _check(r8 > 0.0, f"expected >0.0 reserve on 8G stage 2, got {r8}")
        keep_16g = resolve_keep_gpu_blocks(16.0, 50, unet_size_gib=26.42, width=1024, height=576, length=124)
        _check(0 <= keep_16g < 50, f"expected 26.42G on 16G to stream (<50), got {keep_16g}")

    def _chk_runtime() -> None:
        import torch
        from orbit_x2v.backends.runtime import CommBackend, KernelDispatcher, get_device_runtime, get_host_memory_manager

        rt = get_device_runtime("cpu")
        hm = get_host_memory_manager("cpu")
        _check(rt.backend_name == "cpu", f"unexpected backend_name: {rt.backend_name}")
        _check(hm.alloc_pinned(64, pin=False).numel() == 64, "alloc_pinned size mismatch")
        _check(KernelDispatcher.supports_sage_fp8("cpu") is False, "cpu should not support sage_fp8")
        _check(CommBackend.resolve_dist_backend("rocm") == "nccl", "rocm torch.distributed backend should be nccl")
        _check(get_device_runtime("cuda:1").backend_name in ("cuda", "rocm"), "cuda:1 must resolve accelerator runtime")

        q = torch.randn(1, 5, 2, 8, dtype=torch.float32)
        k = torch.randn(1, 5, 2, 8, dtype=torch.float32)
        v = torch.randn(1, 5, 2, 8, dtype=torch.float32)
        fb = KernelDispatcher.select_kernel("sage_fp8_attention", "cpu")
        _check(fb is not None, "expected sage_fp8_attention cpu fallback")
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)
        out = fb(q, k, v)
        _check(bool(torch.allclose(out, ref, atol=1e-5)), "SDPA fallback axis layout mismatch")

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
        _check(len(plans) >= 1, "expected at least one recommendation plan")

        sd = {
            "token_refiner.blocks.0.attn.qkv_proj.weight": torch.zeros(16, 16, dtype=torch.bfloat16),
            "blocks.0.attn.qkv_proj.weight": torch.zeros(16, 16, dtype=torch.bfloat16),
            "final_layer.video_out.weight": torch.zeros(4, 16, dtype=torch.bfloat16),
        }
        fam, conf = detect_model_family(inspect_state_dict_signature(sd))
        _check(fam.family_id == "minimax_h3_dense" and conf > 0.9, f"unexpected family {fam.family_id}/{conf}")

    def _chk_step_cache_cfg() -> None:
        import torch
        from orbit_x2v.dense.step_cache import DenseStepCache

        dummy_dm = type("DummyDM", (), {"blocks": [torch.nn.Identity(), torch.nn.Identity()], "_run_blocks": lambda *a, **kw: None})()
        sc = DenseStepCache(dummy_dm, thresh=0.05)
        k_cond = sc._resolve_branch_key({"cond_or_uncond": [0]})
        k_uncond = sc._resolve_branch_key({"cond_or_uncond": [1]})
        _check(k_cond != k_uncond, "cond and uncond cache keys collided")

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
