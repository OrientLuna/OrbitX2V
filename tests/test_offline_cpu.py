#!/usr/bin/env python3
"""Portable CPU-only unit tests for OrbitX2V v0.4.0 (zero GPU / zero local weights required)."""

from __future__ import annotations

import json
import os
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbit_x2v import (
    AdaptiveStepCache,
    ExactPinnedPool,
    HardwareProfile,
    TieredExpertStore,
    align_page,
    allocate_magi2_tier1_from_priority,
    compute_magi2_tier1_slots_per_layer,
    fadvise_dontneed,
    malloc_trim,
    plan_magi2_pruned_placement,
)
from orbit_x2v.adapters.magi2 import (
    Magi2NVFP4LayerPayload,
    Magi2NVFP4Store,
    Magi2StreamingEngine,
)
from orbit_x2v.tiers import compute_resident_mask


def test_pinned_memory() -> None:
    assert align_page(0) == 0
    assert align_page(1) == 4096
    assert align_page(4096) == 4096
    assert align_page(4097) == 8192

    pool = ExactPinnedPool()
    assert pool.alloc(0, pin=True).numel() == 0
    buf = pool.alloc(16385, pin=True)
    assert buf.dtype == torch.uint8 and buf.numel() == 16385
    assert int(buf.data_ptr()) % 4096 == 0
    expected_unreg = 1 if (torch.cuda.is_available() and hasattr(torch.cuda, "cudart")) else 0
    assert pool.unregister_all() == expected_unreg
    assert pool.registered_bytes == 0

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_file = Path(tmpdir) / "fadvise.bin"
        tmp_file.write_bytes(b"orbit_x2v")
        assert isinstance(fadvise_dontneed(tmp_file), bool)
    assert isinstance(malloc_trim(0), bool)


def test_hardware_and_tier_store() -> None:
    hw = HardwareProfile(
        gpu_name="CPU-Offline",
        gpu_index=0,
        gpu_total_mb=16384.0,
        host_total_mb=65536.0,
        host_available_mb=49152.0,
    )
    assert hw.supports_triton_grouped_mm is False

    mask = compute_resident_mask(4, 16, 24, pin_layer0_full=True)
    assert mask.shape == (4, 16)
    assert bool(mask[0].all())
    assert int(mask.sum()) == 24

    store = TieredExpertStore([], device="cpu", pin_cold_memory=False)
    store.clear_tier1()
    store.release_full_host_copies()


def test_step_cache_cpu_offload() -> None:
    for offload in (False, True):
        sc = AdaptiveStepCache(
            thresh=0.10,
            warmup_steps=2,
            tail_steps=1,
            max_consecutive_skips=1,
            offload_to_cpu=offload,
        )
        sc.reset(total_steps=6, num_branches=2)
        anchor = torch.ones((8, 16), dtype=torch.bfloat16)
        res = torch.full((8, 16), 3.0, dtype=torch.bfloat16)
        skipped = []
        for step in range(6):
            for br in range(2):
                s_idx, b_id = sc.begin_forward()
                cur = anchor * (1.0 + 0.005 * step)
                if sc.should_skip(s_idx, b_id, cur):
                    out = sc.get_cached_output(b_id, cur)
                    assert out.device == cur.device
                    assert torch.allclose(out, cur + res, atol=0.05)
                    skipped.append((step, br))
                else:
                    sc.update(b_id, cur, cur + res)
        assert len(skipped) >= 2 and all(2 <= s < 5 for s, _ in skipped)


def test_magi2_priority_allocation() -> None:
    L, E = 36, 3072
    k_unif, p_unif = compute_magi2_tier1_slots_per_layer(
        vram_budget_gb=44.0, num_moe_layers=L, experts_per_layer=E, backbone_gb=9.941, activation_reserve_gb=12.0
    )
    assert k_unif > 0 and p_unif["projected_peak_vram_gb"] <= 44.0

    # Zipf-skewed routing priority across experts and layers
    ranks = torch.arange(1, E + 1, dtype=torch.float64).pow(-1.15)
    layer_weights = torch.linspace(2.0, 0.5, L, dtype=torch.float64).unsqueeze(1)
    # Shuffle expert order per layer so hot experts are not concentrated in [:k_unif]
    gen = torch.Generator().manual_seed(1234)
    prio = torch.zeros((L, E), dtype=torch.float64)
    for li in range(L):
        perm = torch.randperm(E, generator=gen)
        prio[li, perm] = ranks * layer_weights[li]

    mask, summary = allocate_magi2_tier1_from_priority(
        prio,
        vram_budget_gb=44.0,
        backbone_gb=9.941,
        activation_reserve_gb=12.0,
    )
    assert mask.shape == (L, E)
    assert summary["projected_peak_vram_gb"] <= 44.0
    assert summary["max_per_layer"] > summary["min_per_layer"]
    assert summary["token_weighted_hit_rate"] > summary["uniform_baseline_hit_rate"]

    res_60, act_60, sum_60 = plan_magi2_pruned_placement(
        prio,
        vram_budget_gb=44.0,
        backbone_gb=9.941,
        activation_reserve_gb=12.0,
        keep_expert_fraction=0.60,
        tier1_only=False,
    )
    assert sum_60["projected_peak_vram_gb"] <= 44.0
    assert abs(sum_60["active_experts"] - round(L * E * 0.60)) <= 1
    assert bool((res_60 & (~act_60)).any()) is False
    assert sum_60["tier2_pinned_gb"] < summary["tier2_pinned_gb"]

    res_t1, act_t1, sum_t1 = plan_magi2_pruned_placement(
        prio,
        vram_budget_gb=44.0,
        backbone_gb=9.941,
        activation_reserve_gb=12.0,
        tier1_only=True,
    )
    assert sum_t1["projected_peak_vram_gb"] <= 44.0
    assert sum_t1["ring_gb"] == 0.0 and sum_t1["tier2_pinned_gb"] == 0.0
    assert torch.equal(res_t1, act_t1)


def test_magi2_streaming_engine_cpu_stats_and_masks() -> None:
    # Extreme skew across 4 layers * 16 experts so all-resident and all-cold layers can appear
    prio = torch.zeros((4, 16), dtype=torch.float64)
    prio[0, :] = 100.0
    prio[1, :8] = 50.0
    prio[2, :2] = 10.0
    mask, summary = allocate_magi2_tier1_from_priority(
        prio,
        vram_budget_gb=0.05,
        backbone_gb=0.01,
        activation_reserve_gb=0.01,
        num_heads=4,
        ring_layers=2,
        bytes_per_expert=552972,
    )
    assert mask.shape == (4, 16)
    assert summary["projected_peak_vram_gb"] <= 0.05 + 1e-6

    payloads = []
    for pos, layer_idx in enumerate([4, 5, 6, 7]):
        is_cold = (~mask[pos]).to(dtype=torch.int32)
        src_row = torch.arange(16, dtype=torch.int32)
        payloads.append(
            Magi2NVFP4LayerPayload(
                layer_idx=layer_idx,
                num_experts=16,
                gpu_w={},
                gpu_bs={},
                gpu_s={},
                host_flat=torch.empty((0,), dtype=torch.uint8),
                cold_layout={},
                cold_flat_bytes=0,
                is_cold=is_cold,
                src_row=src_row,
                gpu_bytes=0,
            )
        )
    store = Magi2NVFP4Store(payloads, device=torch.device("cpu"), moe_layer_indices=[4, 5, 6, 7])
    engine = Magi2StreamingEngine(store, ring_layers=0, enable_routing_stats=True, enable_timing=True)
    engine.on_layer_start(0)
    engine.on_layer_end(0)

    t_sum = engine.timing_summary()
    assert t_sum["enabled"] is True
    assert t_sum["timed_layer_calls"] == 0

    assert engine.routing_counts is not None
    engine.routing_counts[0] = torch.ones((16,), dtype=torch.int64) * 5
    r_sum = engine.routing_summary()
    assert r_sum["enabled"] is True
    assert r_sum["total_routed_tokens"] == 80

    with tempfile.TemporaryDirectory() as tmpdir:
        prof_path = Path(tmpdir) / "routing_prof.pt"
        engine.export_routing_profile(prof_path)
        loaded = torch.load(prof_path, map_location="cpu")
        assert loaded["routing_counts"].shape == (4, 16)
        assert loaded["moe_layer_indices"] == [4, 5, 6, 7]



def test_cli_and_compile() -> None:
    for py_file in sorted((REPO_ROOT / "orbit_x2v").rglob("*.py")):
        py_compile.compile(str(py_file), doraise=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    res_info = subprocess.run(
        [sys.executable, "-B", "-m", "orbit_x2v.cli", "info"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(res_info.stdout)
    assert info["package"] == "orbit-x2v"
    assert info["version"] == "0.9.1"
    assert "preset_routes" in info and info["preset_routes"]["uma_128g_disagg_hub.json"].endswith("StageRPCServer")
    assert "uma_detection" in info and "resolved_policy" in info
    assert "magi2_single_48g_stepcache.json" in info["presets"]
    assert "minimini_h3_fl2va_svdq_16g.json" in info["presets"]

    res_plan = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "orbit_x2v.cli",
            "magi2-plan",
            "--paradigm",
            "dual_pp",
            "--vram-budget-gb",
            "44",
            "--vram-budget-gb-gpu1",
            "38",
            "--activation-reserve-gb",
            "12.0",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(res_plan.stdout)
    assert plan["paradigm"] == "dual_pp"
    assert plan["stage0"]["plan"]["projected_peak_vram_gb"] <= 44.0
    assert plan["stage1"]["plan"]["projected_peak_vram_gb"] <= 38.0


def main() -> int:
    assert not torch.cuda.is_available(), "Must run with CUDA_VISIBLE_DEVICES=''"
    test_pinned_memory()
    test_hardware_and_tier_store()
    test_step_cache_cpu_offload()
    test_magi2_priority_allocation()
    test_magi2_streaming_engine_cpu_stats_and_masks()
    test_cli_and_compile()
    print("ALL ORBIT-X2V PORTABLE OFFLINE CPU TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
