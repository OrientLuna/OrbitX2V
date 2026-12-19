#!/usr/bin/env python3
"""Unit tests for UMA (Unified Memory Architecture) detection, policies, MoE zero-swap, and presets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from orbit_x2v.dense.runner import resolve_keep_gpu_blocks  # noqa: E402
from orbit_x2v.hardware import HardwareProfile, auto_tune_plan  # noqa: E402
from orbit_x2v.uma import (  # noqa: E402
    UMARuntimePolicy,
    classify_uma_hardware,
    detect_unified_memory,
    resolve_runtime_policy,
)


def test_classify_uma_vs_discrete() -> None:
    is_uma_spark, _ = classify_uma_hardware(
        gpu_name="NVIDIA GB10",
        is_integrated=True,
        gpu_total_bytes=121 * (1024**3),
        host_total_bytes=121 * (1024**3),
        sm_major=12,
        sm_minor=1,
    )
    assert is_uma_spark is True

    is_uma_4090, _ = classify_uma_hardware(
        gpu_name="NVIDIA GeForce RTX 4090 D",
        is_integrated=False,
        gpu_total_bytes=24 * (1024**3),
        host_total_bytes=128 * (1024**3),
        sm_major=8,
        sm_minor=9,
    )
    assert is_uma_4090 is False


def test_live_spark_policy_and_overrides() -> None:
    is_uma, info = detect_unified_memory(0)
    policy = resolve_runtime_policy(0)
    assert isinstance(policy, UMARuntimePolicy)
    if torch.cuda.is_available() and "GB10" in info.get("gpu_name", ""):
        assert is_uma is True
        # When another co-resident workload holds part of the UMA pool (e.g. llama-server),
        # resolve_runtime_policy safely chooses uma_staged_resident instead of uma_resident.
        assert policy.paradigm in ("uma_resident", "uma_staged_resident")
        assert policy.pin_memory is False
        assert policy.enable_draft_offload is False
        if policy.paradigm == "uma_resident":
            assert policy.offload is False
            assert policy.keep_gpu_blocks == "all"
            assert policy.enable_expert_swap is False
            assert policy.sequence_chunked_mlp is False
            assert policy.tiled_vae is False

    ov_uma = resolve_runtime_policy(0, override_paradigm="uma_resident")
    assert ov_uma.paradigm == "uma_resident" and ov_uma.pin_memory is False and ov_uma.offload is False
    ov_disc = resolve_runtime_policy(0, override_paradigm="discrete_offload")
    assert ov_disc.paradigm == "discrete_offload" and ov_disc.pin_memory is True and ov_disc.offload is True


def test_auto_tune_plan_uma_zero_swap() -> None:
    hw_spark = HardwareProfile(
        gpu_name="NVIDIA GB10",
        gpu_index=0,
        gpu_total_mb=124549.0,
        host_total_mb=124549.0,
        host_available_mb=110000.0,
    )
    plan_uma = auto_tune_plan(
        hw_spark,
        vram_budget_gb=100.0,
        backbone_mb=8500.0,
        expert_size_mb=5.8,
        num_layers=48,
        experts_per_layer=128,
        uma_resident=True,
    )
    assert plan_uma.gpu_cache_slots == 48 * 128
    assert plan_uma.pinned_ram_slots == 0
    assert plan_uma.disk_cold_slots == 0
    assert plan_uma.ring_layers == 0
    assert plan_uma.enable_tier3_disk is False

    # Confirm discrete 4090 behavior remains intact
    hw_4090 = HardwareProfile(
        gpu_name="NVIDIA GeForce RTX 4090 D",
        gpu_index=1,
        gpu_total_mb=24576.0,
        host_total_mb=131072.0,
        host_available_mb=90000.0,
    )
    plan_disc = auto_tune_plan(
        hw_4090,
        vram_budget_gb=16.0,
        backbone_mb=8500.0,
        expert_size_mb=5.8,
        num_layers=48,
        experts_per_layer=128,
        uma_resident=False,
    )
    assert plan_disc.gpu_cache_slots < plan_disc.total_experts
    assert plan_disc.pinned_ram_slots > 0


def test_resolve_keep_gpu_blocks_and_presets() -> None:
    assert resolve_keep_gpu_blocks(12.0, 50, keep_gpu_blocks="all") == 50
    assert resolve_keep_gpu_blocks(12.0, 50, runtime_paradigm="uma_resident") == 50
    assert resolve_keep_gpu_blocks(12.0, 50, keep_gpu_blocks=None) == 20
    assert resolve_keep_gpu_blocks(8.0, 50, keep_gpu_blocks=None) == 0

    presets_dir = REPO_ROOT / "configs"
    expected = (
        "uma_128g_h3_nvfp4_resident.json",
        "uma_128g_moe_zero_swap_cache.json",
        "uma_128g_disagg_hub.json",
    )
    for name in expected:
        p = presets_dir / name
        assert p.exists(), f"Missing preset: {p}"
        cfg = json.loads(p.read_text(encoding="utf-8"))
        assert cfg["runtime_paradigm"] == "uma_resident"
        assert cfg["offload"] is False
        assert cfg["pin_memory"] is False
        assert cfg["sequence_chunked_mlp"] is False
        assert cfg["tiled_vae"] is False


def test_resolve_stage_reserve_and_uma_mem_patch() -> None:
    from unittest import mock

    from orbit_x2v.dense.runner import MiniMaxH3Runner, resolve_stage_reserve_vram_gb
    from orbit_x2v.uma import install_uma_mem_info_patch

    # Discrete 16G card behavior stays untouched
    assert resolve_stage_reserve_vram_gb(15.48, 16.0, stage=1, runtime_paradigm="discrete_offload") == 3.5
    assert resolve_stage_reserve_vram_gb(15.48, 16.0, stage=2, runtime_paradigm="discrete_offload") == 0.28
    # UMA never applies a 106+ GiB 16G-budget reserve trap
    assert resolve_stage_reserve_vram_gb(121.628, 16.0, stage=1, runtime_paradigm="uma_resident") == 0.0
    assert resolve_stage_reserve_vram_gb(121.628, 16.0, stage=2, runtime_paradigm="uma_resident") == 0.0

    # Dummy runner fast_disk policy check (skip __init__ disk path check via object.__new__)
    r = object.__new__(MiniMaxH3Runner)
    r.fast_disk = None
    r.vram_budget_gb = 16.0
    assert r._should_enable_fast_disk(121.628, runtime_paradigm="uma_resident") is False
    assert r._should_enable_fast_disk(15.48, runtime_paradigm="discrete_offload") is True

    # On non-UMA machines, install_uma_mem_info_patch is a strict no-op
    with mock.patch("orbit_x2v.uma.detect_unified_memory", return_value=(False, {"is_uma": False})):
        assert install_uma_mem_info_patch(0) is False


def test_cli_dense_vae_and_uma_resident_resolution() -> None:
    from orbit_x2v.cli import _load_preset, _resolve_dense_vae_and_resident_opts

    # Updated preset + legacy uma_spark_* filename alias
    cfg = json.loads((REPO_ROOT / "configs/uma_128g_h3_nvfp4_resident.json").read_text(encoding="utf-8"))
    cfg_alias = _load_preset("configs/uma_spark_h3_nvfp4_resident.json")
    assert cfg_alias["name"] == cfg["name"]
    v_vae, f_vae, res = _resolve_dense_vae_and_resident_opts(cfg, video_vae_arg=None, fast_vae_arg=None, resident_arg=False)
    assert v_vae == "minimax_h3_video_vae_fp16.safetensors"
    assert f_vae == "fast_h3_vae_noncausal_24l_bf16.safetensors"
    assert res is True

    # Legacy preset shape with encode_video_vae_name + decode-only fast video_vae_name and omitted resident
    legacy_cfg = {
        "runtime_paradigm": "uma_resident",
        "offload": False,
        "video_vae_name": "fast_h3_vae_noncausal_24l_bf16.safetensors",
        "encode_video_vae_name": "minimax_h3_video_vae_fp16.safetensors",
    }
    lv, lf, lr = _resolve_dense_vae_and_resident_opts(legacy_cfg, video_vae_arg=None, fast_vae_arg=None, resident_arg=False)
    assert lv == "minimax_h3_video_vae_fp16.safetensors"
    assert lf == "fast_h3_vae_noncausal_24l_bf16.safetensors"
    assert lr is True


def test_uma_p0_discrete_64g_no_misclass_small_uma_staged_and_per_device_patch() -> None:
    from unittest import mock
    from orbit_x2v.dense.runner import resolve_stage_reserve_vram_gb
    from orbit_x2v.uma import install_uma_mem_info_patch, uninstall_uma_mem_info_patch

    # 1. Discrete 80G / 96G GPUs on 80G / 96G hosts MUST NOT be misclassified as UMA
    is_uma_h100, _ = classify_uma_hardware(
        gpu_name="NVIDIA H100 80GB HBM3",
        is_integrated=False,
        gpu_total_bytes=80 * (1024**3),
        host_total_bytes=80 * (1024**3),
        sm_major=9,
        sm_minor=0,
    )
    assert is_uma_h100 is False

    # 2. Small 24G integrated UMA switches automatically to uma_staged_resident with offload=True
    with mock.patch(
        "orbit_x2v.uma.detect_unified_memory",
        return_value=(True, {"is_uma": True, "gpu_total_gib": 24.0, "reason": "small APU"}),
    ):
        small_pol = resolve_runtime_policy(0)
        assert small_pol.paradigm == "uma_staged_resident"
        assert small_pol.offload is True
        assert small_pol.sequence_chunked_mlp is True
        assert small_pol.tiled_vae is True

    # 3. install_uma_mem_info_patch isolates ONLY UMA device index on hybrid systems
    fake_orig = mock.MagicMock(side_effect=lambda dev=None: (2 * (1024**3), 24 * (1024**3)))
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "current_device", return_value=1),
        mock.patch.object(torch.cuda, "mem_get_info", fake_orig),
        mock.patch("orbit_x2v.uma.detect_unified_memory", return_value=(True, {"is_uma": True, "device_index": 0})),
        mock.patch("orbit_x2v.uma.effective_uma_free_bytes", return_value=18 * (1024**3)),
    ):
        assert install_uma_mem_info_patch(0, headroom_gib=4.0) is True
        free_uma, _ = torch.cuda.mem_get_info(0)
        free_disc, _ = torch.cuda.mem_get_info(1)
        free_cur, _ = torch.cuda.mem_get_info(None)  # current_device() == 1 -> discrete untouched!
        assert free_uma == 18 * (1024**3)
        assert free_disc == 2 * (1024**3)
        assert free_cur == 2 * (1024**3)
        uninstall_uma_mem_info_patch()

    # 4. 8 GiB cards get nonzero Stage-1 & Stage-2 reserve (no max(8.0) hard floor break)
    assert resolve_stage_reserve_vram_gb(8.0, 8.0, stage=1, runtime_paradigm="discrete_offload") == 2.0
    assert resolve_stage_reserve_vram_gb(8.0, 8.0, stage=2, runtime_paradigm="discrete_offload") == 0.8


def test_round3_cgroup_clamping_and_constrained_uma_tuning() -> None:
    from unittest import mock
    from orbit_x2v.uma import install_uma_mem_info_patch, uninstall_uma_mem_info_patch

    # 1. Cgroup available memory caps resolve_runtime_policy even when raw GPU total is 128 GiB
    with (
        mock.patch(
            "orbit_x2v.uma.detect_unified_memory",
            return_value=(True, {"is_uma": True, "gpu_total_gib": 121.0, "reason": "GB10"}),
        ),
        mock.patch("orbit_x2v.hardware.read_cgroup_available_mb", return_value=10240.0),
    ):
        pol = resolve_runtime_policy(0)
        assert pol.paradigm == "uma_staged_resident"
        assert pol.offload is True

    # 2. Cgroup cap prevents _uma_mem_get_info from returning raw CUDA free bytes above cgroup limit
    fake_orig = mock.MagicMock(side_effect=lambda dev=None: (80 * (1024**3), 121 * (1024**3)))
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "current_device", return_value=0),
        mock.patch.object(torch.cuda, "mem_get_info", fake_orig),
        mock.patch("orbit_x2v.uma.detect_unified_memory", return_value=(True, {"is_uma": True, "device_index": 0})),
        mock.patch("orbit_x2v.uma.effective_uma_free_bytes", return_value=9 * (1024**3)),
        mock.patch("orbit_x2v.hardware.read_cgroup_available_mb", return_value=10240.0),
    ):
        assert install_uma_mem_info_patch(0, headroom_gib=1.0) is True
        free_uma, _ = torch.cuda.mem_get_info(0)
        assert free_uma == 9 * (1024**3)
        uninstall_uma_mem_info_patch()

    # 3. Constrained UMA auto_tune_plan keeps ring staging & cold slots when gpu_cache_slots < total_experts
    plan = auto_tune_plan(
        HardwareProfile("UMA", 0, 24576.0, 24576.0, 20480.0),
        vram_budget_gb=16.0,
        backbone_mb=8000.0,
        expert_size_mb=5.8,
        num_layers=48,
        experts_per_layer=128,
        uma_resident=True,
    )
    assert plan.gpu_cache_slots < plan.total_experts
    assert plan.ring_layers > 0
    assert plan.gpu_cache_slots + plan.pinned_ram_slots + plan.disk_cold_slots == plan.total_experts


def test_round4_zero_cgroup_staged_moe_and_unified_pool_budget() -> None:
    from unittest import mock

    # 1. 0 MiB cgroup available on 128G UMA must downgrade to uma_staged_resident, never uma_resident
    with (
        mock.patch(
            "orbit_x2v.uma.detect_unified_memory",
            return_value=(True, {"is_uma": True, "gpu_total_gib": 121.0, "reason": "GB10"}),
        ),
        mock.patch("orbit_x2v.hardware.read_cgroup_available_mb", return_value=0.0),
    ):
        pol = resolve_runtime_policy(0)
        assert pol.paradigm == "uma_staged_resident"
        assert pol.offload is True

    # 2. explicit uma_staged_moe override resolves cleanly
    moe_pol = resolve_runtime_policy(0, override_paradigm="uma_staged_moe")
    assert moe_pol.paradigm == "uma_staged_moe" and moe_pol.offload is True

    # 3. UMA auto_tune_plan shares unified pool between hot and cold slots under cgroup cap
    cg_mb = 20480.0
    plan = auto_tune_plan(
        HardwareProfile("UMA", 0, 128000.0, 128000.0, 100000.0, host_cgroup_available_mb=cg_mb),
        vram_budget_gb=48.0,
        backbone_mb=8500.0,
        expert_size_mb=5.8,
        num_layers=48,
        experts_per_layer=128,
        uma_resident=True,
    )
    hot_plus_cold_mb = 8500.0 + (plan.gpu_cache_slots + plan.pinned_ram_slots) * 5.8
    assert hot_plus_cold_mb <= cg_mb

    # 4. Non-cgroup low available RAM on UMA still clamps hot expert slots within host_available_mb
    plan_no_cg = auto_tune_plan(
        HardwareProfile("UMA", 0, 128000.0, 128000.0, 8192.0),
        vram_budget_gb=48.0,
        backbone_mb=2000.0,
        expert_size_mb=5.8,
        num_layers=48,
        experts_per_layer=128,
        uma_resident=True,
    )
    assert plan_no_cg.gpu_cache_slots * 5.8 <= 8192.0


if __name__ == "__main__":
    test_classify_uma_vs_discrete()
    test_live_spark_policy_and_overrides()
    test_auto_tune_plan_uma_zero_swap()
    test_resolve_keep_gpu_blocks_and_presets()
    test_resolve_stage_reserve_and_uma_mem_patch()
    print("ALL_UMA_PARADIGM_TESTS_PASSED")
