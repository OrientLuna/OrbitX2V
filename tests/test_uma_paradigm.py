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
        assert policy.paradigm == "uma_resident"
        assert policy.offload is False
        assert policy.keep_gpu_blocks == "all"
        assert policy.enable_expert_swap is False
        assert policy.enable_draft_offload is False
        assert policy.pin_memory is False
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
        "uma_spark_h3_nvfp4_resident.json",
        "uma_spark_moe_zero_swap_cache.json",
        "uma_spark_disagg_hub.json",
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


if __name__ == "__main__":
    test_classify_uma_vs_discrete()
    test_live_spark_policy_and_overrides()
    test_auto_tune_plan_uma_zero_swap()
    test_resolve_keep_gpu_blocks_and_presets()
    print("ALL_UMA_PARADIGM_TESTS_PASSED")
