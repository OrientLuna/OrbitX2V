from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from orbit_x2v import (
    AcceleratorDevice,
    AdmissionDecision,
    HardwareSnapshot,
    HostMemorySnapshot,
    OrbitBudgetExceededError,
    ProgressThrashMonitor,
    StageFootprint,
    WorkloadBudgetContract,
    evaluate_pipeline_admission,
)


def _discrete_hw(vram_gib: float = 16.0, ram_avail_gib: float = 32.0, cgroup_gib: float | None = None) -> HardwareSnapshot:
    eff = min(ram_avail_gib, cgroup_gib) if cgroup_gib is not None else ram_avail_gib
    return HardwareSnapshot(
        backend="cuda",
        vendor="nvidia",
        topology_kind="single_discrete",
        devices=(AcceleratorDevice(vendor="nvidia", backend="cuda", index=0, name="RTX", vram_total_gib=vram_gib),),
        host=HostMemorySnapshot(
            ram_total_gib=64.0,
            ram_available_gib=ram_avail_gib,
            cgroup_available_gib=cgroup_gib,
            effective_available_gib=eff,
            cpu_count_logical=16,
        ),
    )


def _uma_hw(vram_gib: float = 128.0, eff_ram_gib: float = 50.0, cgroup_gib: float | None = None) -> HardwareSnapshot:
    return HardwareSnapshot(
        backend="cuda",
        vendor="nvidia",
        topology_kind="single_uma",
        devices=(
            AcceleratorDevice(
                vendor="nvidia",
                backend="cuda",
                index=0,
                name="GB10 UMA",
                vram_total_gib=vram_gib,
                is_unified_memory=True,
            ),
        ),
        host=HostMemorySnapshot(
            ram_total_gib=vram_gib,
            ram_available_gib=eff_ram_gib,
            cgroup_available_gib=cgroup_gib,
            effective_available_gib=eff_ram_gib,
            cpu_count_logical=20,
        ),
    )


def test_budget_contract_strictly_clamps_to_hardware_and_cgroup() -> None:
    hw = _discrete_hw(vram_gib=16.0, ram_avail_gib=32.0, cgroup_gib=20.0)
    contract = WorkloadBudgetContract(vram_budget_gib=48.0, ram_budget_gib=64.0)
    limits = contract.clamped_to(hw)
    assert limits.effective_vram_gib == 16.0
    assert limits.effective_ram_gib == 20.0
    assert len(limits.clamp_notes) == 2

    uma = _uma_hw(vram_gib=121.6, eff_ram_gib=45.0, cgroup_gib=45.0)
    uma_limits = WorkloadBudgetContract(vram_budget_gib=100.0, ram_budget_gib=90.0).clamped_to(uma)
    assert uma_limits.effective_vram_gib == 45.0
    assert uma_limits.effective_ram_gib == 45.0


def test_admission_state_machine_all_four_states() -> None:
    stages = (
        StageFootprint(
            name="dit",
            weights_gib=14.0,
            activations_gib=1.2,
            scratch_gib=0.3,
            streamable=True,
            supports_tier3_disk=True,
            num_blocks=40,
            block_size_gib=0.33,
        ),
    )

    # 1. Resident on 24G VRAM / 32G RAM
    dec_res = evaluate_pipeline_admission(_discrete_hw(vram_gib=24.0, ram_avail_gib=32.0), stages)
    assert isinstance(dec_res, AdmissionDecision)
    assert dec_res.state == "resident"
    assert dec_res.feasible is True

    # 2. Streamed on 16G VRAM / 24G RAM (pinning allowed when enough headroom)
    dec_stream = evaluate_pipeline_admission(_discrete_hw(vram_gib=16.0, ram_avail_gib=24.0), stages)
    assert dec_stream.state == "streamed"
    assert dec_stream.feasible is True
    assert dec_stream.stage_plans[0].keep_gpu_blocks is not None
    assert dec_stream.stage_plans[0].keep_gpu_blocks > 0

    # 3. Tier-3 disk when host RAM is below streamed host weight requirement
    dec_t3 = evaluate_pipeline_admission(_discrete_hw(vram_gib=8.0, ram_avail_gib=10.0), stages)
    assert dec_t3.state == "tier3_disk"
    assert dec_t3.feasible is True
    assert dec_t3.stage_plans[0].disk_gib > 0.0

    # 4. Fail-fast when Tier-3 disabled or non-streamable stage exceeds VRAM
    with pytest.raises(OrbitBudgetExceededError) as exc_info:
        evaluate_pipeline_admission(
            _discrete_hw(vram_gib=8.0, ram_avail_gib=10.0),
            stages,
            WorkloadBudgetContract(allow_tier3_disk=False, preserve_fidelity=True),
            fail_fast=True,
        )
    assert exc_info.value.decision.state == "fail_fast"
    assert "preserve_fidelity=False" in str(exc_info.value)

    non_stream = (StageFootprint(name="text_enc_32b", weights_gib=21.0, streamable=False, supports_tier3_disk=False),)
    dec_fail = evaluate_pipeline_admission(_discrete_hw(vram_gib=12.0, ram_avail_gib=32.0), non_stream)
    assert dec_fail.state == "fail_fast"
    assert dec_fail.feasible is False


def test_progress_thrash_monitor_detects_stall_faults_and_rss_growth() -> None:
    triggered: list[int] = []
    mon = ProgressThrashMonitor(
        stall_multiplier=3.0,
        max_rss_growth_gib=2.0,
        max_major_faults_per_step=100,
        warmup_steps=1,
        on_thrash=lambda s: triggered.append(s.step),
    )
    mon._initial_rss_gib = 10.0
    s0 = mon.end_step(0, duration_s=1.0, rss_gib=10.2, major_faults=0)
    s1 = mon.end_step(1, duration_s=1.1, rss_gib=10.3, major_faults=1)
    assert s0.thrashing is False and s1.thrashing is False

    s2 = mon.end_step(2, duration_s=5.5, rss_gib=13.5, major_faults=180)
    assert s2.thrashing is True
    assert triggered == [2]
    assert "major page faults" in s2.reason
    assert "RSS growth" in s2.reason


def test_minimax_h3_runner_strict_admission_preflight(tmp_path: Path, monkeypatch) -> None:
    """MiniMaxH3Runner strict_admission=True must fail fast on OrbitBudgetExceededError without silent downgrade."""
    from orbit_x2v.dense.runner import MiniMaxH3Runner

    # Provide lightweight stubs for ComfyUI modules imported inside runner.generate
    for mod_name in (
        "folder_paths",
        "nodes",
        "comfy_extras",
        "comfy_extras.nodes_audio",
        "comfy_extras.nodes_custom_sampler",
        "comfy_extras.nodes_minimax_h3",
    ):
        m = types.ModuleType(mod_name)
        for attr in (
            "vae_decode_audio",
            "BasicGuider",
            "BasicScheduler",
            "KSamplerSelect",
            "RandomNoise",
            "SamplerCustomAdvanced",
            "MiniMaxH3ImageToVideo",
            "MiniMaxH3ReferenceToVideo",
        ):
            setattr(m, attr, object())
        monkeypatch.setitem(sys.modules, mod_name, m)

    runner = MiniMaxH3Runner(
        comfyui_root=tmp_path,
        models_dir=tmp_path,
        vram_budget_gb=4.0,
        text_encoder_mode="fidelity_32b",
        preserve_fidelity=True,
        strict_admission=True,
        device="cpu",
    )
    runner._bootstrapped = True  # skip external ComfyUI bootstrap for unit test
    with pytest.raises(OrbitBudgetExceededError, match="refusing silent downgrade"):
        runner.generate(
            prompt="test prompt",
            unet_path=tmp_path / "dummy.safetensors",
            output_mp4=tmp_path / "out.mp4",
        )

