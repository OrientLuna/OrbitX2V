#!/usr/bin/env python3
"""Comprehensive CPU unit tests for v0.5 hardware probe, recommender, model family, and LoRA plugins."""

from __future__ import annotations

import json
import struct
import sys
import types
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from orbit_x2v.backends import recommend_topology_from_snapshot  # noqa: E402
from orbit_x2v.dense.loader import (  # noqa: E402
    SVDQuantBypassLinear,
    apply_lora_to_svdquant_model,
    build_svdquant_lora_key_map,
    load_pruned_diffusion_model,
)
from orbit_x2v.plugins import (  # noqa: E402
    AcceleratorDevice,
    AcceleratorProbePlugin,
    CheckpointSignature,
    HardwareSnapshot,
    HostMemorySnapshot,
    LoRAMapperPlugin,
    ModelWorkloadSpec,
    PolicyStrategyPlugin,
    classify_hardware_topology,
    detect_model_family,
    estimate_cuda_relative_perf,
    get_builtin_workload_spec,
    inspect_safetensors_signature,
    inspect_state_dict_signature,
    list_accelerator_probes,
    list_lora_mappers,
    list_model_families,
    list_policy_strategies,
    probe_hardware,
    recommend_best_plan,
    recommend_execution_plan,
    register_accelerator_probe,
    register_lora_mapper,
    register_policy_strategy,
    unregister_accelerator_probe,
    unregister_lora_mapper,
    unregister_policy_strategy,
)


def _write_synthetic_safetensors(
    path: Path,
    tensor_specs: dict[str, tuple[str, list[int], int]],
    metadata: dict[str, str] | None = None,
) -> Path:
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata
    cursor = 0
    for name, (dtype_tok, shape, nbytes) in tensor_specs.items():
        header[name] = {
            "dtype": dtype_tok,
            "shape": shape,
            "data_offsets": [cursor, cursor + int(nbytes)],
        }
        cursor += int(nbytes)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as fd:
        fd.write(struct.pack("<Q", len(hdr_bytes)))
        fd.write(hdr_bytes)
        if cursor > 0 and cursor <= 4096:
            fd.write(b"\x00" * cursor)
    return path


def _make_dev(
    idx: int,
    *,
    vram_gib: float,
    arch: tuple[int, int] = (8, 9),
    sm_count: int = 68,
    is_uma: bool = False,
    fp8: bool = True,
    backend: str = "cuda",
    vendor: str = "nvidia",
) -> AcceleratorDevice:
    return AcceleratorDevice(
        vendor=vendor,
        backend=backend,
        index=idx,
        name=f"Accelerator-{idx}",
        vram_total_gib=vram_gib,
        vram_free_gib=max(0.0, vram_gib - 0.5),
        is_unified_memory=is_uma,
        arch_version=arch,
        fp8_supported=fp8,
        bf16_supported=arch >= (8, 0),
        nvfp4_supported=arch >= (10, 0),
        sm_count=sm_count,
        relative_perf_score=estimate_cuda_relative_perf(arch, sm_count, is_unified_memory=is_uma),
        interconnect="unified" if is_uma else "pcie",
    )


def _make_hw(
    devices: list[AcceleratorDevice],
    *,
    ram_total_gib: float = 64.0,
    ram_avail_gib: float = 48.0,
    cgroup_avail_gib: float | None = None,
    p2p_matrix: tuple[tuple[bool, ...], ...] | None = None,
) -> HardwareSnapshot:
    eff = min(ram_avail_gib, cgroup_avail_gib) if cgroup_avail_gib is not None else ram_avail_gib
    kind, reason = classify_hardware_topology(devices)
    return HardwareSnapshot(
        backend=devices[0].backend if devices else "cpu",
        vendor=devices[0].vendor if devices else "generic",
        topology_kind=kind,
        devices=tuple(devices),
        host=HostMemorySnapshot(
            ram_total_gib=ram_total_gib,
            ram_available_gib=ram_avail_gib,
            cgroup_available_gib=cgroup_avail_gib,
            effective_available_gib=eff,
            cpu_count_logical=16,
        ),
        p2p_matrix=p2p_matrix,
        heterogeneity_reason=reason,
        probe_plugin="test_mock",
    )


def test_accelerator_probe_registry_and_custom_npu_plugin() -> None:
    probes = list_accelerator_probes()
    assert {"cuda", "rocm", "mps", "cpu"} <= set(probes)

    class _MockNpuProbe(AcceleratorProbePlugin):
        name = "mock_npu"
        vendor = "custom_silicon"
        backend = "npu"
        priority = 120

        def is_available(self) -> bool:
            return True

        def probe(self, *, measure_bandwidth: bool = False, device_indices=None) -> HardwareSnapshot:
            dev = _make_dev(0, vram_gib=32.0, arch=(2, 0), sm_count=64, fp8=False, backend="npu", vendor="custom_silicon")
            return _make_hw([dev])

    register_accelerator_probe(_MockNpuProbe())
    try:
        snap = probe_hardware(preferred_backend="mock_npu")
        assert snap.backend == "npu"
        assert snap.vendor == "custom_silicon"
        assert snap.topology_kind == "single_discrete"
        assert len(snap.devices) == 1
    finally:
        assert unregister_accelerator_probe("mock_npu") is True
        assert "mock_npu" not in list_accelerator_probes()


def test_topology_classification_all_modes() -> None:
    assert classify_hardware_topology([])[0] == "cpu_only"
    assert classify_hardware_topology([_make_dev(0, vram_gib=16.0)])[0] == "single_discrete"
    assert classify_hardware_topology([_make_dev(0, vram_gib=121.6, arch=(12, 1), is_uma=True)])[0] == "single_uma"

    # Homogeneous dual GPUs
    hom_kind, _ = classify_hardware_topology([
        _make_dev(0, vram_gib=24.0, arch=(8, 9), sm_count=128),
        _make_dev(1, vram_gib=24.0, arch=(8, 9), sm_count=128),
    ])
    assert hom_kind == "multi_homogeneous"

    # Heterogeneous by both compute & VRAM (e.g. 10 GiB + 24 GiB mixed arch)
    het_vram_kind, het_reason_1 = classify_hardware_topology([
        _make_dev(0, vram_gib=10.0, arch=(8, 6), sm_count=68, fp8=False),
        _make_dev(1, vram_gib=24.0, arch=(8, 6), sm_count=80, fp8=False),
    ])
    assert het_vram_kind == "multi_heterogeneous"
    assert "VRAM asymmetry" in het_reason_1

    # Heterogeneous by compute asymmetry even when VRAM is identical (e.g. same VRAM, half SM / older arch)
    het_cmp_kind, het_reason_2 = classify_hardware_topology([
        _make_dev(0, vram_gib=24.0, arch=(8, 9), sm_count=128, fp8=True),
        _make_dev(1, vram_gib=24.0, arch=(7, 5), sm_count=48, fp8=False),
    ])
    assert het_cmp_kind == "multi_heterogeneous"
    assert "compute asymmetry" in het_reason_2 or "architecture mismatch" in het_reason_2


def test_recommender_across_hardware_tiers_and_heterogeneity() -> None:
    wl_576 = get_builtin_workload_spec("minimax_h3_svdq_576p")
    wl_1080 = get_builtin_workload_spec("minimax_h3_svdq_1080p")
    wl_int8 = get_builtin_workload_spec("minimax_h3_int8_pruned")
    wl_moe = get_builtin_workload_spec("lingbot_moe_30b")

    # 1. Discrete 8G -> block streaming keeps peak < 8G
    rec_8g = recommend_best_plan(_make_hw([_make_dev(0, vram_gib=8.0, sm_count=28)]), wl_576)
    assert rec_8g.feasible is True
    assert rec_8g.paradigm == "discrete_block_stream"
    assert rec_8g.recommended_config["keep_gpu_blocks"] < 20
    assert rec_8g.recommended_config["step_cache_thresh"] == 0.0
    assert rec_8g.estimated_peak_vram_gib <= 8.0

    # 2. Discrete 12G -> analytical partial GPU cache (< 50 blocks)
    rec_12g = recommend_best_plan(_make_hw([_make_dev(0, vram_gib=12.0, sm_count=36)]), wl_576)
    assert rec_12g.feasible is True
    assert rec_12g.paradigm == "discrete_block_stream"
    assert 0 < rec_12g.recommended_config["keep_gpu_blocks"] < 50

    # 3. Discrete 16G -> 576P resident (50/50), 1080P streamed (<50), zero OOM
    hw_16g = _make_hw([_make_dev(0, vram_gib=15.5, arch=(12, 0), sm_count=36)])
    rec_16g_576 = recommend_best_plan(hw_16g, wl_576)
    assert rec_16g_576.paradigm == "discrete_resident_staged"
    assert rec_16g_576.recommended_config["keep_gpu_blocks"] == 50
    assert rec_16g_576.recommended_config["sage_fp8_attention"] is True

    rec_16g_1080 = recommend_best_plan(hw_16g, wl_1080)
    assert rec_16g_1080.paradigm == "discrete_block_stream"
    assert rec_16g_1080.recommended_config["keep_gpu_blocks"] < 50
    assert rec_16g_1080.estimated_peak_vram_gib < 15.5

    # 4. Tight cgroup RAM guards against host pin & parallel mmap OOM
    hw_tight = _make_hw([_make_dev(0, vram_gib=15.5)], ram_total_gib=64.0, ram_avail_gib=40.0, cgroup_avail_gib=12.0)
    rec_tight = recommend_best_plan(hw_tight, wl_576)
    assert rec_tight.recommended_config["pin_memory"] is False
    assert rec_tight.recommended_config["parallel_mmap_copy"] is False
    assert any("cgroup" in w.lower() or "tight" in w.lower() for w in rec_tight.warnings)

    # 5. Large UMA (121.6 GiB) vs small UMA (24 GiB)
    hw_uma_big = _make_hw([_make_dev(0, vram_gib=121.6, arch=(12, 1), sm_count=48, is_uma=True)], ram_total_gib=121.6, ram_avail_gib=105.0)
    rec_uma_dense = recommend_best_plan(hw_uma_big, wl_576)
    assert rec_uma_dense.paradigm == "uma_resident"
    assert rec_uma_dense.recommended_config["resident"] is True
    assert rec_uma_dense.recommended_config["offload"] is False

    rec_uma_moe = recommend_best_plan(hw_uma_big, wl_moe)
    assert rec_uma_moe.paradigm == "uma_resident"
    assert rec_uma_moe.recommended_config["gpu_cache_slots"] == 6144
    assert rec_uma_moe.recommended_config["pinned_ram_slots"] == 0

    hw_uma_small = _make_hw([_make_dev(0, vram_gib=24.0, arch=(8, 7), sm_count=16, is_uma=True, fp8=False)], ram_total_gib=24.0, ram_avail_gib=20.0)
    rec_uma_small = recommend_best_plan(hw_uma_small, wl_576)
    assert rec_uma_small.paradigm == "uma_staged_resident"
    assert rec_uma_small.recommended_config["stage_isolated"] is True

    # 6. Homogeneous dual 24G -> DP for 576P, PP for 19.6G INT8 model, and topology adapter check
    hw_hom_24g = _make_hw([
        _make_dev(0, vram_gib=24.0, arch=(8, 9), sm_count=128),
        _make_dev(1, vram_gib=24.0, arch=(8, 9), sm_count=128),
    ])
    rec_hom_576 = recommend_best_plan(hw_hom_24g, wl_576)
    assert rec_hom_576.paradigm == "multi_gpu_homogeneous_dp"
    assert rec_hom_576.recommended_config["dp_replicas"] == 2

    rec_hom_int8 = recommend_best_plan(hw_hom_24g, wl_int8)
    assert rec_hom_int8.paradigm == "multi_gpu_homogeneous_pp"
    assert len(rec_hom_int8.recommended_config["device_assignments"]) == 2
    assert recommend_topology_from_snapshot(hw_hom_24g, workload="h3_576p").dp_replicas == 2

    # 7. Heterogeneous dual GPU (e.g. 10 GiB fast arch vs 24 GiB compute/VRAM mismatch)
    hw_het = _make_hw([
        _make_dev(0, vram_gib=10.0, arch=(8, 6), sm_count=68, fp8=False),
        _make_dev(1, vram_gib=24.0, arch=(8, 0), sm_count=80, fp8=False),
    ])
    plans_het = recommend_execution_plan(hw_het, wl_576)
    assert plans_het[0].feasible is True
    assert plans_het[0].paradigm in ("multi_gpu_heterogeneous_stage_split", "multi_gpu_heterogeneous_weighted_pp")
    assert plans_het[0].recommended_config.get("avoid_symmetric_collective") is True

    # Weighted PP when 1 card cannot fit large 19.6G INT8 model resident
    best_het_int8 = recommend_best_plan(hw_het, wl_int8)
    assert best_het_int8.paradigm == "multi_gpu_heterogeneous_weighted_pp"
    assigns = best_het_int8.recommended_config["device_assignments"]
    assert sum(a["unit_range"][1] - a["unit_range"][0] for a in assigns) == wl_int8.num_blocks

    # 8. CPU fallback
    rec_cpu = recommend_best_plan(_make_hw([]), wl_576)
    assert rec_cpu.feasible is False and rec_cpu.oom_risk == "infeasible"


def test_custom_policy_strategy_plugin() -> None:
    class _MockCustomPolicy(PolicyStrategyPlugin):
        name = "test_custom_policy"
        priority = 200

        def supports(self, hw: HardwareSnapshot, workload: ModelWorkloadSpec) -> bool:
            return True

        def evaluate(self, hw: HardwareSnapshot, workload: ModelWorkloadSpec):
            from orbit_x2v.plugins import ExecutionRecommendation

            return [
                ExecutionRecommendation(
                    strategy_name=self.name,
                    paradigm="custom_plugin_override",
                    feasible=True,
                    oom_risk="low",
                    score=999.0,
                    estimated_peak_vram_gib=5.0,
                    estimated_peak_ram_gib=10.0,
                    recommended_config={"custom": True},
                    reasons=["Triggered custom PolicyStrategyPlugin"],
                )
            ]

    register_policy_strategy(_MockCustomPolicy())
    try:
        assert "test_custom_policy" in list_policy_strategies()
        rec = recommend_best_plan(_make_hw([_make_dev(0, vram_gib=16.0)]), get_builtin_workload_spec("minimax_h3_svdq_576p"))
        assert rec.paradigm == "custom_plugin_override"
    finally:
        assert unregister_policy_strategy("test_custom_policy") is True


def test_structural_model_family_detection_ignores_filename(tmp_path: Path) -> None:
    # Arbitrary filename (must NOT depend on filename or SHA256)
    h3_file = _write_synthetic_safetensors(
        tmp_path / "totally_unrelated_name_v99.safetensors",
        {
            "model.diffusion_model.token_refiner.blocks.0.attn.qkv_proj.weight": ("BF16", [6144, 2048], 64),
            "model.diffusion_model.blocks.0.attn.qkv_proj.weight": ("I8", [6144, 2048], 64),
            "model.diffusion_model.blocks.0.mlp.fc1.weight": ("I8", [14336, 2048], 64),
            "model.diffusion_model.blocks.1.mlp.fc1.weight": ("I8", [17920, 2048], 64),
            "model.diffusion_model.blocks.0.mlp.fc1.lora_A": ("BF16", [16, 2048], 32),
            "model.diffusion_model.blocks.0.mlp.fc1.lora_B": ("BF16", [14336, 16], 32),
        },
        metadata={"custom_tag": "my_finetune"},
    )
    sig_h3 = inspect_safetensors_signature(h3_file)
    fam_h3, conf_h3 = detect_model_family(sig_h3)
    assert fam_h3.family_id == "minimax_h3_dense"
    assert conf_h3 > 0.9
    assert sig_h3.has_svdquant_bypass is True
    assert sig_h3.has_heterogeneous_blocks is True
    assert fam_h3.detect_subvariant(sig_h3) == "pruned_svdquant"

    # MoE checkpoint with arbitrary filename
    moe_file = _write_synthetic_safetensors(
        tmp_path / "random_weights_123.safetensors",
        {
            "blocks.0.self_attn.q.weight": ("BF16", [2048, 2048], 64),
            "blocks.0.cross_attn.k.weight": ("BF16", [2048, 2048], 64),
            "blocks.47.ffn.experts.0.w1.weight": ("U8", [768, 2048], 64),
        },
    )
    sig_moe = inspect_safetensors_signature(moe_file)
    fam_moe, conf_moe = detect_model_family(sig_moe)
    assert fam_moe.family_id == "lingbot_moe"
    assert conf_moe > 0.8

    # Completely third-party / custom fine-tuned DiT falls back cleanly to generic_dit
    third_party_file = _write_synthetic_safetensors(
        tmp_path / "third_party_dream_dit.safetensors",
        {
            "layers.0.attention.wqkv.weight": ("F8_E4M3", [3072, 1024], 128),
            "layers.11.feed_forward.w1.weight": ("F8_E4M3", [4096, 1024], 128),
        },
    )
    sig_tp = inspect_safetensors_signature(third_party_file)
    fam_tp, _ = detect_model_family(sig_tp)
    assert fam_tp.family_id == "generic_dit"
    assert sig_tp.num_blocks == 12
    assert "fp8" in sig_tp.quant_formats
    spec_tp = fam_tp.build_workload_spec(sig_tp)
    assert spec_tp.family_id == "generic_dit" and spec_tp.num_blocks == 12


def test_preload_w3a8_header_unpack_fails_fast(tmp_path: Path, monkeypatch) -> None:
    """Regression test: loader must unpack read_safetensors_header() tuple BEFORE full file read."""
    ckpt = _write_synthetic_safetensors(
        tmp_path / "custom_w3a8_model.safetensors",
        {"blocks.0.mlp.fc1.weight": ("I8", [16, 16], 16)},
        metadata={
            "_quantization_metadata": json.dumps({"layers": {"blocks.0.mlp.fc1": {"format": "w3a8_int8"}}})
        },
    )
    monkeypatch.setitem(sys.modules, "comfy", types.ModuleType("comfy"))
    monkeypatch.setitem(sys.modules, "comfy.model_detection", types.ModuleType("comfy.model_detection"))
    monkeypatch.setitem(sys.modules, "comfy.model_management", types.ModuleType("comfy.model_management"))
    monkeypatch.setitem(sys.modules, "comfy.model_patcher", types.ModuleType("comfy.model_patcher"))
    monkeypatch.setitem(sys.modules, "comfy.ops", types.ModuleType("comfy.ops"))
    monkeypatch.setitem(sys.modules, "comfy.storage", types.ModuleType("comfy.storage"))
    utils_mod = types.ModuleType("comfy.utils")
    utils_mod.load_torch_file = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should fail before loading full file!"))
    monkeypatch.setitem(sys.modules, "comfy.utils", utils_mod)

    qops_mod = types.ModuleType("comfy.quant_ops")
    qops_mod.QUANT_ALGOS = {"float8_e4m3fn": object()}
    monkeypatch.setitem(sys.modules, "comfy.quant_ops", qops_mod)

    with pytest.raises(RuntimeError, match="w3a8_int8"):
        load_pruned_diffusion_model(ckpt)


def test_custom_lora_mapper_plugin_on_third_party_naming() -> None:
    assert {"generic_native", "minimax_h3_diffusers", "generic_fused_qkv"} <= set(list_lora_mappers())
    assert "generic_dit" in list_model_families()

    dm = torch.nn.Module()
    dm.layers = torch.nn.ModuleList([torch.nn.Module()])
    base_lin = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
    dm.layers[0].proj = SVDQuantBypassLinear(base_lin, scale=1.0)

    class _CustomThirdPartyMapper(LoRAMapperPlugin):
        name = "test_thirdparty_alias"
        priority = 200

        def build_key_map(self, dm_mod, targets):
            return {"vendor_x.blk0.my_proj": ("layers.0.proj", None, False)}

    register_lora_mapper(_CustomThirdPartyMapper())
    try:
        kmap = build_svdquant_lora_key_map(dm)
        assert "vendor_x.blk0.my_proj" in kmap

        torch.manual_seed(7)
        a = torch.randn(4, 16, dtype=torch.bfloat16)
        b = torch.randn(16, 4, dtype=torch.bfloat16)
        x = torch.randn(2, 5, 16, dtype=torch.bfloat16)
        with torch.inference_mode():
            y_before = dm.layers[0].proj(x).clone()
            rep = apply_lora_to_svdquant_model(
                dm,
                {"vendor_x.blk0.my_proj.lora_A.weight": a, "vendor_x.blk0.my_proj.lora_B.weight": b},
                strength_model=0.5,
            )
            y_after = dm.layers[0].proj(x)
        assert rep.matched_keys == 1 and rep.unmatched_keys == []
        expected = y_before + 0.5 * ((x @ a.t()) @ b.t())
        assert torch.allclose(y_after, expected, atol=1e-2, rtol=1e-2)
    finally:
        assert unregister_lora_mapper("test_thirdparty_alias") is True


def test_cli_probe_command_cpu_and_synthetic_ckpt(tmp_path: Path, capsys) -> None:
    from orbit_x2v.cli import _cmd_probe

    ckpt = _write_synthetic_safetensors(
        tmp_path / "arbitrary_user_ckpt.safetensors",
        {
            "token_refiner.blocks.0.attn.qkv_proj.weight": ("BF16", [6144, 2048], 64),
            "blocks.0.attn.qkv_proj.weight": ("I8", [6144, 2048], 64),
            "blocks.0.mlp.fc1.weight": ("I8", [14336, 2048], 64),
        },
    )

    class _Args:
        model = str(ckpt)
        width = 1024
        height = 576
        frames = 124
        backend = "cpu"
        measure_bandwidth = False
        human = False
        scan_dir = None
        run_tests = False

    _cmd_probe(_Args())
    out = json.loads(capsys.readouterr().out)
    assert out["hardware"]["topology_kind"] == "cpu_only"
    assert out["checkpoint_inspection"]["detected_family"] == "minimax_h3_dense"
    assert "minimax_h3_dense" in list(out["recommendations"].keys())[0]


def test_cli_probe_scan_dir_and_verify16g_removed(tmp_path: Path, capsys) -> None:
    from orbit_x2v.cli import _cmd_probe

    assert (REPO_ROOT / "scripts/verify_16g.py").exists() is False

    _write_synthetic_safetensors(
        tmp_path / "arbitrary_user_ckpt.safetensors",
        {
            "token_refiner.blocks.0.attn.qkv_proj.weight": ("BF16", [6144, 2048], 64),
            "blocks.0.attn.qkv_proj.weight": ("I8", [6144, 2048], 64),
            "blocks.0.mlp.fc1.weight": ("I8", [14336, 2048], 64),
        },
    )
    sub_dir = tmp_path / "custom"
    sub_dir.mkdir()
    _write_synthetic_safetensors(
        sub_dir / "third_party_model.safetensors",
        {
            "layers.0.attention.wqkv.weight": ("F8_E4M3", [3072, 1024], 128),
            "layers.7.feed_forward.w1.weight": ("F8_E4M3", [4096, 1024], 128),
        },
    )

    class _ScanArgs:
        model = "all"
        width = None
        height = None
        frames = None
        backend = "cpu"
        measure_bandwidth = False
        human = False
        scan_dir = str(tmp_path)
        run_tests = False

    _cmd_probe(_ScanArgs())
    out = json.loads(capsys.readouterr().out)
    scanned = out["scanned_checkpoints"]
    assert len(scanned) == 2
    by_rel = {item["rel_path"]: item for item in scanned}
    assert by_rel["arbitrary_user_ckpt.safetensors"]["detected_family"] == "minimax_h3_dense"
    assert by_rel["custom/third_party_model.safetensors"]["detected_family"] == "generic_dit"
    assert by_rel["custom/third_party_model.safetensors"]["best_plan"] is not None


def test_step_cache_vram_headroom_gate() -> None:
    from orbit_x2v.plugins import estimate_latent_tokens, estimate_step_cache_vram_gib

    # Tight resident margin: model fits resident without StepCache, but StepCache would push headroom < 1.2 GiB
    wl_tight = ModelWorkloadSpec(
        family_id="generic_dit",
        variant="custom",
        arch_type="dense_dit",
        unet_size_gib=10.1,
        num_blocks=50,
        width=1024,
        height=576,
        num_frames=124,
        supports_step_cache=True,
    )
    hw_15_5 = _make_hw([_make_dev(0, vram_gib=15.5, sm_count=36)])
    rec_tight = recommend_best_plan(hw_15_5, wl_tight)
    assert rec_tight.paradigm == "discrete_resident_staged"
    assert rec_tight.recommended_config["step_cache_thresh"] == 0.0
    assert any("StepCache" in w for w in rec_tight.warnings)

    # Roomy margin: StepCache is enabled and its buffer is reflected in estimated_peak_vram_gib
    hw_24 = _make_hw([_make_dev(0, vram_gib=24.0, sm_count=80)])
    rec_roomy = recommend_best_plan(hw_24, wl_tight)
    sc_gib = estimate_step_cache_vram_gib(estimate_latent_tokens(1024, 576, 124))
    assert rec_roomy.recommended_config["step_cache_thresh"] == 0.08
    assert rec_roomy.estimated_peak_vram_gib >= round(10.1 + sc_gib, 1)


def test_community_h3_derivatives_and_h3_image_detection(tmp_path: Path) -> None:
    from orbit_x2v.plugins import H3_TEXT_ENCODER_PROFILES, H3_VAE_PROFILES

    assert H3_TEXT_ENCODER_PROFILES["qwen35_9b_te_pk"]["size_gib"] == 6.8
    assert H3_VAE_PROFILES["h3_vae_mt"]["size_gib"] == 4.9

    # 1. Sulphur-3 (asym_w4a8_int8)
    s3_ckpt = _write_synthetic_safetensors(
        tmp_path / "s3_w4a8_mock.safetensors",
        {
            "token_refiner.blocks.0.attn.qkv_proj.weight": ("BF16", [21504, 5376], 64),
            "blocks.0.attn.qkv_proj.weight": ("I8", [21504, 5376], 64),
            "blocks.0.mlp.fc1.weight": ("I8", [28672, 5376], 64),
        },
        metadata={"quantization": "asym_w4a8_int8"},
    )
    sig_s3 = inspect_safetensors_signature(s3_ckpt)
    fam_s3, _ = detect_model_family(sig_s3)
    assert fam_s3.family_id == "minimax_h3_dense"
    assert fam_s3.detect_subvariant(sig_s3) == "w4a8"

    # 2. MATLOWAI / Singularity v2 (int8_convrot + adaln_t_table)
    mat_ckpt = _write_synthetic_safetensors(
        tmp_path / "fused_turbo_convrot_mock.safetensors",
        {
            "adaln_t_table": ("BF16", [1025, 3072], 64),
            "token_refiner.blocks.0.attn.qkv_proj.weight": ("BF16", [21504, 5376], 64),
            "blocks.0.attn.qkv_proj.weight": ("I8", [21504, 5376], 64),
            "blocks.0.attn.qkv_proj.weight_scale": ("F32", [21504, 1], 64),
            "blocks.0.attn.qkv_proj.comfy_quant": ("U8", [64], 64),
            "blocks.0.mlp.fc1.weight": ("I8", [28672, 5376], 64),
        },
    )
    sig_mat = inspect_safetensors_signature(mat_ckpt)
    fam_mat, _ = detect_model_family(sig_mat)
    assert fam_mat.family_id == "minimax_h3_dense"
    assert "int8_convrot" in sig_mat.quant_formats
    assert "adaln_curve_grid" in sig_mat.quant_formats
    assert fam_mat.detect_subvariant(sig_mat) == "int8_convrot"

    # 3. l1ngzi 16G-HiFi (mixed BF16 + ConvRot INT8 + adaln_t_table)
    hifi_ckpt = _write_synthetic_safetensors(
        tmp_path / "hifi_mixed_mock.safetensors",
        {
            "adaln_t_table": ("BF16", [1025, 3072], 64),
            "token_refiner.blocks.0.attn.qkv_proj.weight": ("BF16", [21504, 5376], 64),
            "blocks.0.attn.qkv_proj.weight": ("BF16", [21504, 5376], 64),
            "blocks.0.mlp.fc1.weight": ("I8", [28672, 5376], 64),
            "blocks.0.mlp.fc1.weight_scale": ("F32", [28672, 1], 64),
        },
        metadata={
            "h3_quantization": "rank-16 AdaLN curve + FL2VA-native direction-selected BF16/native ConvRot-INT8 W8A8",
            "h3_int8_linear_count": "127",
            "h3_bf16_linear_count": "73",
            "h3_adaln_grid_size": "1025",
        },
    )
    sig_hifi = inspect_safetensors_signature(hifi_ckpt)
    fam_hifi, _ = detect_model_family(sig_hifi)
    assert fam_hifi.family_id == "minimax_h3_dense"
    assert "adaln_curve_grid" in sig_hifi.quant_formats
    assert fam_hifi.detect_subvariant(sig_hifi) == "hifi_mixed_bf16_int8_convrot"

    # 4. MiniMax-H3-Image (explicit pdd_sigmas / no audio stream)
    img_ckpt = _write_synthetic_safetensors(
        tmp_path / "h3_image_mock.safetensors",
        {
            "adaln_t_table": ("BF16", [1025, 3072], 64),
            "token_refiner.blocks.0.attn.qkv_proj.weight": ("BF16", [21504, 5376], 64),
            "blocks.0.attn.qkv_proj.weight": ("I8", [21504, 5376], 64),
            "blocks.0.attn.qkv_proj.weight_scale": ("F32", [21504, 1], 64),
            "final_layer.video_out.weight": ("BF16", [96, 5376], 64),
        },
        metadata={
            "config": json.dumps({"transformer": {"pdd_steps": 6, "pdd_sigmas": [1.0, 0.5, 0.0]}}),
        },
    )
    sig_img = inspect_safetensors_signature(img_ckpt)
    fam_img, conf_img = detect_model_family(sig_img)
    assert fam_img.family_id == "minimax_h3_image"
    assert conf_img > 0.95
    wl_img = fam_img.build_workload_spec(sig_img, te_profile="qwen35_9b_te_pk")
    assert wl_img.num_frames == 1
    assert wl_img.audio_vae_size_gib == 0.0
    assert wl_img.text_encoder_size_gib == 6.8


def test_p0_p1_remediation_cgroup_moe_honesty_registry_and_selftest(tmp_path: Path, monkeypatch) -> None:
    from orbit_x2v._selftest import run_selftest
    from orbit_x2v.cli import _cmd_run
    from orbit_x2v.hardware import HardwareProfile, auto_tune_plan, read_cgroup_available_mb
    from orbit_x2v.plugins import get_builtin_workload_spec, inspect_safetensors_signature
    from orbit_x2v.plugins.recommender import recommend_best_plan

    # 1. Nested cgroup v2 parent limit + inactive_file + cgroup v1 fallback
    cg2_root = tmp_path / "cg2"
    leaf = cg2_root / "parent.slice" / "leaf.scope"
    leaf.mkdir(parents=True)
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/parent.slice/leaf.scope\n", encoding="utf-8")
    (cg2_root / "parent.slice" / "memory.max").write_text(str(20 * 1024 * 1024), encoding="utf-8")
    (cg2_root / "parent.slice" / "memory.current").write_text(str(12 * 1024 * 1024), encoding="utf-8")
    (cg2_root / "parent.slice" / "memory.stat").write_text(f"inactive_file {2 * 1024 * 1024}\n", encoding="utf-8")
    (leaf / "memory.max").write_text("max\n", encoding="utf-8")
    (leaf / "memory.current").write_text(str(4 * 1024 * 1024), encoding="utf-8")
    # Effective parent usage = 12 - 2 = 10 MiB -> avail = 20 - 10 = 10.0 MiB
    assert read_cgroup_available_mb(proc_cgroup_path=proc_cg, cgroup_v2_root=cg2_root, cgroup_v1_root=tmp_path / "none") == 10.0

    # cgroup v1 fallback
    proc_cg1 = tmp_path / "proc_cgroup1"
    proc_cg1.write_text("4:memory:/job1\n", encoding="utf-8")
    cg1_job = tmp_path / "cg1" / "job1"
    cg1_job.mkdir(parents=True)
    (cg1_job / "memory.limit_in_bytes").write_text(str(16 * 1024 * 1024), encoding="utf-8")
    (cg1_job / "memory.usage_in_bytes").write_text(str(6 * 1024 * 1024), encoding="utf-8")
    (cg1_job / "memory.stat").write_text(f"total_inactive_file {2 * 1024 * 1024}\n", encoding="utf-8")
    assert read_cgroup_available_mb(proc_cgroup_path=proc_cg1, cgroup_v2_root=tmp_path / "no2", cgroup_v1_root=tmp_path / "cg1") == 12.0

    # 2. LingBot Tier-3 honesty (never claim Tier-3 NVMe is feasible under tight RAM)
    hw_tight = _make_hw([_make_dev(0, vram_gib=16.0, sm_count=36)], ram_total_gib=20.0, ram_avail_gib=18.0)
    rec_moe = recommend_best_plan(hw_tight, get_builtin_workload_spec("lingbot_moe_30b"))
    assert rec_moe.feasible is False
    assert any("host RAM" in w or "Tier-3" in w for w in rec_moe.warnings)
    plan_disc = auto_tune_plan(
        HardwareProfile("GPU", 0, 16384.0, 20480.0, 12000.0),
        vram_budget_gb=16.0,
        backbone_mb=8500.0,
        expert_size_mb=5.8,
        num_layers=48,
        experts_per_layer=128,
        uma_resident=False,
    )
    assert plan_disc.disk_cold_slots > 0 and plan_disc.enable_tier3_disk is False

    # 3. Tight RAM fails Dense host check & narrow aux GPU fails Heterogeneous split
    rec_dense_tight = recommend_best_plan(
        _make_hw([_make_dev(0, vram_gib=16.0, sm_count=36)], ram_total_gib=12.0, ram_avail_gib=10.0),
        get_builtin_workload_spec("minimax_h3_svdq_576p"),
    )
    assert rec_dense_tight.feasible is False

    hw_het_small_aux = _make_hw(
        [_make_dev(0, vram_gib=24.0, sm_count=100, arch=(8, 9)), _make_dev(1, vram_gib=8.0, sm_count=28, arch=(8, 6))]
    )
    recs_het = recommend_execution_plan(hw_het_small_aux, get_builtin_workload_spec("minimax_h3_svdq_576p"))
    split_rec = next(r for r in recs_het if r.paradigm == "multi_gpu_heterogeneous_stage_split")
    assert split_rec.feasible is False

    # 4. Audio-stripped H3 video stays minimax_h3_dense (not minimax_h3_image); Wan2.2 + multi-shard index.json work
    vid_no_audio = _write_synthetic_safetensors(
        tmp_path / "vid_no_audio.safetensors",
        {
            "token_refiner.blocks.0.attn.qkv_proj.weight": ("BF16", [21504, 5376], 64),
            "blocks.0.attn.qkv_proj.weight": ("BF16", [21504, 5376], 64),
            "final_layer.video_out.weight": ("BF16", [96, 5376], 64),
        },
    )
    fam_vna, _ = detect_model_family(inspect_safetensors_signature(vid_no_audio))
    assert fam_vna.family_id == "minimax_h3_dense"

    wan_ckpt = _write_synthetic_safetensors(
        tmp_path / "wan22.safetensors",
        {
            "blocks.0.self_attn.q.weight": ("BF16", [5120, 5120], 64),
            "blocks.29.cross_attn.k.weight": ("BF16", [5120, 5120], 64),
        },
    )
    fam_wan, _ = detect_model_family(inspect_safetensors_signature(wan_ckpt))
    assert fam_wan.family_id == "wan22_dense"

    # Sharded index.json + non-DiT filtering
    s_dir = tmp_path / "sharded_moe"
    s_dir.mkdir()
    _write_synthetic_safetensors(s_dir / "part1.safetensors", {"blocks.0.self_attn.q.weight": ("BF16", [64, 64], 128)})
    _write_synthetic_safetensors(s_dir / "part2.safetensors", {"blocks.45.ffn.experts.w1": ("U8", [128, 64], 128)})
    idx_p = s_dir / "model.safetensors.index.json"
    idx_p.write_text(
        json.dumps({"weight_map": {"blocks.0.self_attn.q.weight": "part1.safetensors", "blocks.45.ffn.experts.w1": "part2.safetensors"}}),
        encoding="utf-8",
    )
    sig_sh = inspect_safetensors_signature(idx_p)
    assert sig_sh.num_blocks == 46 and detect_model_family(sig_sh)[0].family_id == "lingbot_moe"

    llm_ckpt = _write_synthetic_safetensors(
        tmp_path / "text_enc.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": ("BF16", [64, 64], 64), "model.embed_tokens.weight": ("BF16", [64, 64], 64)},
    )
    fam_llm, conf_llm = detect_model_family(inspect_safetensors_signature(llm_ckpt))
    assert fam_llm.family_id == "generic_dit" and conf_llm == 0.0

    # 5. CLI mismatched preset guard + in-package self-test
    import pytest as _pytest

    class _RunArgs:
        preset = "configs/magi2_dual_pp2_48g_stepcache.json"

    with _pytest.raises(ValueError, match="MAGI-2"):
        _cmd_run(_RunArgs())

    st_res = run_selftest()
    assert st_res["passed"] is True


def test_round3_rocm_fp8_probe_recommender_and_cli_probe(monkeypatch, tmp_path) -> None:
    import types
    import torch
    from orbit_x2v.cli import _scan_safetensors_dir
    from orbit_x2v.plugins.hardware_probe import RocmProbePlugin

    # 1. RocmProbePlugin excludes RDNA3 (11,0) from FP8, enables CDNA3 (9,4 -> e4m3fnuz) and RDNA4 (12,0 -> e4m3fn)
    fake_props = {
        0: types.SimpleNamespace(name="Radeon RX 7900 XTX", major=11, minor=0, multi_processor_count=96, total_memory=24 * (1024**3), integrated=False),
        1: types.SimpleNamespace(name="AMD Instinct MI300X", major=9, minor=4, multi_processor_count=304, total_memory=192 * (1024**3), integrated=False),
        2: types.SimpleNamespace(name="Radeon RDNA4", major=12, minor=0, multi_processor_count=64, total_memory=16 * (1024**3), integrated=False),
    }
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: fake_props[idx])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda idx: (fake_props[idx].total_memory, fake_props[idx].total_memory))
    snap = RocmProbePlugin().probe(measure_bandwidth=False)
    assert snap.devices[0].fp8_supported is False and snap.devices[0].fp8_dtype is None
    assert snap.devices[1].fp8_supported is True and snap.devices[1].fp8_dtype == "float8_e4m3fnuz"
    assert snap.devices[2].fp8_supported is True and snap.devices[2].fp8_dtype == "float8_e4m3fn"

    # 2. UmaResidentStrategy emits truthful uma_staged_resident under cgroup-constrained UMA
    hw_small_uma = _make_hw(
        [_make_dev(0, vram_gib=128.0, sm_count=40, is_uma=True)],
        ram_total_gib=128.0,
        ram_avail_gib=100.0,
        cgroup_avail_gib=24.0,
    )
    recs_uma = recommend_execution_plan(hw_small_uma, get_builtin_workload_spec("minimax_h3_svdq_576p"))
    uma_rec = next(r for r in recs_uma if r.strategy_name == "uma_resident")
    assert uma_rec.paradigm == "uma_staged_resident"
    assert uma_rec.recommended_config["runtime_paradigm"] == "uma_staged_resident"

    # 3. _scan_safetensors_dir classifies non-DiT auxiliary safetensors with best_plan=None
    scan_dir = tmp_path / "scan_aux"
    scan_dir.mkdir()
    _write_synthetic_safetensors(
        scan_dir / "text_enc.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": ("BF16", [64, 64], 64), "model.embed_tokens.weight": ("BF16", [64, 64], 64)},
    )
    entries = _scan_safetensors_dir(scan_dir, hw=hw_small_uma, width=None, height=None, frames=None)
    assert len(entries) == 1
    assert entries[0]["asset_role"] == "non_dit_auxiliary"
    assert entries[0]["best_plan"] is None


def test_round4_mi350_rocm_vendor_gate_and_lingbot_defer_gpu(monkeypatch) -> None:
    import inspect
    import types
    import torch
    from orbit_x2v.adapters.lingbot import LingBotMoEAdapter
    from orbit_x2v.plugins.hardware_probe import RocmProbePlugin

    # 1. MI350 (9,5) reports OCP float8_e4m3fn, and ROCm never gets recommended sage_fp8_attention=True
    mi350 = types.SimpleNamespace(
        name="AMD Instinct MI350X", major=9, minor=5, multi_processor_count=304, total_memory=288 * (1024**3), integrated=False
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: mi350)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _idx: (mi350.total_memory, mi350.total_memory))
    snap = RocmProbePlugin().probe(measure_bandwidth=False)
    assert snap.devices[0].fp8_supported is True and snap.devices[0].fp8_dtype == "float8_e4m3fn"

    recs_rocm = recommend_execution_plan(snap, get_builtin_workload_spec("minimax_h3_svdq_576p"))
    assert recs_rocm and all(r.recommended_config.get("sage_fp8_attention", False) is False for r in recs_rocm)

    # 2. LingBotMoEAdapter._from_pretrained_streaming accepts defer_gpu_alloc & prepare_gpu_tiers promotes deferred store
    sig_params = inspect.signature(LingBotMoEAdapter._from_pretrained_streaming).parameters
    assert "defer_gpu_alloc" in sig_params
    fake_layer = types.SimpleNamespace(
        gpu_w={"w1": torch.zeros((1, 4), dtype=torch.uint8)},
        gpu_s={"w1": torch.ones((1, 1), dtype=torch.float32)},
        gpu_zp={"w1": torch.zeros((1, 1), dtype=torch.float32)},
        gpu_pos_dev=torch.zeros((2,), dtype=torch.int32),
        cold_pos_dev=torch.zeros((2,), dtype=torch.int32),
    )
    fake_adapter = object.__new__(LingBotMoEAdapter)
    fake_adapter._gpu_tiers_ready = False
    fake_adapter._deferred_streaming_store = True
    fake_adapter.kernel_mode = "fused_w4a16"
    fake_adapter.plan = types.SimpleNamespace(ring_layers=1, dequant_chunk_experts=16)
    fake_adapter.store = types.SimpleNamespace(device=torch.device("cpu"), layers=[fake_layer], tier1_allocated_bytes=0)
    monkeypatch.setattr(
        "orbit_x2v.adapters.lingbot.LayerStreamingEngine",
        lambda store, **_kw: types.SimpleNamespace(store=store),
    )
    fake_adapter.prepare_gpu_tiers()
    assert fake_adapter._gpu_tiers_ready is True
    assert fake_adapter._deferred_streaming_store is False
    assert fake_adapter.store.tier1_allocated_bytes > 0

    class _MockGpuTensor:
        nbytes = 4

        def to(self, *_a, **_kw):
            return self

        def contiguous(self):
            return self

    fake_cuda_layer = types.SimpleNamespace(
        gpu_w={"w1": _MockGpuTensor()},
        gpu_s={"w1": _MockGpuTensor()},
        gpu_zp={"w1": _MockGpuTensor()},
        gpu_pos_dev=_MockGpuTensor(),
        cold_pos_dev=_MockGpuTensor(),
    )
    from orbit_x2v.hardware import HardwareProfile

    seen_probe_idx: list[object] = []
    fake_cuda_adapter = object.__new__(LingBotMoEAdapter)
    fake_cuda_adapter._gpu_tiers_ready = False
    fake_cuda_adapter._deferred_streaming_store = True
    fake_cuda_adapter._deferred_probe_attn = True
    fake_cuda_adapter.precision_mode = "fast"
    fake_cuda_adapter.kernel_mode = "fused_w4a16"
    fake_cuda_adapter.hw = HardwareProfile("GPU", 1, 24576.0, 65536.0, 48000.0, compute_capability=(8, 9))
    fake_cuda_adapter.plan = types.SimpleNamespace(ring_layers=1, dequant_chunk_experts=16, attn_backend="native")
    fake_cuda_adapter.store = types.SimpleNamespace(
        device=types.SimpleNamespace(type="cuda", index=None), layers=[fake_cuda_layer], tier1_allocated_bytes=0
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(
        "orbit_x2v.hardware.probe_attention_backends",
        lambda idx=0: seen_probe_idx.append(idx) or ("flash", "sage_fp8", 1.25),
    )
    monkeypatch.setattr("torch.cuda.empty_cache", lambda: None)
    fake_cuda_adapter.prepare_gpu_tiers()
    assert seen_probe_idx == [1]
    assert fake_cuda_adapter.hw.attn_fp8_speedup == 1.25
    assert fake_cuda_adapter.resolved_attn_backend == "sage_fp8"
    assert fake_cuda_adapter.plan.attn_backend == "sage_fp8"
    assert isinstance(fake_cuda_adapter.resolved_attn_backend, str)
    assert fake_cuda_adapter._deferred_probe_attn is False

    # 3. Real ExactPinnedPool registered_bytes property works without TypeError; CPU _clear_vram isolates ComfyUI CUDA globals
    from orbit_x2v.backends.runtime import CpuDeviceRuntime
    from orbit_x2v.dense.runner import MiniMaxH3Runner
    from orbit_x2v.pinned_memory import ExactPinnedPool

    real_pool = ExactPinnedPool()
    assert isinstance(real_pool.registered_bytes, int)
    _ = real_pool.alloc(64, pin=False)
    assert real_pool.registered_bytes == 0

    mm_calls: list[str] = []
    fake_mm = types.ModuleType("comfy.model_management")
    fake_mm.current_loaded_models = []
    fake_mm.unload_all_models = lambda: mm_calls.append("unload_all_models")
    fake_mm.soft_empty_cache = lambda: mm_calls.append("soft_empty_cache")
    fake_comfy = types.ModuleType("comfy")
    fake_comfy.model_management = fake_mm
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)
    MiniMaxH3Runner._clear_vram(discard_models=False, runtime=CpuDeviceRuntime())
    assert mm_calls == []


def test_round5_uma_external_pressure_runner_close_and_stage_isolated_cli(monkeypatch, tmp_path: Path) -> None:
    from orbit_x2v.cli import _cmd_run
    from orbit_x2v.dense.runner import MiniMaxH3Runner
    from orbit_x2v.scheduler import StageIsolatedPipeline

    # 1. UMA recommender accounts for external RAM usage via effective_available_gib even without cgroup cap
    hw_uma_pressure = _make_hw(
        [_make_dev(0, vram_gib=121.63, arch=(12, 1), sm_count=48, is_uma=True)],
        ram_total_gib=121.63,
        ram_avail_gib=50.22,
        cgroup_avail_gib=None,
    )
    rec_lingbot = recommend_best_plan(hw_uma_pressure, get_builtin_workload_spec("lingbot_moe_30b"))
    assert rec_lingbot.feasible is False
    assert rec_lingbot.oom_risk == "infeasible"
    assert any("50.2" in w for w in rec_lingbot.warnings)

    rec_magi2 = recommend_best_plan(hw_uma_pressure, get_builtin_workload_spec("magi2_moe_114b"))
    assert rec_magi2.feasible is False
    assert rec_magi2.oom_risk == "infeasible"

    rec_h3 = recommend_best_plan(hw_uma_pressure, get_builtin_workload_spec("minimax_h3_svdq_576p"))
    assert rec_h3.feasible is True
    assert rec_h3.paradigm == "uma_resident"

    # 2. MiniMaxH3Runner.close() discards runner-owned models without calling unload_all_models()
    unload_calls: list[str] = []
    detached_calls: list[bool] = []

    class _OwnedMP:
        def is_dynamic(self) -> bool:
            return False

        def cleanup(self) -> None:
            pass

        def detach(self, unpatch_all: bool = True) -> None:
            detached_calls.append(bool(unpatch_all))

    owned_mp = _OwnedMP()
    fake_mm = types.ModuleType("comfy.model_management")
    fake_mm.current_loaded_models = [
        types.SimpleNamespace(model=owned_mp, model_finalizer=None, _patcher_finalizer=None)
    ]
    fake_mm.unload_all_models = lambda: unload_calls.append("unload_all_models")
    fake_mm.soft_empty_cache = lambda: None
    fake_comfy = types.ModuleType("comfy")
    fake_comfy.model_management = fake_mm
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)

    r = object.__new__(MiniMaxH3Runner)
    r._resident_cache = {}
    r._bootstrapped = True
    r._owned_model_ids = {id(owned_mp)}
    r.runtime = types.SimpleNamespace(backend_name="cuda", empty_cache=lambda: None)
    r.close()
    assert unload_calls == []
    assert detached_calls == [False]
    assert fake_mm.current_loaded_models == []
    assert r._owned_model_ids == set()

    # 3. StageIsolatedPipeline.encode_prompts(free_text_encoder=True) skips .to("cpu") copy before dropping
    te_moves: list[str] = []

    class _FakeTE:
        def to(self, dev):
            te_moves.append(str(dev))
            return self

    class _FakePipeForEnc:
        def __init__(self):
            self.text_encoder = _FakeTE()
            self.default_negative_prompt = "neg"

        def encode_prompt(self, text: str, device=None):
            return torch.ones((1, 2, 4)), torch.ones((1, 2), dtype=torch.long)

    enc_pipe = _FakePipeForEnc()
    stage_p = StageIsolatedPipeline(enc_pipe, device="cpu")
    monkeypatch.setattr("orbit_x2v.scheduler._release_cuda_cache", lambda: None)
    stage_p.encode_prompts("pos", "neg", keep_text_encoder_on_cpu=False, free_text_encoder=True)
    assert te_moves == ["cpu"]  # only self.device == "cpu" forward placement; never an extra offload after encode
    assert enc_pipe.text_encoder is None

    # 4. _cmd_run isolates Stage-1 (no VAE) -> free text_encoder -> Stage-2 (defer_gpu_alloc=False + close) -> Stage-3 VAE
    events: list[tuple] = []
    model_root = tmp_path / "lingbot_mock"
    (model_root / "text_encoder").mkdir(parents=True)
    (model_root / "text_encoder" / "model.safetensors").write_bytes(b"0" * 16)

    fake_lingbot_runtime = types.ModuleType("lingbot_sdnq_runtime")

    class _NullCtx:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    fake_lingbot_runtime._patch_qwen_loader = lambda: _NullCtx()
    monkeypatch.setitem(sys.modules, "lingbot_sdnq_runtime", fake_lingbot_runtime)

    fake_lb_pkg = types.ModuleType("lingbot_video")
    fake_lb_pipe_mod = types.ModuleType("lingbot_video.pipeline_lingbot_video")
    fake_lb_pipe_mod.DEFAULT_NEGATIVE_PROMPT = "bad"

    class _FakeLingBotPipe:
        scheduler = object()
        vae = None

        @classmethod
        def from_pretrained(cls, *_a, **kw):
            events.append(("pipe_from_pretrained", kw.get("transformer"), kw.get("vae")))
            return cls()

    fake_lb_pipe_mod.LingBotVideoPipeline = _FakeLingBotPipe
    monkeypatch.setitem(sys.modules, "lingbot_video", fake_lb_pkg)
    monkeypatch.setitem(sys.modules, "lingbot_video.pipeline_lingbot_video", fake_lb_pipe_mod)

    class _FakeVAE:
        @classmethod
        def from_pretrained(cls, *_a, **kw):
            events.append(("vae_from_pretrained", kw.get("subfolder")))
            return cls()

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.AutoencoderKLWan = _FakeVAE
    fake_diffusers_utils = types.ModuleType("diffusers.utils")
    fake_diffusers_utils.export_to_video = lambda frames, path, fps=24: events.append(("export_to_video", path, len(frames)))
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "diffusers.utils", fake_diffusers_utils)

    class _MockStagePipe:
        def __init__(self, pipe, **_kw):
            self.pipe = pipe

        def encode_prompts(self, *_a, **kw):
            events.append(("encode_prompts", bool(kw.get("keep_text_encoder_on_cpu")), bool(kw.get("free_text_encoder"))))
            t = torch.zeros((1, 2, 4))
            m = torch.ones((1, 2), dtype=torch.long)
            return t, m, t, m

        def decode_latents(self, latents, **kw):
            events.append(("decode_latents", self.pipe.vae is not None, bool(kw.get("offload_vae_after"))))
            assert self.pipe.vae is not None
            return torch.zeros((1, 5, 8, 8, 3), dtype=torch.uint8).numpy()

    class _MockAdapter:
        hw = types.SimpleNamespace(to_dict=lambda: {"gpu_name": "mock"})
        plan = types.SimpleNamespace(to_dict=lambda: {"attn_backend": "flash"})
        engine = types.SimpleNamespace(stats={"h2d_ms": 0.0})
        step_cache = types.SimpleNamespace(stats={"steps_cached": 0})

        @classmethod
        def from_pretrained(cls, *_a, **kw):
            events.append(("adapter_from_pretrained", bool(kw.get("defer_gpu_alloc"))))
            return cls()

        def close(self) -> None:
            events.append(("adapter_close",))

    class _MockMoERunner:
        def __init__(self, _sched):
            pass

        def run(self, **kw):
            events.append(("moe_run",))
            return kw["latents"], {"moe_steps": kw["num_inference_steps"]}

    monkeypatch.setattr("orbit_x2v.scheduler.StageIsolatedPipeline", _MockStagePipe)
    monkeypatch.setattr("orbit_x2v.scheduler.MoEDenoiseRunner", _MockMoERunner)
    monkeypatch.setattr("orbit_x2v.adapters.lingbot.LingBotMoEAdapter", _MockAdapter)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *_a: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_a: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *_a: 0)
    real_generator = torch.Generator
    real_randn = torch.randn
    monkeypatch.setattr(torch, "Generator", lambda device="cpu": real_generator(device="cpu"))
    monkeypatch.setattr(
        torch,
        "randn",
        lambda shape, **kw: real_randn(shape, **{**kw, "device": "cpu" if str(kw.get("device")) == "cuda" else kw.get("device")}),
    )

    run_args = types.SimpleNamespace(
        preset=None,
        model_root=str(model_root),
        prompt="test prompt",
        prompt_file=None,
        vram_budget_gb=16.0,
        width=64,
        height=64,
        num_frames=5,
        steps=2,
        guidance_scale=3.0,
        shift=3.0,
        seed=42,
        step_cache_thresh=0.0,
        moe_top_k=0,
        no_pin_layer0=False,
        no_vae_tiling=False,
        kernel_mode="fused_w4a16",
        precision_mode="fast",
        attn_backend="auto",
        no_fuse_adaln=False,
        no_fuse_qk_rope=False,
        batch_cfg=False,
        output=str(tmp_path / "out.mp4"),
    )
    _cmd_run(run_args)
    assert events == [
        ("pipe_from_pretrained", None, None),
        ("encode_prompts", False, True),
        ("adapter_from_pretrained", False),
        ("moe_run",),
        ("adapter_close",),
        ("vae_from_pretrained", "vae"),
        ("decode_latents", True, True),
        ("export_to_video", str(tmp_path / "out.mp4"), 5),
    ]


def test_v043_prerelease_hardening_guards(monkeypatch, tmp_path: Path) -> None:
    import orbit_x2v
    from orbit_x2v.adapters.wan22 import Wan22DualExpertAdapter, Wan22DualExpertConfig
    from orbit_x2v.cli import _cmd_dense, _cmd_run, _load_preset, _resolve_dense_vae_and_resident_opts
    from orbit_x2v.dense.runner import MiniMaxH3Runner
    from orbit_x2v.hardware import HardwareProfile, _resolve_attn_backend
    from orbit_x2v.tiers import LayerExpertPayload, TieredExpertStore
    from orbit_x2v.uma import install_uma_mem_info_patch, resolve_runtime_policy, uninstall_uma_mem_info_patch

    assert orbit_x2v.__version__ == "0.5.0.1"

    # 1. Double MiniMaxH3Runner.close() & empty-owner close() must NOT evict third-party ComfyUI models
    unrelated_detached: list[bool] = []
    unrelated_mp = types.SimpleNamespace(
        is_dynamic=lambda: False,
        cleanup=lambda: None,
        detach=lambda unpatch_all=True: unrelated_detached.append(bool(unpatch_all)),
    )
    owned_mp = types.SimpleNamespace(is_dynamic=lambda: False, cleanup=lambda: None, detach=lambda **_kw: None)
    fake_mm = types.ModuleType("comfy.model_management")
    fake_mm.current_loaded_models = [
        types.SimpleNamespace(model=owned_mp, model_finalizer=None, _patcher_finalizer=None),
        types.SimpleNamespace(model=unrelated_mp, model_finalizer=None, _patcher_finalizer=None),
    ]
    fake_mm.unload_all_models = lambda: None
    fake_mm.soft_empty_cache = lambda: None
    fake_comfy = types.ModuleType("comfy")
    fake_comfy.model_management = fake_mm
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)

    r = object.__new__(MiniMaxH3Runner)
    r._resident_cache = {}
    r._bootstrapped = True
    r._owned_model_ids = {id(owned_mp)}
    r.runtime = types.SimpleNamespace(backend_name="cuda", empty_cache=lambda: None)
    r.close()
    r.close()  # second close must be a safe no-op for unrelated models
    assert len(fake_mm.current_loaded_models) == 1
    assert fake_mm.current_loaded_models[0].model is unrelated_mp
    assert unrelated_detached == []

    # 2. uma.py respects non-cgroup host_available_gib and never bypasses headroom_gib in _uma_mem_get_info
    monkeypatch.setattr(
        "orbit_x2v.uma.detect_unified_memory",
        lambda *_a, **_kw: (
            True,
            {"is_uma": True, "device_index": 0, "gpu_total_gib": 121.6, "host_available_gib": 32.0, "reason": "GB10"},
        ),
    )
    monkeypatch.setattr("orbit_x2v.hardware.read_cgroup_available_mb", lambda *_a, **_kw: None)
    pol_press = resolve_runtime_policy(0)
    assert pol_press.paradigm == "uma_staged_resident"
    assert pol_press.offload is True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (100 * (1024**3), 121 * (1024**3)))
    monkeypatch.setattr("orbit_x2v.uma.effective_uma_free_bytes", lambda *_a, **_kw: 28 * (1024**3))
    assert install_uma_mem_info_patch(0, headroom_gib=4.0) is True
    free_b, _ = torch.cuda.mem_get_info(0)
    assert free_b == 28 * (1024**3)
    uninstall_uma_mem_info_patch()

    # 3. CLI route guards & Image mode validation & Regen2K split VAE config
    for bad_run_preset in ("configs/uma_128g_disagg_hub.json", "configs/magi2_single_24g_272p_lossless.json"):
        with pytest.raises(ValueError):
            _cmd_run(types.SimpleNamespace(preset=bad_run_preset, model_root=None))

    with pytest.raises(ValueError):
        _cmd_dense(types.SimpleNamespace(preset="configs/lingbot_fastcache_16g.json"))

    with pytest.raises(ValueError, match="output\\.png"):
        _cmd_dense(
            types.SimpleNamespace(
                preset=None,
                unet="dummy.safetensors",
                models_dir=None,
                comfyui_root=None,
                prompt="hi",
                prompt_file=None,
                video_vae=None,
                fast_vae=None,
                resident=False,
                keep_gpu_blocks=None,
                stage1_vram_budget_gb=None,
                fast_disk=False,
                ref_image=None,
                ref_audio=None,
                ref_image_size="match",
                task="auto",
                is_ph3=True,
                regen_profile=None,
                output="out.mp4",
            )
        )

    regen_cfg = _load_preset("configs/minimini_h3_regen2k_svdq_16g.json")
    enc_vae, dec_fast_vae, _ = _resolve_dense_vae_and_resident_opts(
        regen_cfg, video_vae_arg=None, fast_vae_arg=None, resident_arg=False
    )
    assert enc_vae == "minimax_h3_video_vae_fp16.safetensors"
    assert dec_fast_vae == "fast_h3_vae_noncausal_24l_bf16.safetensors"

    # 4. TieredExpertStore.place_experts on CPU device never calls torch.cuda.synchronize("cpu")
    from orbit_x2v.tiers import ExpertTensorSpec

    sync_calls: list[object] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d=None: sync_calls.append(d))
    specs = {
        n: ExpertTensorSpec(
            name=n,
            num_experts=1,
            out_dim=4,
            in_dim=4,
            group_size=4,
            packed_bytes_per_expert=8,
            scale_shape_per_expert=(4, 1),
            zp_shape_per_expert=(4, 1),
            result_dtype=torch.bfloat16,
            scale_dtype=torch.float32,
            quantized_weight_shape_per_expert=(4, 2),
        )
        for n in ("w1", "w2", "w3")
    }
    host_w = {n: torch.zeros((1, 8), dtype=torch.uint8) for n in ("w1", "w2", "w3")}
    host_s = {n: torch.ones((1, 4, 1), dtype=torch.float32) for n in ("w1", "w2", "w3")}
    host_zp = {n: torch.zeros((1, 4, 1), dtype=torch.float32) for n in ("w1", "w2", "w3")}
    st = TieredExpertStore([LayerExpertPayload(layer_idx=0, num_experts=1, specs=specs, host_w=host_w, host_s=host_s, host_zp=host_zp)], device="cpu", pin_cold_memory=False)
    st.place_experts(0)
    assert sync_calls == []

    # 5. ROCm never auto-selects NVIDIA-only sage_fp8
    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising=False)
    rocm_hw = HardwareProfile("MI300X", 0, 196608.0, 262144.0, 200000.0, compute_capability=(9, 4), best_exact_attn_backend="native", best_fast_attn_backend="sage_fp8")
    assert _resolve_attn_backend(rocm_hw, precision_mode="fast", attn_backend="auto") == "native"
    assert _resolve_attn_backend(rocm_hw, precision_mode="fast", attn_backend="sage_fp8") == "native"

    # 6. Wan22DualExpertAdapter forwards unet_size_gib to resolve_keep_gpu_blocks
    seen_unet_gib: list[object] = []
    fake_expert = torch.nn.Module()
    fake_expert.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    monkeypatch.setattr(
        "orbit_x2v.adapters.wan22.resolve_keep_gpu_blocks",
        lambda *_a, **kw: seen_unet_gib.append(kw.get("unet_size_gib")) or 1,
    )
    wan_adp = Wan22DualExpertAdapter(fake_expert, fake_expert, config=Wan22DualExpertConfig(vram_budget_gb=16.0), device="cpu")
    wan_adp._activate("high")
    assert len(seen_unet_gib) == 1 and seen_unet_gib[0] is not None and seen_unet_gib[0] > 0.0
    wan_adp.close()


def test_uma_zero_cgroup_headroom_not_overwritten_by_host_avail(monkeypatch) -> None:
    """Exhausted cgroup (0.0 GiB) must NOT be replaced by host_available_gib in resolve_runtime_policy()."""
    from orbit_x2v import hardware as hw_mod
    from orbit_x2v import uma as uma_mod

    monkeypatch.setattr(
        uma_mod,
        "detect_unified_memory",
        lambda _dev=0: (
            True,
            {
                "gpu_total_gib": 121.6,
                "host_total_gib": 121.6,
                "host_available_gib": 96.0,
                "reason": "mock UMA",
            },
        ),
    )
    monkeypatch.setattr(hw_mod, "read_cgroup_available_mb", lambda: 0.0)
    policy = uma_mod.resolve_runtime_policy(0)
    assert policy.paradigm == "uma_staged_resident"
    assert policy.offload is True


def test_dense_cli_image_and_route_guards(tmp_path: Path, monkeypatch) -> None:
    """Round-2/3/4/5 CLI guards: unified explicit route precedence, --is-ph3 + video task conflict, single-source VAE/CLIP precedence, P-H3 VAE/CLIP checks, and image suffix allowlist."""
    from orbit_x2v.cli import _cmd_dense, _cmd_run, _preset_entry_point, _resolve_preset_route

    assert _preset_entry_point({"route": "experimental_x"}, "foo") == "unknown (experimental_x)"
    assert _preset_entry_point({"route": "experimental_x"}, "minimini_custom") == "unknown (experimental_x)"
    assert _resolve_preset_route({"route": "moe", "name": "minimini_custom"}, "minimini_custom") == "moe"
    assert _preset_entry_point({"route": "moe", "name": "minimini_custom"}, "minimini_custom") == "orbit-x2v run"
    assert _preset_entry_point({"route": "dense", "name": "lingbot_custom"}, "lingbot_custom") == "orbit-x2v dense"

    bad_preset = tmp_path / "bad_route.json"
    bad_preset.write_text(json.dumps({"name": "custom_x", "route": "experimental_x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported preset route"):
        _cmd_dense(types.SimpleNamespace(preset=str(bad_preset)))

    moe_override = tmp_path / "moe_override.json"
    moe_override.write_text(json.dumps({"name": "minimini_custom", "route": "moe"}), encoding="utf-8")
    with pytest.raises(ValueError, match="orbit-x2v run"):
        _cmd_dense(types.SimpleNamespace(preset=str(moe_override)))

    dense_override = tmp_path / "dense_override.json"
    dense_override.write_text(json.dumps({"name": "lingbot_custom", "route": "dense"}), encoding="utf-8")
    with pytest.raises(ValueError, match="orbit-x2v dense"):
        _cmd_run(types.SimpleNamespace(preset=str(dense_override)))

    ph3_preset = tmp_path / "ph3_img.json"
    ph3_preset.write_text(json.dumps({"name": "minimini_ph3", "route": "dense", "is_ph3": True}), encoding="utf-8")

    base_ns = dict(
        preset=None,
        unet="dummy.safetensors",
        models_dir=None,
        comfyui_root=None,
        prompt="hello",
        prompt_file=None,
        video_vae=None,
        fast_vae=None,
        resident=False,
        keep_gpu_blocks=None,
        stage1_vram_budget_gb=None,
        fast_disk=False,
        ref_image=None,
        ref_audio=None,
        ref_image_size="match",
        task="fl2va",
        is_ph3=True,
        regen_profile=None,
        output="out.png",
    )
    with pytest.raises(ValueError, match="--is-ph3"):
        _cmd_dense(types.SimpleNamespace(**base_ns))
    with pytest.raises(ValueError, match="is_ph3"):
        _cmd_dense(types.SimpleNamespace(**dict(base_ns, preset=str(ph3_preset), is_ph3=False)))

    for bad_out in ("out.json", "out_noext"):
        ns = dict(base_ns, task="image", is_ph3=False, output=bad_out)
        with pytest.raises(ValueError, match="unsupported suffix"):
            _cmd_dense(types.SimpleNamespace(**ns))

    # P-H3 image mode must require explicit Qwen3-VL-4B TE and P-H3 VAE
    with pytest.raises(ValueError, match="Qwen3-VL-4B"):
        _cmd_dense(types.SimpleNamespace(**dict(base_ns, task="image", is_ph3=True, video_vae="ph3_vae.safetensors", output="out.png")))
    with pytest.raises(ValueError, match="P-H3 image VAE"):
        _cmd_dense(types.SimpleNamespace(**dict(base_ns, task="image", is_ph3=True, clip_name="ph3_te.safetensors", output="out.png")))

    # Verify CLI single-source VAE precedence (--video-vae overrides preset image_vae_path; preset video_vae_name works)
    recorded_img_calls: list[dict[str, object]] = []
    from orbit_x2v.dense import runner as runner_mod

    class _RecordingRunner:
        def __init__(self, **_kw):
            pass

        def generate_image(self, **kw):
            recorded_img_calls.append(kw)
            return {"output_png": kw["output_png"]}

        def generate(self, **kw):
            import dataclasses

            recorded_img_calls.append(kw)
            _Res = dataclasses.make_dataclass("_Res", [("output_mp4", str)])
            return _Res(output_mp4=str(kw["output_mp4"]))

        def close(self):
            pass

    monkeypatch.setattr(runner_mod, "MiniMaxH3Runner", _RecordingRunner)
    vae_name_preset = tmp_path / "ph3_vae_name.json"
    vae_name_preset.write_text(
        json.dumps(
            {
                "name": "ph3_img",
                "route": "dense",
                "task": "image",
                "is_ph3": True,
                "unet_path": "ph3.safetensors",
                "clip_name": "ph3_te.safetensors",
                "video_vae_name": "preset_ph3_vae.safetensors",
                "image_vae_path": "/preset/stale_vae.safetensors",
            }
        ),
        encoding="utf-8",
    )
    img_ns = dict(
        base_ns,
        preset=str(vae_name_preset),
        unet=None,
        task="auto",
        is_ph3=False,
        clip_name=None,
        clip_path=None,
        video_vae="cli_ph3_vae.safetensors",
        video_vae_path=None,
        sampler=None,
        scheduler=None,
        width=None,
        height=None,
        steps=None,
        seed=None,
        mlp_chunk_size=None,
        vram_budget_gb=None,
        sage_fp8=False,
        step_cache_thresh=None,
        no_pruned_loader=False,
        output="out.png",
    )
    _cmd_dense(types.SimpleNamespace(**img_ns))
    assert recorded_img_calls[-1]["image_vae_name"] == "cli_ph3_vae.safetensors"
    assert recorded_img_calls[-1]["image_vae_path"] is None

    vae_name_only = tmp_path / "ph3_vae_name_only.json"
    vae_name_only.write_text(
        json.dumps(
            {
                "name": "ph3_img",
                "route": "dense",
                "task": "image",
                "is_ph3": True,
                "unet_path": "ph3.safetensors",
                "clip_name": "ph3_te.safetensors",
                "video_vae_name": "preset_ph3_vae.safetensors",
            }
        ),
        encoding="utf-8",
    )
    _cmd_dense(types.SimpleNamespace(**dict(img_ns, preset=str(vae_name_only), video_vae=None)))
    assert recorded_img_calls[-1]["image_vae_name"] == "preset_ph3_vae.safetensors"
    assert recorded_img_calls[-1]["image_vae_path"] is None

    # Video branch must apply the same CLI-over-preset single-source precedence while keeping fast_video_vae_path separate
    vid_preset = tmp_path / "vid_precedence.json"
    vid_preset.write_text(
        json.dumps(
            {
                "name": "minimini_vid",
                "route": "dense",
                "task": "fl2va",
                "unet_path": "vid.safetensors",
                "clip_path": "/preset/old_te.safetensors",
                "video_vae_path": "/preset/old_vae.safetensors",
                "fast_video_vae_path": "/preset/fast_vae.safetensors",
            }
        ),
        encoding="utf-8",
    )
    vid_ns = dict(
        img_ns,
        preset=str(vid_preset),
        task="fl2va",
        clip_name="cli_new_te.safetensors",
        video_vae="cli_new_vae.safetensors",
        first_frame=None,
        last_frame=None,
        audio_vae=None,
        length=None,
        ffmpeg_preset=None,
        output="out.mp4",
    )
    _cmd_dense(types.SimpleNamespace(**vid_ns))
    assert recorded_img_calls[-1]["clip_name"] == "cli_new_te.safetensors"
    assert recorded_img_calls[-1]["clip_path"] is None
    assert recorded_img_calls[-1]["video_vae_name"] == "cli_new_vae.safetensors"
    assert recorded_img_calls[-1]["video_vae_path"] is None
    assert recorded_img_calls[-1]["fast_video_vae_path"] == "/preset/fast_vae.safetensors"


def test_dense_runner_non_resident_stage2_cleanup_no_nameerror(tmp_path: Path, monkeypatch) -> None:
    """Non-resident generate() and generate_image() must clean up without NameError and release Stage-2 streamer/dm before Stage 3."""
    import gc
    import weakref
    from orbit_x2v.dense import runner as runner_mod
    from orbit_x2v.dense import fast_attention as fa_mod
    from orbit_x2v.dense import step_cache as sc_mod
    from orbit_x2v.dense import streaming as stream_mod

    # Minimal mocked ComfyUI ecosystem
    folder_paths_mod = types.ModuleType("folder_paths")
    folder_paths_mod.get_full_path = lambda _f, _n: None
    folder_paths_mod.get_full_path_or_raise = lambda _f, n: str(tmp_path / n)

    class _VAEDecode:
        def decode(self, _vae, _latent):
            return (torch.zeros((1, 2, 2, 3), dtype=torch.float32),)

    nodes_mod = types.ModuleType("nodes")
    nodes_mod.VAEDecode = _VAEDecode

    comfy_extras_mod = types.ModuleType("comfy_extras")
    nodes_audio_mod = types.ModuleType("comfy_extras.nodes_audio")
    nodes_audio_mod.vae_decode_audio = lambda _vae, _lat: {"waveform": torch.zeros((1, 1, 4)), "sample_rate": 16000}

    class _ExecNode:
        @classmethod
        def execute(cls, *a, **kw):
            return ("pos", "lat")

    scheduler_models: list[tuple[int, bool]] = []
    guider_models: list[tuple[int, bool]] = []
    sigma_shift_calls: list[tuple[int, float, float]] = []

    class _RecordingScheduler:
        @classmethod
        def execute(cls, model, *a, **kw):
            scheduler_models.append((id(model), bool(getattr(model, "ph3_shifted", False))))
            return ("sigmas", None)

    class _RecordingGuider:
        @classmethod
        def execute(cls, model, *a, **kw):
            guider_models.append((id(model), bool(getattr(model, "ph3_shifted", False))))
            return ("guider", None)

    class _SigmaShift:
        @classmethod
        def execute(cls, model, shift_video, shift_audio):
            sigma_shift_calls.append((id(model), float(shift_video), float(shift_audio)))
            cloned = types.SimpleNamespace(
                model=model.model,
                load=model.load,
                model_size=model.model_size,
                ph3_shifted=True,
            )
            return (cloned,)

    class _SamplerCustom:
        @classmethod
        def execute(cls, *a, **kw):
            return ({"samples": torch.zeros((1, 4, 1, 1, 1))}, None)

    nodes_sampler_mod = types.ModuleType("comfy_extras.nodes_custom_sampler")
    nodes_sampler_mod.BasicGuider = _RecordingGuider
    nodes_sampler_mod.BasicScheduler = _RecordingScheduler
    nodes_sampler_mod.KSamplerSelect = _ExecNode
    nodes_sampler_mod.RandomNoise = _ExecNode
    nodes_sampler_mod.SamplerCustomAdvanced = _SamplerCustom

    nodes_h3_mod = types.ModuleType("comfy_extras.nodes_minimax_h3")
    nodes_h3_mod.MiniMaxH3ImageToVideo = _ExecNode
    nodes_h3_mod.MiniMaxH3ReferenceToVideo = _ExecNode
    nodes_h3_mod.MiniMaxH3ImageConditioning = _ExecNode
    nodes_h3_mod.PH3ImageConditioning = _ExecNode
    nodes_h3_mod.MiniMaxH3SigmaShift = _SigmaShift

    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths_mod)
    monkeypatch.setitem(sys.modules, "nodes", nodes_mod)
    monkeypatch.setitem(sys.modules, "comfy_extras", comfy_extras_mod)
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_audio", nodes_audio_mod)
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_custom_sampler", nodes_sampler_mod)
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_minimax_h3", nodes_h3_mod)

    class _FakeStreamer:
        def __init__(self, dm, **_kw):
            self.dm = dm

        def close(self):
            pass  # Intentionally keep self.dm (matches real FixedSlotBlockStreamer) to verify runner deletes `streamer`!

    class _FakeCacheHandle:
        def __init__(self, dm):
            self.dm = dm
            self.stats = types.SimpleNamespace(steps_cached=0, steps_total=2)

        def uninstall(self):
            pass

    monkeypatch.setattr(stream_mod, "FixedSlotBlockStreamer", _FakeStreamer)
    monkeypatch.setattr(stream_mod, "install_sequence_chunked_mlp", lambda *a, **kw: None)
    monkeypatch.setattr(stream_mod, "_find_block_container", lambda dm: ("blocks", dm.blocks))
    monkeypatch.setattr(fa_mod, "install_dense_sage_fp8", lambda *a, **kw: None)
    monkeypatch.setattr(sc_mod, "install_dense_step_cache", lambda mp, **_kw: _FakeCacheHandle(mp.model.diffusion_model))
    monkeypatch.setattr(runner_mod, "_apply_comfy_reserve_vram_gb", lambda *_a, **_kw: None)
    monkeypatch.setattr(runner_mod, "_mux_mp4", lambda frames, wav, sr, out_p, **_kw: Path(out_p).write_bytes(b"mp4"))

    class _FakeDM:
        def __init__(self):
            self.blocks = [types.SimpleNamespace()]

    dm_refs: list[weakref.ref[object]] = []
    stage2_dm_dead_checks: list[bool] = []

    class _TestableRunner(runner_mod.MiniMaxH3Runner):
        def _bootstrap(self) -> None:
            return None

        def _get_clip(self, *_a, **_kw):
            return object()

        def _get_std_video_vae(self, *_a, **_kw):
            return object()

        def _get_decode_video_vae(self, *_a, **_kw):
            return object()

        def _get_audio_vae(self, *_a, **_kw):
            return object()

        def _get_unet(self, *_a, **_kw):
            dm = _FakeDM()
            dm_refs.append(weakref.ref(dm))
            return types.SimpleNamespace(
                model=types.SimpleNamespace(diffusion_model=dm),
                load=lambda *a, **kw: None,
                model_size=lambda: 100,
            )

        def _clear_vram(self, *, discard_models: bool = False, drop_cache_paths=(), **_kw) -> None:
            if discard_models and drop_cache_paths and any("unet.safetensors" in str(p) for p in drop_cache_paths):
                gc.collect()
                stage2_dm_dead_checks.append(dm_refs[-1]() is None)

    fake_unet = tmp_path / "unet.safetensors"
    fake_unet.write_bytes(b"0")
    runner = _TestableRunner(comfyui_root=tmp_path, models_dir=tmp_path, vram_budget_gb=16.0, resident=False)

    res_vid = runner.generate(
        unet_path=fake_unet,
        prompt="test video",
        output_mp4=tmp_path / "out.mp4",
        steps=2,
        keep_gpu_blocks=0,
        step_cache_thresh=0.05,
        runtime_paradigm="discrete_offload",
    )
    assert Path(res_vid.output_mp4).exists()

    res_img = runner.generate_image(
        unet_path=fake_unet,
        prompt="test img",
        output_png=tmp_path / "out.png",
        steps=2,
        keep_gpu_blocks=0,
        step_cache_thresh=0.05,
        runtime_paradigm="discrete_offload",
    )
    assert Path(res_img["output_png"]).exists()
    assert sigma_shift_calls == []
    assert scheduler_models[-1][1] is False
    assert guider_models[-1][1] is False

    with pytest.raises(ValueError, match="text encoder"):
        runner.generate_image(
            unet_path=fake_unet,
            prompt="missing te",
            output_png=tmp_path / "err_te.png",
            image_vae_name="ph3_vae.safetensors",
            is_ph3=True,
        )
    with pytest.raises(ValueError, match="image VAE"):
        runner.generate_image(
            unet_path=fake_unet,
            prompt="missing vae",
            output_png=tmp_path / "err_vae.png",
            clip_name="ph3_te.safetensors",
            is_ph3=True,
        )

    res_ph3 = runner.generate_image(
        unet_path=fake_unet,
        prompt="test ph3 img",
        output_png=tmp_path / "out_ph3.png",
        steps=2,
        clip_name="ph3_te.safetensors",
        image_vae_name="ph3_vae.safetensors",
        is_ph3=True,
        keep_gpu_blocks=0,
        step_cache_thresh=0.05,
        runtime_paradigm="discrete_offload",
    )
    assert Path(res_ph3["output_png"]).exists()
    assert len(sigma_shift_calls) == 1 and sigma_shift_calls[0][1:] == (1.0, 1.0)
    assert scheduler_models[-1][1] is True
    assert guider_models[-1][1] is True
    assert scheduler_models[-1][0] == guider_models[-1][0]
    assert stage2_dm_dead_checks == [True, True, True]
