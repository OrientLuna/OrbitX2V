"""Pure-CPU unit tests verifying 42-block pruned MiniMax-H3 checkpoints across orbit-x2v."""

from __future__ import annotations

from orbit_x2v.dense.checkpoint_inspection import extract_block_layout, extract_quantization_summary
from orbit_x2v.dense.runner import resolve_keep_gpu_blocks
from orbit_x2v.plugins.model_registry import CheckpointSignature, MiniMaxH3FamilyPlugin


def _make_42b_keys() -> tuple[list[str], dict[str, str]]:
    keys = [
        "adaln_t_table",
        "video_patch_proj.weight",
        "audio_patch_proj.weight",
        "token_refiner.blocks.0.attn.qkv_proj.weight",
        "token_refiner.blocks.1.attn.qkv_proj.weight",
        "final_layer.norm.weight",
    ]
    for i in range(42):
        keys.extend(
            [
                f"blocks.{i}.attn.qkv_proj.weight",
                f"blocks.{i}.attn.out_proj.weight",
                f"blocks.{i}.mlp.fc1.weight",
                f"blocks.{i}.mlp.fc2.weight",
                f"blocks.{i}.adaln_proj.linear.weight",
            ]
        )
    dtypes = {k: "BF16" for k in keys}
    return keys, dtypes


def test_42b_h3_block_layout_and_family_detection():
    keys, dtypes = _make_42b_keys()
    layout = extract_block_layout(keys)
    assert layout.total_observed_blocks == 42
    assert not layout.has_block_gap
    assert layout.groups[0].observed_count == 42

    qsum = extract_quantization_summary(keys, dtypes, {"minimax_h3": "adaln_basis"})
    assert "adaln_curve_grid" in qsum.layout_features

    sig = CheckpointSignature(
        keys=frozenset(keys),
        shapes={k: (16, 16) for k in keys},
        dtypes=dtypes,
        metadata={"minimax_h3": "adaln_basis"},
        num_blocks=42,
        total_bytes=int(11.125 * (1024**3)),
        quant_formats=("asym_w4a8_int8",),
        has_svdquant_bypass=True,
        has_heterogeneous_blocks=True,
        block_layout=layout,
        quantization=qsum,
    )
    plug = MiniMaxH3FamilyPlugin()
    variant = plug.detect_subvariant(sig)
    assert "42b" in variant
    spec = plug.build_workload_spec(sig)
    assert spec.num_blocks == 42


def test_42b_keep_gpu_blocks_never_exceeds_42():
    for vram in (10.0, 12.0, 16.0, 24.0):
        k = resolve_keep_gpu_blocks(vram, 42, -1, unet_size_gib=11.125, width=832, height=480, length=124)
        assert 0 <= k <= 42
