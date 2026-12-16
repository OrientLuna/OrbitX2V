"""Unit tests for v0.5.7 unified checkpoint inspection, strict two-stage audit, and orthogonal ModelIdentity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbit_x2v.dense.checkpoint_audit import (  # noqa: E402
    LoadConsumptionAudit,
    audit_checkpoint_header,
    finalize_load_audit,
)
from orbit_x2v.dense.loader import audit_h3_state_dict_compatibility  # noqa: E402
from orbit_x2v.plugins.model_registry import (  # noqa: E402
    CheckpointSignature,
    detect_model_family,
    inspect_state_dict_signature,
)


def test_audit_and_registry_five_discrepancies_resolved() -> None:
    # 1. double_blocks + single_blocks -> both audit and registry count 2
    ds = {
        "double_blocks.0.img_attn.proj.weight": torch.zeros(4, 4),
        "single_blocks.0.linear1.weight": torch.zeros(4, 4),
    }
    audit_ds = audit_h3_state_dict_compatibility(ds, None)
    sig_ds = inspect_state_dict_signature(ds, None)
    assert audit_ds.num_blocks == 2
    assert sig_ds.num_blocks == 2

    # 2. Gap in double_blocks.0 + double_blocks.2 -> strict_ok=False with missing_indices=[1]
    gap = {
        "double_blocks.0.img_attn.proj.weight": torch.zeros(4, 4),
        "double_blocks.2.img_attn.proj.weight": torch.zeros(4, 4),
    }
    audit_gap = audit_checkpoint_header(gap, None)
    assert audit_gap.num_blocks == 2
    assert audit_gap.strict_ok is False
    assert audit_gap.block_layout is not None
    assert audit_gap.block_layout.groups[0].missing_indices == (1,)

    # 3. token_refiner.blocks.5 must NOT pollute trunk block count
    tr = {
        "blocks.0.attn.qkv_proj.weight": torch.zeros(4, 4),
        "token_refiner.blocks.5.attn.qkv_proj.weight": torch.zeros(4, 4),
    }
    audit_tr = audit_checkpoint_header(tr, None)
    sig_tr = inspect_state_dict_signature(tr, None)
    assert audit_tr.num_blocks == 1
    assert sig_tr.num_blocks == 1
    assert audit_tr.block_layout is not None
    assert any(g.name == "token_refiner.blocks" for g in audit_tr.block_layout.auxiliary_groups)

    # 4. fp8_e4m3fn accepted cleanly without unrecognized quant warnings
    fp8_meta = {"_quantization_metadata": json.dumps({"layers": {"blocks.0.mlp.fc1": {"format": "fp8_e4m3fn"}}})}
    audit_fp8 = audit_checkpoint_header({"blocks.0.mlp.fc1.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn)}, fp8_meta)
    assert audit_fp8.strict_ok is True
    assert audit_fp8.unrecognized_quant_keys == ()
    assert audit_fp8.quant_formats == ("fp8_e4m3fn",)

    # 5. Pure w3a8_int8 + .weight_codebook must NOT trigger false w4a8
    w3_meta = {"_quantization_metadata": json.dumps({"layers": {"blocks.0.mlp.fc1": {"format": "w3a8_int8"}}})}
    sig_w3 = inspect_state_dict_signature(
        {"blocks.0.mlp.fc1.weight": torch.zeros(4, 4, dtype=torch.int8), "blocks.0.mlp.fc1.weight_codebook": torch.zeros(8)},
        w3_meta,
    )
    assert "w3a8_int8" in sig_w3.quant_formats
    assert "w4a8" not in sig_w3.quant_formats
    assert sig_w3.quantization is not None
    assert sig_w3.quantization.formats == ("w3a8_int8",)
    assert sig_w3.quantization.mixed is False


def test_real_header_patterns_fp8_scaled_and_ltx_prefix_audit() -> None:
    # Wan2.2 Fun-VACE scaled_fp8 header pattern (metadata_keys=[])
    wan_hdr = {
        "blocks.0.self_attn.q.weight": {"dtype": "F8_E4M3", "shape": [5120, 5120]},
        "blocks.0.cross_attn.k.weight": {"dtype": "F8_E4M3", "shape": [5120, 5120]},
        "blocks.39.ffn.0.weight": {"dtype": "F8_E4M3", "shape": [13824, 5120]},
        "vace_blocks.0.before_proj.weight": {"dtype": "BF16", "shape": [5120, 5120]},
        "patch_embedding.weight": {"dtype": "F16", "shape": [5120, 16, 1, 2, 2]},
        "vace_patch_embedding.weight": {"dtype": "BF16", "shape": [5120, 96, 1, 2, 2]},
        "scaled_fp8": {"dtype": "F8_E4M3", "shape": [2]},
    }
    wan_audit = audit_checkpoint_header(wan_hdr, {})
    assert wan_audit.family_id == "wan22_dense"
    assert wan_audit.quant_formats == ("fp8_e4m3fn",)
    assert "vace_blocks" in wan_audit.family_features["auxiliary_groups"]

    # LTX-2.5 model.diffusion_model.transformer_blocks prefix must audit trunk blocks properly
    ltx_hdr = {
        "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight": {"dtype": "I8", "shape": [2048, 2048]},
        "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight_scale": {"dtype": "F32", "shape": [1]},
        "model.diffusion_model.transformer_blocks.0.attn1.to_q.comfy_quant": {"dtype": "U8", "shape": [40]},
        "model.diffusion_model.audio_patchify_proj.weight": {"dtype": "BF16", "shape": [1024, 128]},
    }
    ltx_audit = audit_checkpoint_header(ltx_hdr, {})
    assert ltx_audit.family_id == "ltx2_av_dit"
    assert ltx_audit.num_blocks == 1
    assert ltx_audit.quantization is not None
    assert "int8_tensorwise" in ltx_audit.quantization.formats
    assert "int8_convrot" in ltx_audit.quantization.layout_features


def test_orthogonal_model_identity_hy15_flux_wan22() -> None:
    # HunyuanVideo 1.5 480p T2V via metadata model_type (even if total_bytes > 16.5 GiB!)
    hy_sig = CheckpointSignature(
        keys=frozenset({
            "double_blocks.0.img_in.proj.weight",
            "img_in.proj.weight",
            "cond_type_embedding.weight",
            "txt_in.individual_token_refiner.blocks.0.self_attn_qkv.weight",
        }),
        shapes={"img_in.proj.weight": (2048, 16, 1, 1, 1)},
        dtypes={},
        metadata={"model_type": "hunyuanvideo1.5_480p_t2v_distilled"},
        total_bytes=int(19.0 * (1024**3)),
        num_blocks=54,
        quant_formats=("fp8",),
        has_svdquant_bypass=False,
        has_heterogeneous_blocks=False,
    )
    hy_fam, _ = detect_model_family(hy_sig)
    assert hy_fam.family_id == "hunyuan_video_dense"
    hy_id = hy_fam.detect_identity(hy_sig)
    assert hy_id.generation == "hunyuan_1.5"
    assert hy_id.task == "t2v"
    assert hy_id.resolution_profile == "480p"

    # Stripped ambiguous metadata -> honest task="unknown"
    hy_ambig = CheckpointSignature(
        keys=hy_sig.keys,
        shapes=hy_sig.shapes,
        dtypes={},
        metadata={},
        total_bytes=int(8.0 * (1024**3)),
        num_blocks=54,
        quant_formats=("fp8",),
        has_svdquant_bypass=False,
        has_heterogeneous_blocks=False,
    )
    assert hy_fam.detect_identity(hy_ambig).task == "unknown"

    # FluxFamilyPlugin matches Flux distinctly from HunyuanVideo
    flux_sig = CheckpointSignature(
        keys=frozenset({
            "double_blocks.0.img_attn.qkv.weight",
            "single_blocks.0.linear1.weight",
            "img_in.weight",
            "txt_in.weight",
            "guidance_in.in_layer.weight",
        }),
        shapes={},
        dtypes={},
        metadata={},
        total_bytes=int(11.9 * (1024**3)),
        num_blocks=57,
        quant_formats=("fp8",),
        has_svdquant_bypass=False,
        has_heterogeneous_blocks=False,
    )
    flux_fam, flux_conf = detect_model_family(flux_sig)
    assert flux_fam.family_id == "flux_dense"
    assert flux_conf >= 0.9
    assert flux_fam.detect_identity(flux_sig).task == "t2i"

    # Wan2.2 non-routed expert namespace is not excluded; missing role metadata stays "unknown"
    wan_sig = CheckpointSignature(
        keys=frozenset({
            "high_noise_model.blocks.0.self_attn.q.weight",
            "high_noise_model.blocks.0.cross_attn.k.weight",
            "patch_embedding.weight",
            "vace_blocks.0.before_proj.weight",
        }),
        shapes={"patch_embedding.weight": (5120, 16, 1, 2, 2)},
        dtypes={},
        metadata={},
        total_bytes=int(16.0 * (1024**3)),
        num_blocks=40,
        quant_formats=("fp8",),
        has_svdquant_bypass=False,
        has_heterogeneous_blocks=False,
    )
    wan_fam, _ = detect_model_family(wan_sig)
    assert wan_fam.family_id == "wan22_dense"
    wan_id = wan_fam.detect_identity(wan_sig)
    assert wan_id.model_scale == "a14b"
    assert wan_id.task == "vace"
    assert wan_id.implementation == "fun_vace"
    assert wan_id.expert_role == "unknown"


def test_two_stage_finalize_load_audit() -> None:
    hdr_audit = audit_checkpoint_header({"blocks.0.attn.qkv_proj.weight": torch.zeros(4, 4)}, {})
    assert hdr_audit.header_ok is True
    assert hdr_audit.load_verified is False

    final = finalize_load_audit(
        hdr_audit,
        consumption=LoadConsumptionAudit(
            load_verified=True,
            missing_keys=(),
            unexpected_keys=(),
            attached_bypasses=4,
            remapped_keys_count=10,
        ),
    )
    assert final.load_verified is True
    assert final.strict_ok is True
    assert final.family_features["attached_bypasses"] == 4
