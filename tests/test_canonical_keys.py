"""Unit tests for canonical key standardization, KeyRemapPlan, and atomic SVDQuant bypass loading."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbit_x2v.dense.canonical_keys import (  # noqa: E402
    HunyuanFluxKeyRules,
    KeyConflictError,
    KeyRemapPlan,
    Ltx2KeyRules,
    MiniMaxH3KeyRules,
    Wan22KeyRules,
    strip_checkpoint_prefix,
)
from orbit_x2v.dense.loader import SVDQuantBypassLinear, load_pruned_diffusion_model  # noqa: E402
import orbit_x2v.dense.loader as loader_mod  # noqa: E402


class _TinyMod(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.lin = nn.Linear(dim, dim)


class _TinyAttn(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)


class _TinyDoubleBlock(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.img_mod = _TinyMod(dim)
        self.txt_mod = _TinyMod(dim)
        self.img_attn = _TinyAttn(dim)
        self.txt_attn = _TinyAttn(dim)
        self.img_mlp = nn.ModuleList([nn.Linear(dim, dim * 2), nn.Identity(), nn.Linear(dim * 2, dim)])
        self.txt_mlp = nn.ModuleList([nn.Linear(dim, dim * 2), nn.Identity(), nn.Linear(dim * 2, dim)])


class _TinySingleBlock(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.linear1 = nn.Linear(dim, dim * 3)
        self.linear2 = nn.Linear(dim * 3, dim)
        self.modulation = _TinyMod(dim)


class _TinyHYDM(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.double_blocks = nn.ModuleList([_TinyDoubleBlock(dim)])
        self.single_blocks = nn.ModuleList([_TinySingleBlock(dim)])


def test_strip_checkpoint_prefix_boundaries_and_no_recursive_strip() -> None:
    assert strip_checkpoint_prefix("model.diffusion_model.blocks.0.attn.weight") == (
        "blocks.0.attn.weight",
        "model.diffusion_model.",
    )
    assert strip_checkpoint_prefix("diffusion_model.double_blocks.0.img_attn.proj.weight") == (
        "double_blocks.0.img_attn.proj.weight",
        "diffusion_model.",
    )
    assert strip_checkpoint_prefix("model.model.layers.0.weight") == (
        "layers.0.weight",
        "model.model.",
    )
    # No recursive stripping of inner model.
    assert strip_checkpoint_prefix("model.diffusion_model.model.inner.weight") == (
        "model.inner.weight",
        "model.diffusion_model.",
    )
    # Non-destructive on transformer_blocks.* (must NOT treat as transformer.)
    assert strip_checkpoint_prefix("transformer_blocks.0.attn1.to_q.weight") == (
        "transformer_blocks.0.attn1.to_q.weight",
        "",
    )
    # Strips outer transformer. when wrapper structure is present
    assert strip_checkpoint_prefix(
        "transformer.double_blocks.0.img_attn.proj.weight",
        all_keys=("transformer.double_blocks.0.img_attn.proj.weight",),
    ) == ("double_blocks.0.img_attn.proj.weight", "transformer.")


def test_family_key_rules_canonicalization_and_lora_aliases() -> None:
    hy = HunyuanFluxKeyRules()
    assert hy.canonicalize_module("double_blocks.0.img_mod.linear") == "double_blocks.0.img_mod.lin"
    assert hy.canonicalize_module("double_blocks.0.img_attn_qkv") == "double_blocks.0.img_attn.qkv"
    assert hy.canonicalize_module("double_blocks.0.img_attn_proj") == "double_blocks.0.img_attn.proj"
    assert hy.canonicalize_module("double_blocks.0.img_mlp.fc1") == "double_blocks.0.img_mlp.0"
    assert hy.canonicalize_module("double_blocks.0.img_mlp.fc2") == "double_blocks.0.img_mlp.2"
    assert hy.canonicalize_module("single_blocks.0.modulation.linear") == "single_blocks.0.modulation.lin"
    assert hy.upstream_alias("double_blocks.0.img_attn.proj") == "double_blocks.0.img_attn_proj"

    dm = _TinyHYDM(8)
    hy_aliases = hy.build_lora_aliases(dm, {"double_blocks.0.img_attn.proj": dm.double_blocks[0].img_attn.proj})
    assert "diffusion_model.double_blocks.0.img_attn_proj" in hy_aliases

    wan = Wan22KeyRules()
    assert wan.canonicalize_module("blocks.0.attn1.to_q") == "blocks.0.self_attn.q"
    assert wan.canonicalize_module("vace_blocks.0.ffn.net.0.proj") == "vace_blocks.0.ffn.0"

    assert Ltx2KeyRules().family_id == "ltx2_av_dit"
    assert MiniMaxH3KeyRules().family_id == "minimax_h3_dense"


def test_key_remap_plan_quant_metadata_and_conflict_detection() -> None:
    plan = KeyRemapPlan(family_id="hunyuan_video_dense", prefix="diffusion_model.")
    qm_in = {
        "layers": {
            "diffusion_model.double_blocks.0.img_attn_proj": {"format": "asym_w4a8_int8"},
            "diffusion_model.double_blocks.0.img_mlp.fc1": {"format": "asym_w4a8_int8"},
        }
    }
    qm_out = plan.canonicalize_quant_metadata_layers(qm_in)
    assert qm_out is not None
    assert set(qm_out["layers"].keys()) == {
        "double_blocks.0.img_attn.proj",
        "double_blocks.0.img_mlp.0",
    }

    # Conflicting source keys onto the same canonical target must raise KeyConflictError
    with pytest.raises(KeyConflictError):
        plan.canonicalize_quant_metadata_layers(
            {
                "layers": {
                    "double_blocks.0.img_attn_proj": {"format": "asym_w4a8_int8"},
                    "double_blocks.0.img_attn.proj": {"format": "asym_w4a8_int8"},
                }
            }
        )


def test_resolve_and_validate_bypasses_atomic_guards() -> None:
    dm = _TinyHYDM(8)
    plan = KeyRemapPlan(family_id="hunyuan_video_dense")

    # 1. Incomplete pair
    _, issues = plan.resolve_and_validate_bypasses(
        dm=dm,
        lora_pairs={"double_blocks.0.img_attn_proj": {"A": torch.zeros(2, 8)}},
        svd_scale=1.0,
    )
    assert any("Incomplete" in i for i in issues)

    # 2. Bad rank / shape mismatch
    _, issues = plan.resolve_and_validate_bypasses(
        dm=dm,
        lora_pairs={"double_blocks.0.img_attn_proj": {"A": torch.zeros(2, 99), "B": torch.zeros(8, 2)}},
        svd_scale=1.0,
    )
    assert any("shape mismatch" in i for i in issues)

    # 3. Non-finite scale
    _, issues = plan.resolve_and_validate_bypasses(
        dm=dm,
        lora_pairs={"double_blocks.0.img_attn_proj": {"A": torch.zeros(2, 8), "B": torch.zeros(8, 2)}},
        svd_scale=float("nan"),
    )
    assert any("Non-finite" in i for i in issues)

    # 4. Duplicate conflicting bypasses -> rejected atomically with NO module mutated
    _, issues = plan.resolve_and_validate_bypasses(
        dm=dm,
        lora_pairs={
            "double_blocks.0.img_attn_proj": {"A": torch.zeros(2, 8), "B": torch.zeros(8, 2)},
            "double_blocks.0.img_attn.proj": {"A": torch.zeros(2, 8), "B": torch.zeros(8, 2)},
        },
        svd_scale=1.0,
    )
    assert any("Conflicting" in i for i in issues)
    assert not isinstance(dm.double_blocks[0].img_attn.proj, SVDQuantBypassLinear)


def test_load_pruned_diffusion_model_single_pass_upstream_hy_svdquant(monkeypatch, tmp_path: Path) -> None:
    """Verify upstream HYVideo keys + SVDQuant bypasses load in a single process_unet_state_dict pass."""
    ckpt = tmp_path / "hy15_upstream_svdq.safetensors"
    ckpt.write_bytes(b"mock")
    dim = 8
    rank = 2
    torch.manual_seed(11)
    w_proj = torch.randn(dim, dim)
    b_proj = torch.randn(dim)
    a_proj = torch.randn(rank, dim)
    b_lora = torch.randn(dim, rank)

    raw_sd = {
        "diffusion_model.img_in.proj.weight": torch.randn(dim, 16, 1, 1, 1),
        "diffusion_model.cond_type_embedding.weight": torch.randn(2, dim),
        "diffusion_model.double_blocks.0.img_attn_proj.weight": w_proj.clone(),
        "diffusion_model.double_blocks.0.img_attn_proj.bias": b_proj.clone(),
        "diffusion_model.double_blocks.0.img_attn_proj.lora_A": a_proj.clone(),
        "diffusion_model.double_blocks.0.img_attn_proj.lora_B": b_lora.clone(),
    }
    raw_meta = {
        "_quantization_metadata": json.dumps({"layers": {"diffusion_model.double_blocks.0.img_attn_proj": {"format": "asym_w4a8_int8"}}}),
        "orbit_x2v_svdquant": json.dumps({"rank": rank, "alpha": 4.0}),
    }

    process_calls = {"count": 0}
    dm = _TinyHYDM(dim)
    dm.cond_type_embedding = nn.Parameter(torch.zeros(2, dim))

    class _Cfg:
        supported_inference_dtypes = [torch.float32]
        quant_config = None
        unet_config = {}
        optimizations = {}
        custom_operations = None

        def set_inference_dtype(self, *_a, **_kw):
            pass

        def process_unet_state_dict(self, state_dict):
            process_calls["count"] += 1
            out = {}
            for k, v in state_dict.items():
                nk = k.replace("_attn_proj.", "_attn.proj.").replace("_mod.linear.", "_mod.lin.")
                out[nk] = v
            return out

        def get_model(self, _sd, _p):
            cfg_self = self

            class _M:
                model_config = cfg_self
                diffusion_model = dm
                manual_cast_dtype = None

                def to(self, *_a, **_kw):
                    return self

                def load_model_weights(self, sd, unet_prefix="", assign=False):
                    to_load = {k[len(unet_prefix):]: sd.pop(k) for k in list(sd.keys()) if k.startswith(unet_prefix)}
                    processed = self.model_config.process_unet_state_dict(to_load)
                    return self.diffusion_model.load_state_dict(processed, strict=False, assign=assign)

            return _M()

    cfg = _Cfg()
    comfy_pkg = types.ModuleType("comfy")
    comfy_pkg.utils = types.SimpleNamespace(
        load_torch_file=lambda _p, return_metadata=True: (dict(raw_sd), dict(raw_meta)),
        convert_old_quants=lambda sd, _p, metadata=None: (sd, metadata),
        state_dict_prefix_replace=lambda sd, m, filter_keys=True: {
            k[len("diffusion_model."):]: v for k, v in sd.items() if k.startswith("diffusion_model.")
        },
        calculate_parameters=lambda _sd: 64,
        weight_dtype=lambda _sd: torch.float32,
    )
    comfy_pkg.model_detection = types.SimpleNamespace(
        unet_prefix_from_state_dict=lambda _sd: "diffusion_model.",
        model_config_from_unet=lambda _sd, _p, metadata=None: cfg,
    )
    comfy_pkg.model_management = types.SimpleNamespace(
        get_torch_device=lambda: torch.device("cpu"),
        unet_offload_device=lambda: torch.device("cpu"),
        unet_dtype=lambda **_kw: torch.float32,
        unet_manual_cast=lambda *_a, **_kw: None,
        is_device_cpu=lambda _d: True,
        archive_model_dtypes=lambda _m: None,
        module_size=lambda _m: 64,
    )
    comfy_pkg.model_patcher = types.SimpleNamespace(
        CoreModelPatcher=lambda m, **_kw: types.SimpleNamespace(model=m, is_dynamic=lambda: False),
        ModelPatcher=lambda m, **_kw: types.SimpleNamespace(model=m, is_dynamic=lambda: False),
    )
    comfy_pkg.ops = types.SimpleNamespace(pick_operations=lambda *_a, **_kw: None)
    comfy_pkg.storage = types.SimpleNamespace(state_dict_fast_disk=lambda _sd: False)

    for name, mod in {
        "comfy": comfy_pkg,
        "comfy.utils": comfy_pkg.utils,
        "comfy.model_detection": comfy_pkg.model_detection,
        "comfy.model_management": comfy_pkg.model_management,
        "comfy.model_patcher": comfy_pkg.model_patcher,
        "comfy.ops": comfy_pkg.ops,
        "comfy.storage": comfy_pkg.storage,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(loader_mod, "_should_use_parallel_loader", lambda _p, _w: False)
    monkeypatch.setattr(loader_mod, "validate_h3_checkpoint_runtime", lambda *_a: None)

    patcher = load_pruned_diffusion_model(ckpt, parallel_workers=1)
    assert process_calls["count"] == 1
    # Instance observers cleaned up
    assert "process_unet_state_dict" not in cfg.__dict__
    assert "load_state_dict" not in dm.__dict__

    wrapped = dm.double_blocks[0].img_attn.proj
    assert isinstance(wrapped, SVDQuantBypassLinear)
    x = torch.randn(3, dim)
    y_actual = wrapped(x)
    y_expected = torch.nn.functional.linear(x, w_proj, b_proj) + 2.0 * torch.nn.functional.linear(
        torch.nn.functional.linear(x, wrapped.lora_A.to(x.dtype)),
        wrapped.lora_B.to(x.dtype),
    )
    assert float((y_actual - y_expected).abs().max().item()) < 1e-5

    audit = getattr(patcher, "_orbit_load_audit", None)
    assert audit is not None
    assert audit.load_verified is True
    assert audit.family_id == "hunyuan_video_dense"
    assert audit.family_features.get("attached_bypasses") == 1
    assert audit.unmapped_metadata == ()


def test_pkg_a1_segment_boundaries_minimax_gqa_and_conflict_guards() -> None:
    from orbit_x2v.dense.canonical_keys import FluxKeyRules, HunyuanVideoKeyRules

    hy = HunyuanVideoKeyRules()
    flux = FluxKeyRules()
    assert hy.family_id == "hunyuan_video_dense"
    assert flux.family_id == "flux_dense"

    # Strict path-segment boundaries must NOT corrupt mlp.fc10 or img_mod.linear2 (and inverse must not corrupt mlp.00 / lin2)
    assert hy.canonicalize_module("double_blocks.0.img_mlp.fc10") == "double_blocks.0.img_mlp.fc10"
    assert hy.canonicalize_module("double_blocks.0.img_mod.linear2") == "double_blocks.0.img_mod.linear2"
    assert hy.upstream_alias("double_blocks.0.img_mlp.00") == "double_blocks.0.img_mlp.00"
    assert hy.upstream_alias("double_blocks.0.img_mod.lin2") == "double_blocks.0.img_mod.lin2"
    assert flux.canonicalize_module("single_blocks.0.modulation.linear") == "single_blocks.0.modulation.lin"

    # MiniMaxH3 non-divisible qkv_proj out_features (e.g. GQA layout) must be skipped safely
    h3_rules = MiniMaxH3KeyRules()
    gqa_qkv = nn.Linear(8, 10)
    h3_dm = nn.Module()
    aliases = h3_rules.build_lora_aliases(h3_dm, {"blocks.0.attn.qkv_proj": gqa_qkv})
    assert not any("to_q" in k or "to_k" in k or "to_v" in k for k in aliases)

    # record_observed_map rejects conflicting target for same source key
    plan = KeyRemapPlan(family_id="hunyuan_video_dense")
    plan.record_observed_map({"a.weight": "b.weight"})
    plan.record_observed_map({"a.weight": "b.weight"})  # identical allowed
    with pytest.raises(KeyConflictError):
        plan.record_observed_map({"a.weight": "c.weight"})


def test_pkg_a1_bypass_priority_ambiguity_linear_contract_and_metadata_reconcile() -> None:
    dm = _TinyHYDM(8)
    dm.nonlin = nn.Identity()
    dm.alt_proj = nn.Linear(8, 8)
    dm.alias_ref = dm.double_blocks[0].img_attn.proj

    # 1. Observed + diffusers->observed chained priority beats raw
    plan = KeyRemapPlan(family_id="hunyuan_video_dense")
    plan.record_observed_map({"upstream.block0.weight": "diff.block0.weight"}, is_diffusers=True)
    plan.record_observed_map({"diff.block0.weight": "double_blocks.0.img_attn.proj.weight"}, is_diffusers=False)
    resolved = plan.resolve_bypass_target("upstream.block0", dm=dm)
    assert resolved is not None and resolved[0] == "double_blocks.0.img_attn.proj"

    # 2. Ambiguous observed candidates resolving to distinct modules in same tier -> KeyConflictError
    ambig_plan = KeyRemapPlan(family_id="hunyuan_video_dense")
    ambig_plan.record_observed_map({"ambig.weight": "double_blocks.0.img_attn.proj.weight"})
    ambig_plan.record_observed_map({"ambig.bias": "alt_proj.bias"})
    with pytest.raises(KeyConflictError):
        ambig_plan.resolve_bypass_target("ambig", dm=dm)

    # 3. Non-linear module, non-floating A/B, and aliased duplicate module id(target_mod) rejected atomically
    _, issues_nonlin = plan.resolve_and_validate_bypasses(
        dm=dm,
        lora_pairs={"nonlin": {"A": torch.zeros(2, 8), "B": torch.zeros(8, 2)}},
    )
    assert any("2D linear" in i for i in issues_nonlin)

    _, issues_dtype = plan.resolve_and_validate_bypasses(
        dm=dm,
        lora_pairs={"alt_proj": {"A": torch.zeros(2, 8, dtype=torch.int8), "B": torch.zeros(8, 2, dtype=torch.int8)}},
    )
    assert any("Non-floating" in i for i in issues_dtype)

    _, issues_alias = plan.resolve_and_validate_bypasses(
        dm=dm,
        lora_pairs={
            "double_blocks.0.img_attn.proj": {"A": torch.zeros(2, 8), "B": torch.zeros(8, 2)},
            "alias_ref": {"A": torch.zeros(2, 8), "B": torch.zeros(8, 2)},
        },
    )
    assert any("share target module" in i for i in issues_alias)

    # 4. reconcile_quant_metadata flags phantom layers while accepting resolvable canonical layers
    rec = plan.reconcile_quant_metadata(
        dm=dm,
        raw_quant_metadata={
            "layers": {
                "diffusion_model.double_blocks.0.img_attn_proj": {"format": "asym_w4a8_int8"},
                "diffusion_model.blocks.999.nonexistent": {"format": "asym_w4a8_int8"},
            }
        },
    )
    assert rec.mapped_layers == ("diffusion_model.double_blocks.0.img_attn_proj",)
    assert rec.unmapped_layers == ("diffusion_model.blocks.999.nonexistent",)
    assert plan.unmapped_metadata_layers == ["diffusion_model.blocks.999.nonexistent"]


def test_pkg_a1_loader_reconciles_phantom_metadata_without_hiding_errors(monkeypatch, tmp_path: Path) -> None:
    ckpt = tmp_path / "phantom_meta.safetensors"
    ckpt.write_bytes(b"mock")
    dm = _TinyHYDM(8)
    raw_sd = {
        "double_blocks.0.img_attn_proj.weight": torch.randn(8, 8),
    }
    raw_meta = {
        "_quantization_metadata": json.dumps(
            {
                "layers": {
                    "double_blocks.0.img_attn_proj": {"format": "fp8_e4m3fn"},
                    "blocks.404.missing_layer": {"format": "fp8_e4m3fn"},
                }
            }
        )
    }

    class _Cfg:
        supported_inference_dtypes = [torch.float32]
        quant_config = None
        unet_config = {}
        optimizations = {}
        custom_operations = None

        def set_inference_dtype(self, *_a, **_kw):
            pass

        def process_unet_state_dict(self, state_dict):
            return {k.replace("_attn_proj.", "_attn.proj."): v for k, v in state_dict.items()}

        def get_model(self, _sd, _p):
            cfg_self = self

            class _M:
                model_config = cfg_self
                diffusion_model = dm
                manual_cast_dtype = None

                def to(self, *_a, **_kw):
                    return self

                def load_model_weights(self, sd, unet_prefix="", assign=False):
                    to_load = {k[len(unet_prefix):]: sd.pop(k) for k in list(sd.keys())}
                    processed = self.model_config.process_unet_state_dict(to_load)
                    return self.diffusion_model.load_state_dict(processed, strict=False, assign=assign)

            return _M()

    cfg = _Cfg()
    comfy_pkg = types.ModuleType("comfy")
    comfy_pkg.utils = types.SimpleNamespace(
        load_torch_file=lambda _p, return_metadata=True: (dict(raw_sd), dict(raw_meta)),
        convert_old_quants=lambda sd, _p, metadata=None: (sd, metadata),
        state_dict_prefix_replace=lambda sd, _m, filter_keys=True: sd,
        calculate_parameters=lambda _sd: 64,
        weight_dtype=lambda _sd: torch.float32,
    )
    comfy_pkg.model_detection = types.SimpleNamespace(
        unet_prefix_from_state_dict=lambda _sd: "",
        model_config_from_unet=lambda _sd, _p, metadata=None: cfg,
    )
    comfy_pkg.model_management = types.SimpleNamespace(
        get_torch_device=lambda: torch.device("cpu"),
        unet_offload_device=lambda: torch.device("cpu"),
        unet_dtype=lambda **_kw: torch.float32,
        unet_manual_cast=lambda *_a, **_kw: None,
        is_device_cpu=lambda _d: True,
        archive_model_dtypes=lambda _m: None,
        module_size=lambda _m: 64,
    )
    comfy_pkg.model_patcher = types.SimpleNamespace(
        CoreModelPatcher=lambda m, **_kw: types.SimpleNamespace(model=m, is_dynamic=lambda: False),
        ModelPatcher=lambda m, **_kw: types.SimpleNamespace(model=m, is_dynamic=lambda: False),
    )
    comfy_pkg.ops = types.SimpleNamespace(pick_operations=lambda *_a, **_kw: None)
    comfy_pkg.storage = types.SimpleNamespace(state_dict_fast_disk=lambda _sd: False)

    for name, mod in {
        "comfy": comfy_pkg,
        "comfy.utils": comfy_pkg.utils,
        "comfy.model_detection": comfy_pkg.model_detection,
        "comfy.model_management": comfy_pkg.model_management,
        "comfy.model_patcher": comfy_pkg.model_patcher,
        "comfy.ops": comfy_pkg.ops,
        "comfy.storage": comfy_pkg.storage,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(loader_mod, "_should_use_parallel_loader", lambda _p, _w: False)
    monkeypatch.setattr(loader_mod, "validate_h3_checkpoint_runtime", lambda *_a: None)

    patcher = load_pruned_diffusion_model(ckpt, parallel_workers=1)
    audit = getattr(patcher, "_orbit_load_audit", None)
    assert audit is not None
    assert "blocks.404.missing_layer" in audit.unmapped_metadata
    assert audit.strict_ok is False
    assert audit.audit_status == "failed"
