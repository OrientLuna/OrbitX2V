"""Tests for generic multi-family Hessian calibration bridge (quantize_calibrate.py)."""

from __future__ import annotations

from pathlib import Path

import pytest


def _make_synthetic_wan22_module(n_blocks: int = 4, dim: int = 256):
    import torch
    import torch.nn as nn

    class _Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = nn.Linear(dim, dim, bias=False)
            self.k = nn.Linear(dim, dim, bias=False)
            self.v = nn.Linear(dim, dim, bias=False)
            self.o = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = self.q(x), self.k(x), self.v(x)
            return self.o(q + k + v)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _Attn()
            self.cross_attn = _Attn()
            self.ffn = nn.Sequential(nn.Linear(dim, dim, bias=False), nn.GELU(), nn.Linear(dim, dim, bias=False))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attn(x)
            x = x + self.cross_attn(x)
            return x + self.ffn(x)

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_Block() for _ in range(n_blocks)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for blk in self.blocks:
                x = blk(x)
            return x

    return _Model()


def _make_synthetic_ltx25_module(n_blocks: int = 4, dim: int = 256):
    import torch
    import torch.nn as nn

    class _Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.to_q = nn.Linear(dim, dim, bias=False)
            self.to_k = nn.Linear(dim, dim, bias=False)
            self.to_v = nn.Linear(dim, dim, bias=False)
            self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.to_out[0](self.to_q(x) + self.to_k(x) + self.to_v(x))

    class _FF(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.ModuleList([nn.Module(), nn.Identity(), nn.Linear(dim, dim, bias=False)])
            self.net[0].proj = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net[2](self.net[0].proj(x))

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn1 = _Attn()
            self.ff = _FF()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn1(x)
            return x + self.ff(x)

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = nn.ModuleList([_Block() for _ in range(n_blocks)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for blk in self.transformer_blocks:
                x = blk(x)
            return x

    return _Model()


def test_generic_collector_dedup_chunk_parity_and_legacy_loader(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    from orbit_x2v.comfy_bridge.quantize_calibrate import (
        GenericBlockHessianCollector,
        load_block_hessians,
        save_block_hessians,
    )
    from orbit_x2v.quantize.profiles import discover_model_layers
    from orbit_x2v.quantize.streaming import read_safetensors_header_cpu

    torch.manual_seed(0)
    for builder, name in ((_make_synthetic_wan22_module, "wan22"), (_make_synthetic_ltx25_module, "ltx25")):
        mod = builder(n_blocks=4, dim=256).eval()
        st_path = tmp_path / f"{name}.safetensors"
        save_file({k: v.detach().cpu() for k, v in mod.state_dict().items()}, str(st_path))
        hdr, _ = read_safetensors_header_cpu(st_path)
        _fam, _kp, layers = discover_model_layers(hdr)
        by_block: dict[int, list] = {}
        for ld in layers:
            by_block.setdefault(int(ld.block_idx or 0), []).append(ld)

        x = torch.randn((2, 16, 256), dtype=torch.float32)

        c2_dir = tmp_path / f"{name}_c2"
        c4_dir = tmp_path / f"{name}_c4"
        r2 = GenericBlockHessianCollector(mod, by_block, max_vram_gib=0.0, max_ram_gib=8.0, blocks_per_pass=2).collect_chunks(
            lambda: mod(x), c2_dir
        )
        r4 = GenericBlockHessianCollector(mod, by_block, max_vram_gib=0.0, max_ram_gib=8.0, blocks_per_pass=4).collect_chunks(
            lambda: mod(x), c4_dir
        )
        assert r2["passes"] == 2 and r4["passes"] == 1
        assert r2["misses"] == 4 and r4["misses"] == 4

        # Cache hit on re-run skips collection completely
        r_hit = GenericBlockHessianCollector(mod, by_block, max_vram_gib=0.0, max_ram_gib=8.0, blocks_per_pass=2).collect_chunks(
            lambda: (_ for _ in ()).throw(AssertionError("should not run")), c2_dir
        )
        assert r_hit["hits"] == 4 and r_hit["misses"] == 0

        # Chunk parity + shared-tensor identity
        b0_2 = load_block_hessians(c2_dir / "block_00_hess.pt")
        b0_4 = load_block_hessians(c4_dir / "block_00_hess.pt")
        assert set(b0_2) == set(b0_4)
        for lname in b0_2:
            assert torch.allclose(b0_2[lname].matrix, b0_4[lname].matrix, atol=1e-6, rtol=1e-5)

        if name == "wan22":
            # q/k/v in self_attn share exact same tensor object
            assert b0_2["blocks.0.self_attn.q"].matrix is b0_2["blocks.0.self_attn.k"].matrix
            assert b0_2["blocks.0.self_attn.q"].matrix is b0_2["blocks.0.self_attn.v"].matrix
        else:
            assert b0_2["transformer_blocks.0.attn1.to_q"].matrix is b0_2["transformer_blocks.0.attn1.to_k"].matrix

        # Legacy per-layer cache backward compatibility
        leg_p = tmp_path / f"{name}_legacy.pt"
        torch.save({ln: {"matrix": st.matrix, "n_tokens": st.n_tokens} for ln, st in b0_2.items()}, leg_p)
        b0_leg = load_block_hessians(leg_p)
        for ln in b0_2:
            assert torch.equal(b0_leg[ln].matrix, b0_2[ln].matrix)


def test_run_generic_streaming_ldlq_e2e_and_manifest_guard(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    from orbit_x2v.comfy_bridge.quantize_calibrate import GenericBlockHessianCollector, run_generic_streaming_ldlq
    from orbit_x2v.quantize import verify_quantized_checkpoint
    from orbit_x2v.quantize.profiles import discover_model_layers
    from orbit_x2v.quantize.streaming import read_safetensors_header_cpu

    torch.manual_seed(1)
    mod = _make_synthetic_wan22_module(n_blocks=2, dim=256).eval()
    src_p = tmp_path / "wan22_src.safetensors"
    save_file({k: v.detach().cpu() * 0.05 for k, v in mod.state_dict().items()}, str(src_p))
    hdr, _ = read_safetensors_header_cpu(src_p)
    _fam, _kp, layers = discover_model_layers(hdr)
    by_block: dict[int, list] = {}
    for ld in layers:
        by_block.setdefault(int(ld.block_idx or 0), []).append(ld)
    x = torch.randn((2, 32, 256), dtype=torch.float32)

    hdir = tmp_path / "hess_wan22"

    def _calib_fn(hd: Path, b_ids: list[int]):
        col = GenericBlockHessianCollector(mod, by_block, max_vram_gib=0.0, max_ram_gib=8.0, blocks_per_pass=1)
        return col.collect_chunks(lambda: mod(x), hd, block_ids=b_ids)

    # 1) ConvRot W4A8 LDLQ
    out_w4 = tmp_path / "wan22_w4a8.safetensors"
    rep_w4 = run_generic_streaming_ldlq(
        src_p,
        out_w4,
        solver_name="convrot_ldlq",
        target_format="w4a8",
        hessian_cache_dir=hdir,
        max_vram_gib=0.0,
        max_ram_gib=8.0,
        calib_fn=_calib_fn,
    )
    assert rep_w4["n_quantized_layers"] == len(layers)
    assert rep_w4["calibration"]["misses"] == 2
    ver_w4 = verify_quantized_checkpoint(out_w4, sample_layers=4, check_dequant=True, compare_source=src_p)
    assert ver_w4["ok"] is True
    assert ver_w4["source_comparison"]["mean_sqnr_db"] > 15.0

    # 2) Reuse cached Hessians for NVFP4 LDLQ + group_act_order
    out_nv = tmp_path / "wan22_nvfp4.safetensors"
    rep_nv = run_generic_streaming_ldlq(
        src_p,
        out_nv,
        solver_name="nvfp4_ldlq",
        target_format="nvfp4",
        scale_rule="four_over_six_ulp",
        group_act_order=True,
        hessian_cache_dir=hdir,
        max_vram_gib=0.0,
        max_ram_gib=8.0,
    )
    assert rep_nv["n_quantized_layers"] == len(layers)
    assert rep_nv["calibration"]["hits"] == 2 and rep_nv["calibration"]["misses"] == 0
    ver_nv = verify_quantized_checkpoint(out_nv, sample_layers=4, check_dequant=True, compare_source=src_p)
    assert ver_nv["ok"] is True
    assert ver_nv["source_comparison"]["mean_sqnr_db"] > 15.0

    # 3) Manifest mismatch (different steps_per_scene) MUST fail
    with pytest.raises(ValueError, match="manifest mismatch"):
        run_generic_streaming_ldlq(
            src_p,
            tmp_path / "bad.safetensors",
            solver_name="convrot_ldlq",
            target_format="w4a8",
            steps_per_scene=9,
            hessian_cache_dir=hdir,
            max_vram_gib=0.0,
            max_ram_gib=8.0,
        )

    # 4) Switching between two complete Hessian caches MUST invalidate --resume fingerprint
    import shutil
    hdir2 = tmp_path / "hess_wan22_copy"
    shutil.copytree(hdir, hdir2)
    wdir = tmp_path / "journal_calib"
    run_generic_streaming_ldlq(
        src_p,
        tmp_path / "out_j1.safetensors",
        solver_name="convrot_ldlq",
        target_format="w4a8",
        hessian_cache_dir=hdir,
        work_dir=wdir,
        max_vram_gib=0.0,
        max_ram_gib=8.0,
    )
    with pytest.raises(ValueError, match="fingerprint"):
        run_generic_streaming_ldlq(
            src_p,
            tmp_path / "out_j2.safetensors",
            solver_name="convrot_ldlq",
            target_format="w4a8",
            hessian_cache_dir=hdir2,
            work_dir=wdir,
            resume=True,
            max_vram_gib=0.0,
            max_ram_gib=8.0,
        )

    # 5) calib_content_id mismatch rejects reusing another scene's cache
    cd1 = tmp_path / "cd1"
    cd1.mkdir()
    torch.save({"latent": torch.zeros((1, 4))}, cd1 / "s0.pt")
    with pytest.raises(ValueError, match="calib_content_id"):
        run_generic_streaming_ldlq(
            src_p,
            tmp_path / "bad_c.safetensors",
            calib_dir=cd1,
            solver_name="convrot_ldlq",
            target_format="w4a8",
            hessian_cache_dir=hdir,
            max_vram_gib=0.0,
            max_ram_gib=8.0,
        )

    # 6) Unknown _schema & missing required_layers raise ValueError
    from orbit_x2v.comfy_bridge.quantize_calibrate import load_block_hessians
    bad_sch = tmp_path / "bad_schema.pt"
    torch.save({"_schema": "unknown_v99", "groups": {}, "layer_to_group": {}}, bad_sch)
    with pytest.raises(ValueError, match="Unsupported Hessian cache schema"):
        load_block_hessians(bad_sch)
    with pytest.raises(ValueError, match="missing required layers"):
        load_block_hessians(hdir / "block_00_hess.pt", required_layers=["blocks.0.does_not_exist"])


def test_comfy_calibration_av_pack_custom_sigmas_and_cfg1_fast_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    import torch

    from orbit_x2v.comfy_bridge.quantize_calibrate import _run_comfy_calibration_forwards

    calls: list[dict] = []

    class _FakeModel:
        def __init__(self) -> None:
            self.diffusion_model = _make_synthetic_ltx25_module(n_blocks=1, dim=64).eval()

    class _FakeMP:
        def __init__(self) -> None:
            self.model = _FakeModel()

        def get_model_object(self, name: str):
            assert name == "model_sampling"
            return object()

        def detach(self, unpatch_all: bool = True) -> None:
            pass

    class _FakeBasicGuider:
        @staticmethod
        def execute(mp, cond):
            calls.append({"guider": "basic", "cond": cond})
            return ("basic_guider",)

    class _FakeCFGGuider:
        @staticmethod
        def execute(mp, pos, neg, cfg):
            calls.append({"guider": "cfg", "cfg": cfg})
            return ("cfg_guider",)

    class _FakeKSamplerSelect:
        @staticmethod
        def execute(name: str):
            return (f"sampler:{name}",)

    class _FakeRandomNoise:
        @staticmethod
        def execute(seed: int):
            return (f"noise:{seed}",)

    class _FakeSamplerCustomAdvanced:
        @staticmethod
        def execute(noise, guider, sampler, sigmas, latent):
            calls.append({"noise": noise, "guider": guider, "sampler": sampler, "sigmas": sigmas.clone(), "latent": latent})
            return (latent,)

    class _FakeLTXVConcatAVLatent:
        @staticmethod
        def execute(video_latent, audio_latent):
            calls.append({"concat": (video_latent, audio_latent)})
            return ({"samples": "concat_av_nested"},)

    comfy_mod = types.ModuleType("comfy")
    mm_mod = types.ModuleType("comfy.model_management")
    mm_mod.unload_all_models = lambda: None
    mm_mod.soft_empty_cache = lambda: None
    samplers_mod = types.ModuleType("comfy.samplers")
    samplers_mod.calculate_sigmas = lambda ms, sched, steps: torch.linspace(1.0, 0.0, steps + 1)
    sd_mod = types.ModuleType("comfy.sd")
    sd_mod.load_diffusion_model = lambda path: _FakeMP()
    comfy_mod.model_management = mm_mod
    comfy_mod.samplers = samplers_mod
    comfy_mod.sd = sd_mod

    ce_mod = types.ModuleType("comfy_extras")
    ncs_mod = types.ModuleType("comfy_extras.nodes_custom_sampler")
    ncs_mod.CFGGuider = _FakeCFGGuider
    ncs_mod.BasicGuider = _FakeBasicGuider
    ncs_mod.KSamplerSelect = _FakeKSamplerSelect
    ncs_mod.RandomNoise = _FakeRandomNoise
    ncs_mod.SamplerCustomAdvanced = _FakeSamplerCustomAdvanced
    nlt_mod = types.ModuleType("comfy_extras.nodes_lt")
    nlt_mod.LTXVConcatAVLatent = _FakeLTXVConcatAVLatent

    for mname, mod_obj in (
        ("comfy", comfy_mod),
        ("comfy.model_management", mm_mod),
        ("comfy.samplers", samplers_mod),
        ("comfy.sd", sd_mod),
        ("comfy_extras", ce_mod),
        ("comfy_extras.nodes_custom_sampler", ncs_mod),
        ("comfy_extras.nodes_lt", nlt_mod),
    ):
        monkeypatch.setitem(sys.modules, mname, mod_obj)

    cdir = tmp_path / "calib_av"
    cdir.mkdir()
    custom_sigmas = torch.tensor([1.0, 0.99, 0.9, 0.5, 0.0], dtype=torch.float32)
    # 1) Plain-tensor A/V pack with cfg=1.0 + custom sigmas (must load cleanly under weights_only=True)
    torch.save(
        {
            "positive": [[torch.zeros((1, 2, 4)), {}]],
            "negative": [[torch.zeros((1, 2, 4)), {}]],
            "video_latent": {"samples": torch.zeros((1, 4, 2, 2, 2))},
            "audio_latent": {"samples": torch.zeros((1, 2, 4, 4))},
            "av_concat": "ltxv",
            "sigmas": custom_sigmas,
            "cfg": 1.0,
            "seed": 4101,
        },
        cdir / "p1.pt",
    )
    # 2) Standard latent pack with cfg=3.5 + stride_sigmas
    torch.save(
        {
            "positive": [[torch.ones((1, 2, 4)), {}]],
            "negative": [[torch.zeros((1, 2, 4)), {}]],
            "latent": {"samples": torch.zeros((1, 4))},
            "sigmas": custom_sigmas,
            "stride_sigmas": True,
            "cfg": 3.5,
            "seed": 4102,
        },
        cdir / "p2.pt",
    )

    hdir = tmp_path / "hess_av"
    from orbit_x2v.quantize.contracts import LayerDescriptor

    fake_ld = LayerDescriptor(
        name="transformer_blocks.0.attn1.to_q",
        out_features=64,
        in_features=64,
        block_idx=0,
    )
    # Attach forward call in sampler mock so HessianAccumulator receives valid activations
    orig_exec = _FakeSamplerCustomAdvanced.execute

    def _exec_with_fwd(noise, guider, sampler, sigmas, latent):
        res = orig_exec(noise, guider, sampler, sigmas, latent)
        # Trigger pre-hook on real module
        mp_ref.model.diffusion_model(torch.randn((1, 4, 64)))
        return res

    mp_ref = _FakeMP()
    sd_mod.load_diffusion_model = lambda path: mp_ref
    _FakeSamplerCustomAdvanced.execute = staticmethod(_exec_with_fwd)

    res = _run_comfy_calibration_forwards(
        tmp_path / "dummy.safetensors",
        cdir,
        by_block={0: [fake_ld]},
        block_ids=[0],
        hess_dir=hdir,
        steps_per_scene=2,
        blocks_per_pass=1,
        max_vram_gib=0.0,
        max_ram_gib=8.0,
    )
    assert res["misses"] == 1
    assert any("concat" in c for c in calls)
    guider_calls = [c for c in calls if "guider" in c and "noise" not in c]
    assert guider_calls[0]["guider"] == "basic"
    assert guider_calls[1]["guider"] == "cfg" and guider_calls[1]["cfg"] == 3.5
    samp_calls = [c for c in calls if "noise" in c]
    assert len(samp_calls) == 2
    assert samp_calls[0]["latent"] == {"samples": "concat_av_nested"}
    assert torch.allclose(samp_calls[0]["sigmas"], custom_sigmas[:3])
    assert torch.allclose(samp_calls[1]["sigmas"], torch.tensor([1.0, 0.9, 0.0]))
    assert samp_calls[0]["guider"] == "basic_guider"
    assert samp_calls[1]["guider"] == "cfg_guider"

    # Bad sigmas shape / schedule values / oversized length raise ValueError
    for bad_name, bad_sig, match in (
        ("short", torch.tensor([1.0]), "length 1"),
        ("zero_mid", torch.tensor([1.0, 0.0, 0.0]), "invalid 'sigmas'"),
        ("nan", torch.tensor([1.0, float("nan"), 0.0]), "invalid 'sigmas'"),
        ("increasing", torch.tensor([0.5, 0.9, 0.0]), "invalid 'sigmas'"),
        ("huge", torch.linspace(1.0, 0.0, 4097), "out of bounds"),
    ):
        cdir_bad = tmp_path / f"calib_bad_{bad_name}"
        cdir_bad.mkdir()
        torch.save({"latent": {"samples": torch.zeros((1,))}, "cond": [], "sigmas": bad_sig}, cdir_bad / "bad.pt")
        with pytest.raises(ValueError, match=match):
            _run_comfy_calibration_forwards(
                tmp_path / "dummy.safetensors",
                cdir_bad,
                by_block={0: [fake_ld]},
                block_ids=[0],
                hess_dir=tmp_path / f"hess_bad_{bad_name}",
                steps_per_scene=2,
                blocks_per_pass=1,
                max_vram_gib=0.0,
                max_ram_gib=8.0,
            )

    # Manifest without calib_semantics is rejected for non-H3 family
    from orbit_x2v.comfy_bridge.quantize_calibrate import _validate_or_init_manifest
    import json
    legacy_mdir = tmp_path / "legacy_non_h3"
    legacy_mdir.mkdir()
    (legacy_mdir / "manifest.json").write_text(
        json.dumps({"source_content_id": "abc", "family": "ltx25", "steps_per_scene": 4, "normalization": "mean_token_outer_v1"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="calib_semantics"):
        _validate_or_init_manifest(
            legacy_mdir,
            [0],
            {
                "source_content_id": "abc",
                "family": "ltx25",
                "steps_per_scene": 4,
                "normalization": "mean_token_outer_v1",
                "calib_semantics": "comfy_calib_v2",
            },
        )


def test_hessian_accumulator_tiled_gpu_gram_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from orbit_x2v.quantize.streaming import HessianAccumulator

    torch.manual_seed(7)
    # 1) Non-divisible tile boundary (193 % 64 == 1) directly on CPU
    k = 193
    x = torch.randn((300, k), dtype=torch.float32)
    ref_acc = HessianAccumulator(k, device="cpu", chunk_size=128, allow_gpu_gram=False)
    ref_acc.update(x)
    ref = ref_acc.finalize(to_cpu=True).matrix

    tiled_acc = HessianAccumulator(k, device="cpu", chunk_size=96)
    monkeypatch.setattr(tiled_acc, "_GPU_GRAM_TILE_K", 64)
    tiled_acc._update_cpu_via_gpu_gram(x)
    got_tiled = tiled_acc.finalize(to_cpu=True).matrix
    assert tiled_acc.n_tokens == 300
    assert torch.allclose(got_tiled, ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(got_tiled, got_tiled.T, atol=0.0)

    # 2) Non-divisible tile boundary on CUDA (if available) + allow_gpu_gram=False guard
    if torch.cuda.is_available():
        x_cuda = x.cuda()
        # allow_gpu_gram=False MUST NOT invoke _update_cpu_via_gpu_gram
        acc_nogpu = HessianAccumulator(k, device="cpu", chunk_size=128, allow_gpu_gram=False)
        monkeypatch.setattr(
            acc_nogpu,
            "_update_cpu_via_gpu_gram",
            lambda _t: (_ for _ in ()).throw(AssertionError("GPU gram must not run when disabled")),
        )
        acc_nogpu.update(x_cuda)
        assert torch.allclose(acc_nogpu.finalize(to_cpu=True).matrix, ref, rtol=1e-5, atol=1e-5)

        # Single-tile CUDA->CPU path with TF32 disabled (assert helper actually ran)
        ran_single = False
        acc_single = HessianAccumulator(k, device="cpu", chunk_size=128, allow_gpu_gram=True)
        orig_single = acc_single._update_cpu_via_gpu_gram

        def _spy_single(t):
            nonlocal ran_single
            ran_single = True
            return orig_single(t)

        monkeypatch.setattr(acc_single, "_update_cpu_via_gpu_gram", _spy_single)
        acc_single.update(x_cuda)
        assert ran_single
        assert torch.allclose(acc_single.finalize(to_cpu=True).matrix, ref, rtol=1e-4, atol=1e-4)

        # Multi-tile CUDA->CPU path (193 with tile_k=64 -> 4x4 tiles incl. 1-col remainder)
        ran_mt = False
        acc_mt = HessianAccumulator(k, device="cpu", chunk_size=96, allow_gpu_gram=True)
        monkeypatch.setattr(acc_mt, "_GPU_GRAM_TILE_K", 64)
        orig_mt = acc_mt._update_cpu_via_gpu_gram

        def _spy_mt(t):
            nonlocal ran_mt
            ran_mt = True
            return orig_mt(t)

        monkeypatch.setattr(acc_mt, "_update_cpu_via_gpu_gram", _spy_mt)
        acc_mt.update(x_cuda)
        assert ran_mt
        got_mt = acc_mt.finalize(to_cpu=True).matrix
        assert torch.allclose(got_mt, ref, rtol=1e-4, atol=1e-4)
        assert torch.allclose(got_mt, got_mt.T, atol=0.0)


def test_hybrid_collector_assign_and_oom_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from orbit_x2v.comfy_bridge import quantize_calibrate
    from orbit_x2v.comfy_bridge.quantize_calibrate import GenericBlockHessianCollector, load_block_hessians
    from orbit_x2v.quantize.contracts import LayerDescriptor

    torch.manual_seed(11)
    mod = _make_synthetic_ltx25_module(n_blocks=4, dim=64).eval()
    by_block: dict[int, list[LayerDescriptor]] = {}
    for b in range(4):
        by_block[b] = [
            LayerDescriptor(
                name=f"transformer_blocks.{b}.attn1.to_q",
                out_features=64,
                in_features=64,
                block_idx=b,
                shared_input_group=f"b{b}.qkv",
            ),
            LayerDescriptor(
                name=f"transformer_blocks.{b}.attn1.to_k",
                out_features=64,
                in_features=64,
                block_idx=b,
                shared_input_group=f"b{b}.qkv",
            ),
            LayerDescriptor(
                name=f"transformer_blocks.{b}.attn1.to_out.0",
                out_features=64,
                in_features=64,
                block_idx=b,
            ),
        ]

    # Simulate CUDA available with room for exactly 2 blocks of Hessian (~32 KiB each for 2x 64x64 f32)
    per_blk_b = 2 * 4 * 64 * 64
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a, **_kw: (per_blk_b * 2 + 1024, per_blk_b * 8))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    collector = GenericBlockHessianCollector(
        mod,
        by_block,
        max_vram_gib=16.0,
        max_ram_gib=8.0,
        blocks_per_pass=4,
        vram_reserve_bytes=0,
        gpu_blocks_cap=2,
    )
    devs = collector._assign_block_devices([0, 1, 2, 3])
    assert devs == {0: "cuda", 1: "cuda", 2: "cpu", 3: "cpu"}

    # Simulate CUDA OOM on HessianAccumulator init with device="cuda" -> falls back cleanly to CPU with exact parity
    orig_init = quantize_calibrate.HessianAccumulator.__init__

    def _oom_on_cuda(self, in_features: int, *, device: str = "cuda", chunk_size: int = 4096, allow_gpu_gram: bool = True):
        if device == "cuda":
            raise torch.cuda.OutOfMemoryError("injected CUDA OOM for HessianAccumulator")
        return orig_init(self, in_features, device=device, chunk_size=chunk_size, allow_gpu_gram=allow_gpu_gram)

    monkeypatch.setattr(quantize_calibrate.HessianAccumulator, "__init__", _oom_on_cuda)

    x = torch.randn((2, 16, 64), dtype=torch.float32)
    ref_dir = tmp_path / "hess_ref"
    hyb_dir = tmp_path / "hess_hyb"
    GenericBlockHessianCollector(mod, by_block, max_vram_gib=0.0, max_ram_gib=8.0, blocks_per_pass=4, force_cpu_accum=True).collect_chunks(
        lambda: mod(x), ref_dir
    )
    rep = collector.collect_chunks(lambda: mod(x), hyb_dir)
    assert rep["strategy"] == "multipass"
    assert rep["gpu_blocks_total"] == 0
    assert rep["ram_blocks_total"] == 4
    for b in range(4):
        hr = load_block_hessians(ref_dir / f"block_{b:02d}_hess.pt")
        hg = load_block_hessians(hyb_dir / f"block_{b:02d}_hess.pt")
        for ln in hr:
            assert torch.allclose(hg[ln].matrix, hr[ln].matrix, atol=1e-6, rtol=1e-5)


def test_sequential_replay_ltxav_inplace_partial_and_sanitization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types
    import safetensors
    import torch
    import torch.nn as nn
    from safetensors.torch import save_file

    from orbit_x2v.comfy_bridge.nvme_calibration import (
        CheckpointTensorIndex,
        _make_meta_placeholder,
        _resolve_owner_and_attr,
        _set_leaf_tensor,
    )
    from orbit_x2v.comfy_bridge.quantize_calibrate import (
        GenericBlockHessianCollector,
        _SequentialIneligibleError,
        _run_nvme_sequential_replay,
        _sanitize_transformer_options,
        load_block_hessians,
    )
    from orbit_x2v.quantize.contracts import LayerDescriptor
    from orbit_x2v.quantize.writer import SafetensorsStreamReader

    monkeypatch.setattr(
        safetensors,
        "safe_open",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Sequential replay must never call safetensors.safe_open")),
    )

    class CompressedTimestep:
        __slots__ = ("data", "patches_per_frame")

        def __init__(self, tensor: torch.Tensor, patches_per_frame: int, per_frame: bool = False) -> None:
            self.data = tensor
            self.patches_per_frame = patches_per_frame

    class _AVBlock(nn.Module):
        def __init__(self, vdim: int = 32, adim: int = 16) -> None:
            super().__init__()
            self.v_proj = nn.Linear(vdim, vdim, bias=False)
            self.a_proj = nn.Linear(adim, adim, bias=False)

        def forward(
            self,
            x: tuple[torch.Tensor, torch.Tensor],
            v_timestep: Any = None,
            transformer_options: dict[str, Any] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            vx, ax = x
            ts_bias = v_timestep.data.mean() if v_timestep is not None else 0.0
            opt_scale = 1.0 + 0.01 * float((transformer_options or {}).get("block_index", 0))
            # Mutate inputs in-place exactly like ComfyUI BasicAVTransformerBlock
            vx.add_(self.v_proj(vx) * opt_scale + ts_bias)
            ax.add_(self.a_proj(ax) * opt_scale)
            return vx, ax

    class _AVModel(nn.Module):
        def __init__(self, n_blocks: int = 4, vdim: int = 32, adim: int = 16) -> None:
            super().__init__()
            self.in_v = nn.Linear(vdim, vdim, bias=False)
            self.in_a = nn.Linear(adim, adim, bias=False)
            self.transformer_blocks = nn.ModuleList([_AVBlock(vdim, adim) for _ in range(n_blocks)])

        def forward(self, vx: torch.Tensor, ax: torch.Tensor, ts_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            vx = self.in_v(vx)
            ax = self.in_a(ax)
            v_ts = CompressedTimestep(ts_t, patches_per_frame=2, per_frame=True)
            for i, blk in enumerate(self.transformer_blocks):
                vx, ax = blk(
                    (vx, ax),
                    v_timestep=v_ts,
                    transformer_options={"block_index": i, "run_vx": True, "cb": lambda: None},
                )
            return vx, ax

    # Sanitization rejections
    with pytest.raises(_SequentialIneligibleError, match="patches_replace"):
        _sanitize_transformer_options({"patches_replace": {"dit": {("double_block", 0): object()}}})
    with pytest.raises(_SequentialIneligibleError, match="double_block"):
        _sanitize_transformer_options({"patches": {"double_block": [object()]}})
    with pytest.raises(_SequentialIneligibleError, match="stg_self_attn_blocks"):
        _sanitize_transformer_options({"stg_self_attn_blocks": (0, 2)})
    cleaned = _sanitize_transformer_options({"block_index": 3, "run_vx": True, "cb": lambda: None})
    assert cleaned == {"block_index": 3, "run_vx": True}

    torch.manual_seed(19)
    ref_model = _AVModel(n_blocks=4, vdim=32, adim=16).eval()
    ckpt_p = tmp_path / "av_4blk.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in ref_model.state_dict().items()}, str(ckpt_p))

    samples = [
        (torch.randn((1, 8, 32)), torch.randn((1, 6, 16)), torch.randn((1, 4, 32)) * 0.1)
        for _ in range(3)
    ]

    by_block: dict[int, list[LayerDescriptor]] = {}
    for b in range(4):
        by_block[b] = [
            LayerDescriptor(name=f"transformer_blocks.{b}.v_proj", out_features=32, in_features=32, block_idx=b),
            LayerDescriptor(name=f"transformer_blocks.{b}.a_proj", out_features=16, in_features=16, block_idx=b),
        ]

    def _run_ref() -> None:
        for vx, ax, ts_t in samples:
            ref_model(vx.clone(), ax.clone(), ts_t.clone())

    ref_hdir = tmp_path / "hess_ref"
    GenericBlockHessianCollector(
        ref_model, by_block, max_vram_gib=0.0, max_ram_gib=8.0, blocks_per_pass=4, force_cpu_accum=True
    ).collect_chunks(_run_ref, ref_hdir)

    def _make_meta_mp(reader: SafetensorsStreamReader):
        mm_dm = _AVModel(n_blocks=4, vdim=32, adim=16).eval()
        idx = CheckpointTensorIndex(reader)
        for e in idx.resident_tensors:
            owner, attr, is_p = _resolve_owner_and_attr(mm_dm, e.model_key)
            t = torch.empty(e.shape, dtype=e.dtype, device="cpu")
            reader.read_tensor_into(e.file_key, t)
            _set_leaf_tensor(owner, attr, t, is_param=is_p)
        for b_ents in idx.streamed_blocks.values():
            for e in b_ents:
                owner, attr, is_p = _resolve_owner_and_attr(mm_dm, e.model_key)
                _set_leaf_tensor(owner, attr, _make_meta_placeholder(e), is_param=is_p)
        mp = types.SimpleNamespace(
            model=types.SimpleNamespace(diffusion_model=mm_dm),
            model_options={},
            is_dynamic=lambda: False,
        )
        return mp, mm_dm, idx

    # 1) Full sequential replay (missing=[0, 1, 2, 3])
    full_hdir = tmp_path / "hess_seq_full"
    full_hdir.mkdir()
    with SafetensorsStreamReader(ckpt_p) as reader:
        mp, dm, idx = _make_meta_mp(reader)
        rep = _run_nvme_sequential_replay(
            mp=mp,
            dm=dm,
            nvme_index=idx,
            by_block=by_block,
            block_ids=[0, 1, 2, 3],
            missing_blocks=[0, 1, 2, 3],
            hess_dir=full_hdir,
            forward_fn=lambda: [dm(vx.clone(), ax.clone(), ts_t.clone()) for vx, ax, ts_t in samples],
            exec_dev=torch.device("cpu"),
            prefetch_n=1,
            max_vram_gib=0.0,
            max_ram_gib=8.0,
            stage1_pinned_vram_bytes=0,
            compressed_ts_cls=CompressedTimestep,
        )
    assert rep["strategy"] == "sequential"
    assert rep["passes"] == 1
    assert rep["misses"] == 4
    assert rep["n_samples"] == 3
    assert rep["state_store"]["mode"] == "ram"
    assert rep["state_store"]["disk_write_gib"] == 0.0
    assert not list(full_hdir.glob(".orbit_seq_states_*"))
    for b in range(4):
        hr = load_block_hessians(ref_hdir / f"block_{b:02d}_hess.pt")
        hg = load_block_hessians(full_hdir / f"block_{b:02d}_hess.pt")
        for ln in hr:
            assert torch.allclose(hg[ln].matrix, hr[ln].matrix, atol=1e-6, rtol=1e-5)

    # 2) Partial cache resume: pre-cache block 0 and block 2 with sentinel, verify missing=[1, 3]
    part_hdir = tmp_path / "hess_seq_partial"
    part_hdir.mkdir()
    sentinel_0 = b"sentinel-block-0"
    sentinel_2 = b"sentinel-block-2"
    (part_hdir / "block_00_hess.pt").write_bytes(sentinel_0)
    (part_hdir / "block_02_hess.pt").write_bytes(sentinel_2)
    with SafetensorsStreamReader(ckpt_p) as reader:
        mp, dm, idx = _make_meta_mp(reader)
        rep_p = _run_nvme_sequential_replay(
            mp=mp,
            dm=dm,
            nvme_index=idx,
            by_block=by_block,
            block_ids=[0, 1, 2, 3],
            missing_blocks=[1, 3],
            hess_dir=part_hdir,
            forward_fn=lambda: [dm(vx.clone(), ax.clone(), ts_t.clone()) for vx, ax, ts_t in samples],
            exec_dev=torch.device("cpu"),
            prefetch_n=0,
            max_vram_gib=0.0,
            max_ram_gib=8.0,
            stage1_pinned_vram_bytes=0,
            compressed_ts_cls=CompressedTimestep,
        )
    assert rep_p["hits"] == 2
    assert rep_p["misses"] == 2
    assert rep_p["passes"] == 1
    assert (part_hdir / "block_00_hess.pt").read_bytes() == sentinel_0
    assert (part_hdir / "block_02_hess.pt").read_bytes() == sentinel_2
    assert not list(part_hdir.glob(".orbit_seq_states_*"))
    for b in (1, 3):
        hr = load_block_hessians(ref_hdir / f"block_{b:02d}_hess.pt")
        hg = load_block_hessians(part_hdir / f"block_{b:02d}_hess.pt")
        for ln in hr:
            assert torch.allclose(hg[ln].matrix, hr[ln].matrix, atol=1e-6, rtol=1e-5)


def test_cli_calibration_strategy_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from orbit_x2v import cli

    captured: dict[str, Any] = {}

    def _fake_run(*_a, **kw):
        captured.update(kw)
        return {"ok": True}

    monkeypatch.setattr("orbit_x2v.quantize.profiles.discover_model_layers", lambda _h: ("ltx2", "", []))
    monkeypatch.setattr("orbit_x2v.quantize.streaming.read_safetensors_header_cpu", lambda _p: ({}, {}))
    monkeypatch.setattr("orbit_x2v.comfy_bridge.quantize_calibrate.run_generic_streaming_ldlq", _fake_run)

    for mode in ("auto", "multipass", "sequential"):
        captured.clear()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "orbit-x2v",
                "quantize",
                "run",
                "src.safetensors",
                "-o",
                "out.safetensors",
                "--solver",
                "convrot_ldlq",
                "--calib-dir",
                "calib",
                "--calibration-loading",
                "nvme",
                "--calibration-strategy",
                mode,
            ],
        )
        cli.main()
        assert captured["calibration_strategy"] == mode
