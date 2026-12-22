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
