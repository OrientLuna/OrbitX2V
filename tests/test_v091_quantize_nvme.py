"""Tests for NVMe Tier-3 zero-mmap block-streaming ComfyUI calibration."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest


def _make_synthetic_4block_model(dim: int = 64, n_blocks: int = 4, *, device: str = "cpu"):
    import torch
    import torch.nn as nn

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim, device=device)
            self.q = nn.Linear(dim, dim, bias=True, device=device)
            self.k = nn.Linear(dim, dim, bias=False, device=device)
            self.out = nn.Linear(dim, dim, bias=True, device=device)
            self.scale_shift = nn.Parameter(torch.zeros((1, dim), device=device))
            self.register_buffer("buf_scale", torch.ones((1, dim), device=device))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x) * self.buf_scale + self.scale_shift
            return x + self.out(self.q(h) + self.k(h))

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Linear(dim, dim, bias=True, device=device)
            self.transformer_blocks = nn.ModuleList([_Block() for _ in range(n_blocks)])
            self.out_norm = nn.LayerNorm(dim, device=device)
            self.out_proj = nn.Linear(dim, dim, bias=False, device=device)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x)
            for blk in self.transformer_blocks:
                h = blk(h)
            return self.out_proj(self.out_norm(h))

    return _Model()


def test_nvme_block_streamer_parity_and_zero_safe_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import safetensors
    import torch
    from safetensors.torch import save_file

    from orbit_x2v.comfy_bridge.nvme_calibration import (
        CheckpointTensorIndex,
        NVMeBlockStreamer,
        _make_meta_placeholder,
        _resolve_owner_and_attr,
        _set_leaf_tensor,
        compute_tier3_blocks_per_pass,
    )
    from orbit_x2v.comfy_bridge.quantize_calibrate import GenericBlockHessianCollector, load_block_hessians
    from orbit_x2v.quantize.contracts import LayerDescriptor
    from orbit_x2v.quantize.writer import SafetensorsStreamReader

    # Fail test immediately if safe_open is ever invoked by Tier-3
    monkeypatch.setattr(
        safetensors,
        "safe_open",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Tier-3 must never call safetensors.safe_open")),
    )

    torch.manual_seed(42)
    ref_model = _make_synthetic_4block_model(dim=64, n_blocks=4, device="cpu").eval()
    ckpt_p = tmp_path / "synth_4blk.safetensors"
    sd = {k: v.detach().cpu().contiguous() for k, v in ref_model.state_dict().items()}
    save_file(sd, str(ckpt_p))

    x = torch.randn((2, 12, 64), dtype=torch.float32)
    with torch.inference_mode():
        y_ref = ref_model(x)

    by_block: dict[int, list[LayerDescriptor]] = {}
    for b in range(4):
        by_block[b] = [
            LayerDescriptor(name=f"transformer_blocks.{b}.q", out_features=64, in_features=64, block_idx=b, shared_input_group=f"b{b}.qk"),
            LayerDescriptor(name=f"transformer_blocks.{b}.k", out_features=64, in_features=64, block_idx=b, shared_input_group=f"b{b}.qk"),
            LayerDescriptor(name=f"transformer_blocks.{b}.out", out_features=64, in_features=64, block_idx=b),
        ]

    ref_hdir = tmp_path / "hess_ref"
    GenericBlockHessianCollector(ref_model, by_block, max_vram_gib=0.0, max_ram_gib=8.0, blocks_per_pass=4, force_cpu_accum=True).collect_chunks(
        lambda: ref_model(x), ref_hdir
    )

    for prefetch in (0, 1):
        meta_model = _make_synthetic_4block_model(dim=64, n_blocks=4, device="meta").eval()
        with SafetensorsStreamReader(ckpt_p) as reader:
            idx = CheckpointTensorIndex(reader)
            assert len(idx.streamed_blocks) == 4
            assert len(idx.resident_tensors) > 0
            # Materialize resident tensors
            for e in idx.resident_tensors:
                owner, attr, is_p = _resolve_owner_and_attr(meta_model, e.model_key)
                t = torch.empty(e.shape, dtype=e.dtype, device="cpu")
                reader.read_tensor_into(e.file_key, t)
                _set_leaf_tensor(owner, attr, t, is_param=is_p)
            # Keep block tensors on meta
            for b_ents in idx.streamed_blocks.values():
                for e in b_ents:
                    owner, attr, is_p = _resolve_owner_and_attr(meta_model, e.model_key)
                    _set_leaf_tensor(owner, attr, _make_meta_placeholder(e), is_param=is_p)

            streamer = NVMeBlockStreamer(meta_model, idx, device="cpu", prefetch=prefetch)
            streamer.install()
            try:
                y_out: list[torch.Tensor] = []

                def _fwd() -> None:
                    y_out.append(meta_model(x))

                hdir = tmp_path / f"hess_pf{prefetch}"
                GenericBlockHessianCollector(
                    meta_model, by_block, max_vram_gib=0.0, max_ram_gib=8.0, blocks_per_pass=2, force_cpu_accum=True
                ).collect_chunks(_fwd, hdir)
                assert torch.allclose(y_out[0], y_ref, atol=1e-6, rtol=1e-6)
                for b in range(4):
                    h_ref = load_block_hessians(ref_hdir / f"block_{b:02d}_hess.pt")
                    h_got = load_block_hessians(hdir / f"block_{b:02d}_hess.pt")
                    for ln in h_ref:
                        assert torch.allclose(h_got[ln].matrix, h_ref[ln].matrix, atol=1e-6, rtol=1e-5)
            finally:
                streamer.close()
            # Assert stats AFTER close() so trailing prefetch future has completed deterministically.
            st = streamer.stats()
            exp_loads = 8 if prefetch == 0 else 9  # prefetch=1 issues 1 trailing circular lookahead read
            assert st["streamed_bytes"] > 0 and st["n_block_loads"] == exp_loads
            # After close(), every streamed block parameter must be restored to meta
            for b in range(4):
                assert meta_model.transformer_blocks[b].q.weight.device.type == "meta"
            assert not any(t.name == "orbit-nvme-calib-io" for t in threading.enumerate())

    # Reject unsafe manual blocks_per_pass
    with pytest.raises(MemoryError, match="Unsafe --blocks-per-pass"):
        compute_tier3_blocks_per_pass(
            by_block,
            [0, 1, 2, 3],
            max_ram_gib=6.0,
            resident_bytes=1024,
            max_block_bytes=1024,
            prefetch=0,
            requested=4,
            estimate_block_hess_bytes_fn=lambda _ls: 2 * (1024**3),
        )


def test_nvme_streamer_error_cleanup_no_dangling_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from safetensors.torch import save_file

    from orbit_x2v.comfy_bridge.nvme_calibration import (
        CheckpointTensorIndex,
        NVMeBlockStreamer,
        _make_meta_placeholder,
        _resolve_owner_and_attr,
        _set_leaf_tensor,
    )
    from orbit_x2v.quantize.writer import SafetensorsStreamReader

    ref_model = _make_synthetic_4block_model(dim=32, n_blocks=2, device="cpu").eval()
    ckpt_p = tmp_path / "err_2blk.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in ref_model.state_dict().items()}, str(ckpt_p))

    meta_model = _make_synthetic_4block_model(dim=32, n_blocks=2, device="meta").eval()
    with SafetensorsStreamReader(ckpt_p) as reader:
        idx = CheckpointTensorIndex(reader)
        for e in idx.resident_tensors:
            owner, attr, is_p = _resolve_owner_and_attr(meta_model, e.model_key)
            t = torch.empty(e.shape, dtype=e.dtype, device="cpu")
            reader.read_tensor_into(e.file_key, t)
            _set_leaf_tensor(owner, attr, t, is_param=is_p)
        for b_ents in idx.streamed_blocks.values():
            for e in b_ents:
                owner, attr, is_p = _resolve_owner_and_attr(meta_model, e.model_key)
                _set_leaf_tensor(owner, attr, _make_meta_placeholder(e), is_param=is_p)

        orig_read = reader.read_range_into
        calls = {"n": 0}

        def _boom_on_worker(file_offset: int, dst_mv: memoryview, *, fadvise_dontneed: bool = True) -> None:
            calls["n"] += 1
            if calls["n"] >= 2:
                raise OSError("injected NVMe worker read failure")
            return orig_read(file_offset, dst_mv, fadvise_dontneed=fadvise_dontneed)

        monkeypatch.setattr(reader, "read_range_into", _boom_on_worker)
        streamer = NVMeBlockStreamer(meta_model, idx, device="cpu", prefetch=1)
        streamer.install()
        try:
            with pytest.raises(OSError, match="injected NVMe worker read failure"):
                meta_model(torch.randn((1, 4, 32)))
        finally:
            streamer.close()
        assert not any(t.name == "orbit-nvme-calib-io" for t in threading.enumerate())
        assert meta_model.transformer_blocks[0].q.weight.device.type == "meta"


def test_nvme_rejects_quantized_checkpoint(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    from orbit_x2v.comfy_bridge.nvme_calibration import CheckpointTensorIndex
    from orbit_x2v.quantize.writer import SafetensorsStreamReader

    qp = tmp_path / "quant.safetensors"
    save_file({"transformer_blocks.0.attn1.to_q.weight": torch.zeros((4, 4), dtype=torch.int8)}, str(qp), metadata={"_quantization_metadata": "{}"})
    with SafetensorsStreamReader(qp) as reader:
        with pytest.raises(ValueError, match="unquantized"):
            CheckpointTensorIndex(reader)
