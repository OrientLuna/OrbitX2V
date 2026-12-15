"""Unit tests for FixedSlotBlockStreamer residency guard and PTD/LoRA loader contracts."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbit_x2v.dense.loader import load_pruned_diffusion_model  # noqa: E402
from orbit_x2v.dense.runner import DEFAULT_COMFYUI_ROOT  # noqa: E402
from orbit_x2v.dense.streaming import FixedSlotBlockStreamer  # noqa: E402


class _ToyBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.relu(self.proj(x)) * 0.1


class _ToyDiT(nn.Module):
    def __init__(self, n_blocks: int = 4, dim: int = 16) -> None:
        super().__init__()
        self.stem = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList([_ToyBlock(dim) for _ in range(n_blocks)])
        self.head = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


def _ensure_comfy_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    for cand in (DEFAULT_COMFYUI_ROOT, Path.home() / "OrientProjects/video-dense-h3/comfy/ComfyUI"):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    try:
        from comfy.cli_args import args
        monkeypatch.setattr(args, "cpu", True)
        import comfy.model_detection  # noqa: F401
        return
    except ImportError:
        pass

    comfy_pkg = types.ModuleType("comfy")
    for sub_name in ("model_detection", "model_management", "model_patcher", "ops", "storage", "utils"):
        sub_mod = types.ModuleType(f"comfy.{sub_name}")
        setattr(comfy_pkg, sub_name, sub_mod)
        monkeypatch.setitem(sys.modules, f"comfy.{sub_name}", sub_mod)
    monkeypatch.setitem(sys.modules, "comfy", comfy_pkg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real GPU/CPU eviction test")
def test_streamer_auto_rebind_and_strict_residency_on_eviction() -> None:
    torch.manual_seed(42)
    dm = _ToyDiT(n_blocks=4, dim=16)
    streamer = FixedSlotBlockStreamer(
        dm,
        keep_gpu_blocks=2,
        device="cuda:0",
        auto_rebind=True,
        strict_residency=False,
    )
    try:
        assert streamer.verify_residency()["ok"] is True
        x = torch.randn((2, 16), device="cuda:0")
        with torch.inference_mode():
            ref = dm(x).clone()
        assert streamer.memory_summary["rebind_count"] == 0

        # Simulate external ComfyUI VAELoader/mm.free_memory moving resident prefix + stem to CPU
        dm.stem.to("cpu")
        dm.blocks[0].to("cpu")
        res = streamer.verify_residency()
        assert res["ok"] is False
        assert "stem" in res["evicted_non_block"]
        assert 0 in res["evicted_blocks"]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with torch.inference_mode():
                out = dm(x)
        assert any("auto-rebound evicted modules" in str(w.message) for w in caught)
        assert streamer.memory_summary["rebind_count"] == 1
        assert streamer.verify_residency()["ok"] is True
        assert streamer.verify_residency()["slot_bindings_ok"] is True
        assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5)

        # Simulate worst-case mid-step eviction while offloaded blocks point to slot_bindings -> dm.to("cpu") mutates Parameter.data in place
        streamer._fill_slot(2, 0)
        streamer._fill_slot(3, 1)
        streamer._bind_slot(2, 0)
        streamer._bind_slot(3, 1)
        dm.to("cpu")
        res_mut = streamer.verify_residency()
        assert res_mut["ok"] is False
        assert res_mut["slot_bindings_ok"] is False
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            with torch.inference_mode():
                out2 = dm(x)
        assert streamer.memory_summary["rebind_count"] == 2
        res_ok2 = streamer.verify_residency()
        assert res_ok2["ok"] is True
        assert res_ok2["slot_bindings_ok"] is True
        assert torch.equal(out2, ref)
    finally:
        streamer.close()

    # Strict residency mode must fail loudly instead of silently executing evicted CPU weights
    dm_strict = _ToyDiT(n_blocks=4, dim=16)
    strict_streamer = FixedSlotBlockStreamer(
        dm_strict,
        keep_gpu_blocks=2,
        device="cuda:0",
        auto_rebind=False,
        strict_residency=True,
    )
    try:
        x = torch.randn((2, 16), device="cuda:0")
        dm_strict.blocks[0].to("cpu")
        with pytest.raises(RuntimeError, match="FixedSlotBlockStreamer residency lost"):
            with torch.inference_mode():
                dm_strict(x)
    finally:
        strict_streamer.close()


def test_streamer_verify_residency_detects_off_device_offline() -> None:
    dm = _ToyDiT(n_blocks=4, dim=16)
    streamer = FixedSlotBlockStreamer(dm, keep_gpu_blocks=2, device="cpu")
    try:
        assert streamer.verify_residency()["ok"] is True
        # Move block 0 to meta device to verify offline residency detection regardless of CUDA
        dm.blocks[0] = dm.blocks[0].to("meta")
        res = streamer.verify_residency()
        assert res["ok"] is False
        assert 0 in res["evicted_blocks"]
    finally:
        streamer.close()


def test_loader_rejects_ptd_step_lora_and_standard_lora(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _ensure_comfy_stubs(monkeypatch)

    ptd_p = tmp_path / "MiniMax-H3-Ref2VA-PTD-8Step.safetensors"
    save_file(
        {
            "token_refiner.refiner_blocks.0.attn.to_k.lora_down": torch.zeros((8, 128, 32), dtype=torch.bfloat16),
            "token_refiner.refiner_blocks.0.attn.to_k.lora_up": torch.zeros((8, 32, 128), dtype=torch.bfloat16),
            "proj_out.weight": torch.zeros((32, 96, 32), dtype=torch.bfloat16),
        },
        str(ptd_p),
        metadata={"ptd_num_hops": "8", "lora_rank": "128", "lora_alpha": "128.0"},
    )
    with pytest.raises(ValueError, match=r"PTD step-indexed LoRA adapter.*ptd_num_hops=8"):
        load_pruned_diffusion_model(ptd_p)

    lora_p = tmp_path / "generic_lora.safetensors"
    save_file(
        {
            "blocks.0.attn.qkv_proj.lora_A": torch.zeros((16, 32), dtype=torch.bfloat16),
            "blocks.0.attn.qkv_proj.lora_B": torch.zeros((32, 16), dtype=torch.bfloat16),
            "blocks.1.attn.qkv_proj.lora_A": torch.zeros((16, 32), dtype=torch.bfloat16),
            "blocks.1.attn.qkv_proj.lora_B": torch.zeros((32, 16), dtype=torch.bfloat16),
        },
        str(lora_p),
    )
    with pytest.raises(ValueError, match="appears to be a LoRA adapter file"):
        load_pruned_diffusion_model(lora_p)
