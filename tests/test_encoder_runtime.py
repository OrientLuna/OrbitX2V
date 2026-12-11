from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from orbit_x2v.encoder_runtime import (
    Int8WeightOnlyLinear,
    QuantBackendStatus,
    TightVramEncoderStreamer,
    probe_bitsandbytes_support,
    quantize_module_int8_weight_only,
    resolve_encoder_quant_mode,
    resolve_transformer_encoder_parts,
)


def test_int8_weight_only_linear_accuracy_and_memory_savings() -> None:
    torch.manual_seed(7)
    lin = nn.Linear(128, 256, bias=True, dtype=torch.bfloat16)
    q_lin = Int8WeightOnlyLinear.from_linear(lin, scale_dtype=torch.float16)

    orig_bytes = lin.weight.numel() * lin.weight.element_size()
    quant_bytes = q_lin.weight_q.numel() * q_lin.weight_q.element_size() + q_lin.weight_scale.numel() * q_lin.weight_scale.element_size()
    assert quant_bytes < orig_bytes * 0.55

    x = torch.randn((2, 5, 128), dtype=torch.bfloat16)
    ref = lin(x)
    out = q_lin(x)
    assert out.shape == ref.shape
    assert out.dtype == torch.bfloat16
    cos = F.cosine_similarity(out.float().reshape(-1, 256), ref.float().reshape(-1, 256), dim=-1).mean().item()
    assert cos > 0.999


def test_quantize_module_skips_lm_head_and_small_layers() -> None:
    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.small = nn.Linear(8, 8)
            self.proj = nn.Linear(128, 128)
            self.lm_head = nn.Linear(128, 256)

    m = _Model()
    replaced, saved_b = quantize_module_int8_weight_only(m, min_elements=4096)
    assert replaced == 1
    assert saved_b > 0
    assert isinstance(m.small, nn.Linear)
    assert isinstance(m.proj, Int8WeightOnlyLinear)
    assert isinstance(m.lm_head, nn.Linear)


def test_probe_and_resolve_quant_mode_handles_available_missing_and_broken(monkeypatch) -> None:
    ready = QuantBackendStatus(bnb_available=True, accelerate_available=True, reason="ok")
    missing = QuantBackendStatus(bnb_available=False, accelerate_available=False, reason="missing")

    m_auto_tight, _ = resolve_encoder_quant_mode("auto", vram_budget_gib=8.0, device_type="cuda", status=ready)
    assert m_auto_tight == "nf4"

    m_auto_fallback, note = resolve_encoder_quant_mode("auto", vram_budget_gib=8.0, device_type="cuda", status=missing)
    assert m_auto_fallback == "int8"
    assert "INT8" in note

    m_nf4_fb, note_fb = resolve_encoder_quant_mode("nf4", vram_budget_gib=8.0, device_type="cuda", status=missing)
    assert m_nf4_fb == "int8"
    assert "fallback" in note_fb.lower()

    m_ram_tight, _ = resolve_encoder_quant_mode("auto", vram_budget_gib=16.0, ram_budget_gib=20.0, device_type="cuda", status=missing)
    assert m_ram_tight == "int8"

    m_plenty, _ = resolve_encoder_quant_mode("auto", vram_budget_gib=16.0, ram_budget_gib=48.0, device_type="cuda", status=ready)
    assert m_plenty == "bf16"

    # Simulate broken bitsandbytes runtime initialization
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object() if name in ("accelerate", "bitsandbytes") else None)
    orig_import_module = __import__("importlib").import_module

    def _broken_import(name: str, *args, **kwargs):
        if name == "bitsandbytes":
            raise RuntimeError("CUDA runtime mismatch")
        return orig_import_module(name, *args, **kwargs)

    monkeypatch.setattr("importlib.import_module", _broken_import)
    st_broken = probe_bitsandbytes_support()
    assert st_broken.bnb_available is False
    assert st_broken.accelerate_available is True
    assert "CUDA runtime mismatch" in st_broken.reason


def test_resolve_transformer_encoder_parts_and_streamer_lifecycle() -> None:
    class _VLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.visual = nn.Linear(4, 4)
            lm = nn.Module()
            lm.embed_tokens = nn.Embedding(16, 4)
            lm.rotary_emb = nn.Identity()
            lm.norm = nn.LayerNorm(4)
            lm.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(4)])
            self.model.language_model = lm

    class _Decoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(16, 4)
            self.model.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])

    class _Seq2Seq(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shared = nn.Embedding(16, 4)
            self.encoder = nn.Module()
            self.encoder.block = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])

    s_vlm = resolve_transformer_encoder_parts(_VLM())
    assert s_vlm.family_hint == "multimodal_vlm"
    assert s_vlm.layers is not None and len(s_vlm.layers) == 4
    assert len(s_vlm.offload_aux) == 1

    s_dec = resolve_transformer_encoder_parts(_Decoder())
    assert s_dec.family_hint == "decoder_lm"
    assert s_dec.layers is not None and len(s_dec.layers) == 2

    s_s2s = resolve_transformer_encoder_parts(_Seq2Seq())
    assert s_s2s.family_hint == "seq2seq_encoder"
    assert s_s2s.layers is not None and len(s_s2s.layers) == 3

    # Verify TightVramEncoderStreamer hook registration & cleanup on CPU cleanly
    vlm = _VLM()
    with TightVramEncoderStreamer(vlm, device="cpu", vram_budget_gib=8.0) as streamer:
        assert streamer.structure.family_hint == "multimodal_vlm"
    assert streamer._hook_handles == []
