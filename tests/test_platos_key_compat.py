from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file

from orbit_x2v.dense.text_encoder import (
    LightweightDonorSession,
    Stage1EncodeConfig,
    apply_platos_key_donor_lora,
    load_projection_artifact,
    project_donor_hidden_states,
)


def test_community_platos_key_tap_layer_and_donor_layer_aliases(tmp_path: Path) -> None:
    d_in, d_out = 16, 5120
    tensors = {
        "R": torch.eye(d_in, d_out, dtype=torch.float32),
        "scale": torch.tensor([1.0], dtype=torch.float32),
        "donor_mean": torch.zeros((d_in,), dtype=torch.float32),
        "target_mean": torch.ones((d_out,), dtype=torch.float32) * 0.5,
        "sink_out": torch.full((d_out,), 4.0, dtype=torch.float32),
    }

    p_kamahara = tmp_path / "kamahara_donor_layer.safetensors"
    save_file(tensors, str(p_kamahara), metadata={"donor_layer": "20"})
    proj_k = load_projection_artifact(p_kamahara)
    assert proj_k.kind == "platos_key"
    assert proj_k.tap_layer == 20
    assert proj_k.tap_layers == ()

    p_neg = tmp_path / "neg_tap_layer.safetensors"
    save_file(tensors, str(p_neg), metadata={"tap_layer": "-2"})
    proj_n = load_projection_artifact(p_neg)
    assert proj_n.tap_layer == -2

    # sink_out MUST now be honored for platos_key as well when token 0 is text
    x = torch.zeros((1, 4, d_in), dtype=torch.bfloat16)
    tags = torch.tensor([[1, 1, 1, 1]], dtype=torch.long)
    out = project_donor_hidden_states(x, proj_k, replace_sink_token0=True, token_tags=tags)
    assert torch.allclose(out[0, 0], torch.full((d_out,), 4.0, dtype=torch.bfloat16))
    assert torch.allclose(out[0, 1], torch.full((d_out,), 0.5, dtype=torch.bfloat16))

    # Vision token at pos 0 suppresses sink_out replacement
    tags_vis0 = torch.tensor([[0, 0, 1, 1]], dtype=torch.long)
    out_vis = project_donor_hidden_states(x, proj_k, replace_sink_token0=True, token_tags=tags_vis0)
    assert torch.allclose(out_vis[0, 0], torch.full((d_out,), 0.5, dtype=torch.bfloat16))


def test_multi_layer_concat_platos_key_metadata_and_extraction(tmp_path: Path, monkeypatch) -> None:
    d_layer, d_out = 8, 5120
    d_in = d_layer * 4
    p_4layer = tmp_path / "pk_4layer.safetensors"
    save_file(
        {
            "R": torch.zeros((d_in, d_out), dtype=torch.float32),
            "scale": torch.tensor([1.0], dtype=torch.float32),
            "donor_mean": torch.zeros((d_in,), dtype=torch.float32),
            "target_mean": torch.zeros((d_out,), dtype=torch.float32),
        },
        str(p_4layer),
        metadata={"donor_layers": "1,2,3,4"},
    )
    proj = load_projection_artifact(p_4layer)
    assert proj.tap_layers == (1, 2, 3, 4)
    assert proj.tap_layer == 4

    # Verify LightweightDonorSession concatenates hidden states cleanly in extract_hidden
    class _FakeTok:
        def add_special_tokens(self, *_a, **_kw):
            return 0

        def __call__(self, texts, **_kw):
            return {"input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long)}

    class _FakeOut:
        def __init__(self) -> None:
            # 5 states: embedding (0) + layers 1..4
            self.hidden_states = tuple(
                torch.full((1, 3, d_layer), float(idx), dtype=torch.bfloat16) for idx in range(5)
            )

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(32, d_layer)

        def forward(self, **_kw):
            return _FakeOut()

    donor_dir = tmp_path / "donor"
    donor_dir.mkdir()
    cfg = Stage1EncodeConfig(
        mode="lightweight_plato",
        preserve_fidelity=False,
        donor_model_path=donor_dir,
        projection_path=p_4layer,
        device="cpu",
    )
    sess = LightweightDonorSession(cfg)
    sess.model = _FakeModel()
    sess.tokenizer = _FakeTok()

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _FakeTok()))

    donor_h, tags, _lat, _vram, _rss = sess.extract_hidden("hello")
    assert tuple(donor_h.shape) == (1, 3, d_in)
    assert tags.tolist() == [1, 1, 1]
    assert torch.allclose(donor_h[:, :, :d_layer], torch.full((1, 3, d_layer), 1.0, dtype=torch.bfloat16))
    assert torch.allclose(donor_h[:, :, -d_layer:], torch.full((1, 3, d_layer), 4.0, dtype=torch.bfloat16))


def test_platos_key_vision_ridge_and_te_vis_lora_merge(tmp_path: Path) -> None:
    d_in, d_out = 8, 5120
    a_te = torch.full((2, d_in), 0.5, dtype=torch.float32)
    b_te = torch.full((d_in, 2), 0.25, dtype=torch.float32)
    a_vis = torch.full((2, d_in), 0.5, dtype=torch.float32)
    b_vis = torch.full((d_in, 2), 0.5, dtype=torch.float32)

    p_joint = tmp_path / "pk_joint.safetensors"
    save_file(
        {
            "R": torch.zeros((d_in, d_out), dtype=torch.float32),
            "scale": torch.tensor([1.0], dtype=torch.float32),
            "donor_mean": torch.zeros((d_in,), dtype=torch.float32),
            "target_mean": torch.full((d_out,), 1.0, dtype=torch.float32),
            "vision_R": torch.zeros((d_in, d_out), dtype=torch.float32),
            "vision_donor_mean": torch.zeros((d_in,), dtype=torch.float32),
            "vision_target_mean": torch.full((d_out,), 3.0, dtype=torch.float32),
            "te_lora.layers.0.mlp.down_proj.lora_A": a_te,
            "te_lora.layers.0.mlp.down_proj.lora_B": b_te,
            "vis_lora.visual.blocks.0.attn.proj.lora_A": a_vis,
            "vis_lora.visual.blocks.0.attn.proj.lora_B": b_vis,
        },
        str(p_joint),
        metadata={"lora_rank": "2", "lora_alpha": "4.0", "vis_lora_rank": "2", "vis_lora_alpha": "2.0"},
    )
    proj = load_projection_artifact(p_joint)
    assert proj.vision_kind == "platos_key_ridge"
    assert proj.has_donor_lora is True

    # Vision tokens (tag==0) route to vision_target_mean=3.0, text tokens (tag==1) route to target_mean=1.0
    x = torch.zeros((1, 4, d_in), dtype=torch.bfloat16)
    tags = torch.tensor([[0, 0, 1, 1]], dtype=torch.long)
    out = project_donor_hidden_states(x, proj, replace_sink_token0=True, token_tags=tags)
    assert torch.allclose(out[0, :2], torch.full((2, d_out), 3.0, dtype=torch.bfloat16))
    assert torch.allclose(out[0, 2:], torch.full((2, d_out), 1.0, dtype=torch.bfloat16))

    # Toy multimodal donor receiving te_lora + vis_lora merge cleanly
    class _ToyMultimodalDonor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            mlp = torch.nn.Module()
            mlp.down_proj = torch.nn.Linear(d_in, d_in, bias=False)
            torch.nn.init.zeros_(mlp.down_proj.weight)
            layer0 = torch.nn.Module()
            layer0.mlp = mlp
            lm = torch.nn.Module()
            lm.layers = torch.nn.ModuleList([layer0])

            attn = torch.nn.Module()
            attn.proj = torch.nn.Linear(d_in, d_in, bias=False)
            torch.nn.init.zeros_(attn.proj.weight)
            blk0 = torch.nn.Module()
            blk0.attn = attn
            vis = torch.nn.Module()
            vis.blocks = torch.nn.ModuleList([blk0])

            inner = torch.nn.Module()
            inner.language_model = lm
            inner.visual = vis
            self.model = inner

    donor = _ToyMultimodalDonor()
    stats = apply_platos_key_donor_lora(donor, proj)
    assert stats == {"te_merged": 1, "vis_merged": 1, "unmatched": 0}
    # te_lora: scale = 4.0 / 2 = 2.0, (b @ a) = 2 * 0.25 * 0.5 = 0.25 -> 0.5
    assert torch.allclose(donor.model.language_model.layers[0].mlp.down_proj.weight, torch.full((d_in, d_in), 0.5))
    # vis_lora: scale = 2.0 / 2 = 1.0, (b @ a) = 2 * 0.5 * 0.5 = 0.5 -> 0.5
    assert torch.allclose(donor.model.visual.blocks[0].attn.proj.weight, torch.full((d_in, d_in), 0.5))
