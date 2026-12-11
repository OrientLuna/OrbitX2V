#!/usr/bin/env python3
"""CPU-only verification suite for OrbitX2V v0.4.0 engine components."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import orbit_x2v  # noqa: E402
from orbit_x2v.adapters import ADAPTER_REGISTRY, Wan22DualExpertAdapter, Wan22DualExpertConfig  # noqa: E402
from orbit_x2v.backends import SharedWeightWorkerPool  # noqa: E402
from orbit_x2v.dense.parallel_loader import load_safetensors_parallel, read_safetensors_header  # noqa: E402
from orbit_x2v.parallel import (  # noqa: E402
    SharedWeightInferencePool,
    StageRPCClient,
    StageRPCServer,
    estimate_sp_comm_overhead_ms,
    gather_and_unpad_sequence,
    pad_and_split_sequence,
    simulate_ulysses_sdpa,
)
from orbit_x2v.scheduler import DraftGuidedRouterHint, recommend_router_hint  # noqa: E402


def test_parallel_safetensors_loader_exact_cpu() -> None:
    torch.manual_seed(17)
    tensors: dict[str, torch.Tensor] = {
        "fp32": torch.randn(37, 29, dtype=torch.float32),
        "bf16": torch.randn(19, 64, dtype=torch.bfloat16),
        "i8": torch.randint(-120, 120, (128, 32), dtype=torch.int8),
        "u8": torch.randint(0, 255, (64, 16), dtype=torch.uint8),
        "empty_t": torch.empty((0, 8), dtype=torch.float32),
        "scalar_t": torch.tensor(3.25, dtype=torch.float32),
    }
    if hasattr(torch, "float8_e4m3fn"):
        tensors["fp8"] = torch.randn(24, 16, dtype=torch.float32).clamp(-10.0, 10.0).to(torch.float8_e4m3fn)
    meta = {"format": "pt", "orbitx2v_v": "0.2.0"}

    with tempfile.TemporaryDirectory() as tmpd:
        p = Path(tmpd) / "multi_dtype.safetensors"
        st_save_file(tensors, str(p), metadata=meta)

        hdr, data_start = read_safetensors_header(p)
        assert "__metadata__" in hdr and data_start > 8

        ref = st_load_file(str(p), device="cpu")
        got, got_meta = load_safetensors_parallel(p, max_workers=4, pin_memory=False)
        assert got_meta == meta
        assert set(got.keys()) == set(ref.keys())
        for k, v_ref in ref.items():
            v_got = got[k]
            assert v_got.dtype == v_ref.dtype, f"{k} dtype mismatch"
            assert v_got.shape == v_ref.shape, f"{k} shape mismatch"
            assert torch.equal(v_got.reshape(-1).view(torch.uint8), v_ref.reshape(-1).view(torch.uint8))


def test_wan22_dual_expert_adapter_cpu() -> None:
    torch.manual_seed(23)

    class _ToyBlock(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(dim, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + torch.tanh(self.lin(x))

    class _ToyExpert(torch.nn.Module):
        def __init__(self, dim: int, depth: int = 3) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_ToyBlock(dim) for _ in range(depth)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for b in self.blocks:
                x = b(x)
            return x

    high_exp = _ToyExpert(16, depth=3).eval()
    low_exp = _ToyExpert(16, depth=3).eval()
    assert ADAPTER_REGISTRY["wan22"] is Wan22DualExpertAdapter

    cfg = Wan22DualExpertConfig(
        boundary_ratio=0.875,
        num_train_timesteps=1000,
        vram_budget_gb=12.0,
        keep_gpu_blocks=1,
        mlp_chunk_size=0,
        pack_workers=2,
    )
    timesteps = [950.0, 900.0, 800.0, 700.0]
    inputs = [torch.randn(2, 16) for _ in timesteps]

    with torch.inference_mode():
        refs = [
            high_exp(x) if t >= 875.0 else low_exp(x)
            for t, x in zip(timesteps, inputs)
        ]

    with Wan22DualExpertAdapter(high_exp, low_exp, cfg, device="cpu", pin_host=False) as adapter:
        assert adapter.select_expert(875.0) == "high"
        assert adapter.select_expert(874.9) == "low"
        with torch.inference_mode():
            gots = [adapter.forward(t, x) for t, x in zip(timesteps, inputs)]
        for ref, got in zip(refs, gots):
            assert (ref - got).abs().max().item() < 1e-6
        assert adapter.handoff_count == 1
        assert adapter.high_steps == 2
        assert adapter.low_steps == 2
        assert adapter.active_expert_name == "low"
    assert adapter.active_expert_name is None


def test_draft_guided_router_hint() -> None:
    tight = recommend_router_hint(anchor_cos=0.96, anchor_rel_err=0.18, base_min_k=2, base_max_k=8)
    bal = recommend_router_hint(anchor_cos=0.88, anchor_rel_err=0.38, base_min_k=2, base_max_k=8)
    cons = recommend_router_hint(anchor_cos=0.72, anchor_rel_err=0.60, base_min_k=2, base_max_k=8)
    assert isinstance(tight, DraftGuidedRouterHint)
    assert tight.mode == "draft_tight" and bal.mode == "balanced" and cons.mode == "moe_conservative"
    assert tight.suggested_min_k <= bal.suggested_min_k <= cons.suggested_min_k
    assert tight.suggested_max_k <= bal.suggested_max_k <= cons.suggested_max_k
    assert tight.suggested_step_cache_thresh >= bal.suggested_step_cache_thresh >= cons.suggested_step_cache_thresh


def test_ulysses_sp_non_divisible_exact_cpu() -> None:
    torch.manual_seed(31)
    q = torch.randn(2, 53, 8, 16)
    k = torch.randn(2, 53, 8, 16)
    v = torch.randn(2, 53, 8, 16)

    for is_causal in (False, True):
        ref = F.scaled_dot_product_attention(
            q.permute(0, 2, 1, 3),
            k.permute(0, 2, 1, 3),
            v.permute(0, 2, 1, 3),
            is_causal=is_causal,
        ).permute(0, 2, 1, 3)
        got = simulate_ulysses_sdpa(q, k, v, sp_degree=4, is_causal=is_causal)
        assert got.shape == ref.shape
        assert (ref - got).abs().max().item() < 1e-5

    shards = [pad_and_split_sequence(q, r, 4, seq_dim=1) for r in range(4)]
    assert all(s.shape[1] == 14 for s, _ in shards) and shards[0][1] == 53
    unpadded = gather_and_unpad_sequence(q, 53, world_size=1)
    assert torch.equal(unpadded, q)

    comm_pcie = estimate_sp_comm_overhead_ms(133000, 5376, 4, 50, interconnect_gbps=64.0)
    comm_nvlink = estimate_sp_comm_overhead_ms(133000, 5376, 4, 50, interconnect_gbps=900.0)
    assert comm_pcie["est_comm_ms_per_step"] > comm_nvlink["est_comm_ms_per_step"] > 0.0


def test_shared_weight_pool_and_stage_rpc_cpu() -> None:
    torch.manual_seed(41)
    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.SiLU(), torch.nn.Linear(64, 32)).eval()
    payloads = [torch.randn(8, 32) for _ in range(4)]
    with torch.inference_mode():
        serial_refs = [model(p) for p in payloads]

    cap = SharedWeightWorkerPool(weights_resident_gib=8.75, per_worker_activation_gib=9.5, gpu_vram_gib=32.0)
    with SharedWeightInferencePool(model, max_workers=4, device="cpu", capacity_spec=cap) as pool:
        assert pool.max_workers == 2
        got = pool.map_concurrent(lambda m, x: m(x), payloads)
        assert pool.stats["completed_requests"] == 4
    for r, g in zip(serial_refs, got):
        assert torch.equal(r, g)

    # Loopback StageRPCServer + StageRPCClient across bf16/fp32/int64 tensors
    def _echo_scale(tensors: dict[str, torch.Tensor], meta: dict[str, str]):
        return {
            "x_bf16": (tensors["x_bf16"].float() * 2.0).to(torch.bfloat16),
            "ids_i64": tensors["ids_i64"] + 1,
        }, {"stage_ok": meta.get("trace", "")}

    req_tensors = {
        "x_bf16": torch.randn(4, 16, dtype=torch.bfloat16),
        "ids_i64": torch.tensor([10, 20, 30], dtype=torch.int64),
    }
    with StageRPCServer({"encode": _echo_scale}, host="127.0.0.1", port=0) as srv:
        from unittest import mock

        with mock.patch.dict("os.environ", {"HTTP_PROXY": "http://127.0.0.1:9", "http_proxy": "http://127.0.0.1:9"}):
            client = StageRPCClient(srv.base_url)
            health = client.health()
            assert health["ok"] is True and "encode" in health["stages"]
            out_t, stats = client.call_stage("encode", req_tensors, metadata={"trace": "t42"})
            assert stats["tx_bytes"] > 0 and stats["rx_bytes"] > 0
            assert stats["metadata"]["stage_ok"] == "t42"
            assert torch.equal(out_t["x_bf16"], (req_tensors["x_bf16"].float() * 2.0).to(torch.bfloat16))
            assert torch.equal(out_t["ids_i64"], req_tensors["ids_i64"] + 1)


def test_version_presets_and_topology_cli() -> None:
    assert orbit_x2v.__version__ == "0.5.0.1"
    for name, budget, keep in (("wan22_a14b_16g.json", 16.0, 40), ("wan22_a14b_12g.json", 12.0, 16)):
        d = json.loads((REPO_ROOT / "configs" / name).read_text(encoding="utf-8"))
        assert d["adapter"] == "wan22" and d["vram_budget_gb"] == budget and d["keep_gpu_blocks"] == keep

    raw = subprocess.check_output(
        [sys.executable, "-m", "orbit_x2v.cli", "topology", "--profile", "rtx5090_32g_pcie", "--workload", "h3_2k"],
        cwd=str(REPO_ROOT),
        text=True,
    )
    parsed = json.loads(raw)
    assert parsed["topology"]["sp_degree"] == 4
    assert parsed["sp_comm_estimate"]["sp_degree"] == 4


if __name__ == "__main__":
    test_parallel_safetensors_loader_exact_cpu()
    test_wan22_dual_expert_adapter_cpu()
    test_draft_guided_router_hint()
    test_ulysses_sp_non_divisible_exact_cpu()
    test_shared_weight_pool_and_stage_rpc_cpu()
    test_version_presets_and_topology_cli()
    print("ALL_ORBITX2V_CORE_TESTS_PASSED")
