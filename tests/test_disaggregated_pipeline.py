"""Unit tests for DisaggregatedDualGPUPipeline, DenseJob/Runner cache profile forwarding, and Ulysses PHB gating."""

from __future__ import annotations

import inspect
import time

import pytest
import torch

from orbit_x2v.dense.runner import MiniMaxH3Runner
from orbit_x2v.parallel import (
    DenseJob,
    DisaggregatedDualGPUPipeline,
    DisaggregatedSceneJob,
    DisaggregatedStageConfig,
    should_enable_ulysses_sp,
)


def _setup_dit():
    return {"dit_loaded": True}


def _dit_step(state, job: DisaggregatedSceneJob, cond):
    assert state["dit_loaded"] is True
    time.sleep(0.03)
    return cond + 10.0


def _setup_enc_vae():
    return {"enc_loaded": True, "vae_loaded": True}


def _enc_step(state, job: DisaggregatedSceneJob):
    assert state["enc_loaded"] is True
    time.sleep(0.02)
    return torch.full((2, 4), float(job.seed))


def _dec_step(state, job: DisaggregatedSceneJob, lat):
    assert state["vae_loaded"] is True
    time.sleep(0.02)
    return float(lat.mean().item())


def _setup_fail():
    raise RuntimeError("boom_in_worker")


def test_disaggregated_dual_gpu_pipeline_overlap_and_cond_cache() -> None:
    cfg = DisaggregatedStageConfig(dit_gpu_id=0, enc_vae_gpu_id=1, visible_devices_env_var="")
    jobs_batch1 = [
        DisaggregatedSceneJob(scene_id="s1", prompt="p1", seed=1),
        DisaggregatedSceneJob(scene_id="s2", prompt="p2", seed=2),
        DisaggregatedSceneJob(scene_id="s3", prompt="p1", seed=3),  # Repeat prompt -> conditioning cache hit!
    ]
    jobs_batch2 = [
        DisaggregatedSceneJob(scene_id="s4", prompt="p2", seed=4),  # Repeat prompt across batches -> cache hit!
    ]
    with DisaggregatedDualGPUPipeline(
        setup_dit_fn=_setup_dit,
        dit_fn=_dit_step,
        setup_enc_vae_fn=_setup_enc_vae,
        encode_fn=_enc_step,
        decode_fn=_dec_step,
        config=cfg,
    ) as pipe:
        s1 = pipe.run_batch(jobs_batch1)
        assert len(s1.outcomes) == 3
        assert [o.scene_id for o in s1.outcomes] == ["s1", "s2", "s3"]
        assert s1.outcomes[0].cache_hit is False
        assert s1.outcomes[1].cache_hit is False
        assert s1.outcomes[2].cache_hit is True
        assert s1.outcomes[0].output == pytest.approx(11.0)
        assert s1.outcomes[1].output == pytest.approx(12.0)
        assert s1.outcomes[2].output == pytest.approx(11.0)  # Reused p1 seed=1 tensor + 10
        assert s1.cache_stats["hits"] == 1

        s2 = pipe.run_batch(jobs_batch2)
        assert len(s2.outcomes) == 1
        assert s2.outcomes[0].cache_hit is True
        assert s2.outcomes[0].output == pytest.approx(12.0)


def test_disaggregated_pipeline_startup_error_propagates() -> None:
    cfg = DisaggregatedStageConfig(dit_gpu_id=0, enc_vae_gpu_id=1, visible_devices_env_var="")
    pipe = DisaggregatedDualGPUPipeline(
        setup_dit_fn=_setup_fail,
        dit_fn=_dit_step,
        setup_enc_vae_fn=_setup_enc_vae,
        encode_fn=_enc_step,
        decode_fn=_dec_step,
        config=cfg,
    )
    with pytest.raises(RuntimeError, match="boom_in_worker"):
        pipe.start()


def test_runner_and_dense_job_cache_profile_parameters() -> None:
    job = DenseJob(
        unet_path="m.safetensors",
        prompt="hello",
        output_mp4="out.mp4",
        step_cache_mode="taylorseer_r1",
        step_cache_video_damping=0.0,
        step_cache_audio_damping=0.15,
        step_cache_offload_to_cpu=True,
    )
    assert job.step_cache_mode == "taylorseer_r1"
    assert job.step_cache_audio_damping == 0.15
    assert job.step_cache_offload_to_cpu is True

    for method in (MiniMaxH3Runner.generate, MiniMaxH3Runner.generate_image, MiniMaxH3Runner._run_dit_stage):
        sig = inspect.signature(method)
        for p in ("step_cache_mode", "step_cache_video_damping", "step_cache_audio_damping", "step_cache_offload_to_cpu"):
            assert p in sig.parameters, f"{p} missing from {method.__name__}"


def test_ulysses_phb_gating() -> None:
    # Dual-4090 over PHB (6.65 GB/s per direction, 1.72s compute/step) MUST gate OFF
    ok_phb, rep_phb = should_enable_ulysses_sp(
        seq_len=17200,
        hidden_dim=7168,
        sp_degree=2,
        num_blocks=50,
        interconnect_gbps=6.65,
        single_gpu_step_s=1.72,
    )
    assert ok_phb is False
    assert rep_phb["remote_bytes_gb_per_rank"] == pytest.approx(12.329, abs=0.01)
    assert rep_phb["est_speedup"] < 1.0

    # High-bandwidth NVLink (200 GB/s) MUST gate ON cleanly
    ok_nv, rep_nv = should_enable_ulysses_sp(
        seq_len=17200,
        hidden_dim=7168,
        sp_degree=2,
        num_blocks=50,
        interconnect_gbps=200.0,
        single_gpu_step_s=1.72,
    )
    assert ok_nv is True
    assert rep_nv["est_speedup"] > 1.5
