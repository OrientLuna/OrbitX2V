"""Unified CLI entrypoint for OrbitX2V (Dense MiniMini-H3, LingBot-30B, MAGI-2-114B, and UMA)."""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any


def _find_configs_dir() -> Path | None:
    repo_cfg = Path(__file__).resolve().parent.parent / "configs"
    if repo_cfg.exists():
        return repo_cfg
    share_cfg = Path(sys.prefix) / "share/orbit-x2v/configs"
    if share_cfg.exists():
        return share_cfg
    return None


def _load_preset(preset_path: str | None) -> dict[str, Any]:
    if not preset_path:
        return {}
    p = Path(preset_path)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    cfg_dir = _find_configs_dir()
    if cfg_dir is not None:
        alt = cfg_dir.parent / p if p.parts[:1] == ("configs",) else cfg_dir / p.name
        if alt.exists():
            return json.loads(alt.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Preset config not found: {p}")


def _resolve_model_root(model_ref: str) -> Path:
    p = Path(model_ref)
    if p.exists():
        return p.resolve()
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(model_ref)).resolve()
    except Exception as exc:
        raise FileNotFoundError(
            f"Local model path '{model_ref}' not found and snapshot_download failed: {exc}"
        ) from exc


def _cmd_info(_args: argparse.Namespace) -> None:
    from . import __version__

    cfg_dir = _find_configs_dir()
    all_presets = sorted(p.name for p in cfg_dir.glob("*.json")) if cfg_dir is not None else []
    experimental: list[str] = []
    presets: list[str] = []
    for name in all_presets:
        if name.startswith("wan22_"):
            experimental.append(name)
        else:
            presets.append(name)

    payload: dict[str, Any] = {
        "package": "orbit-x2v",
        "version": __version__,
        "presets": presets,
        "experimental_presets": experimental,
    }
    try:
        from .uma import detect_unified_memory, resolve_runtime_policy

        _, uma_info = detect_unified_memory(0)
        payload["uma_detection"] = uma_info
        payload["resolved_policy"] = resolve_runtime_policy(0).to_dict()
        if uma_info.get("cuda_available"):
            from .hardware import detect_hardware

            payload["gpu_hardware"] = detect_hardware(0, measure_pcie=False).to_dict()
        else:
            payload["gpu_hardware"] = uma_info.get("reason", "CUDA unavailable")
    except Exception as exc:
        payload["gpu_hardware"] = f"unavailable: {exc}"
    print(json.dumps(payload, indent=2))


def _cmd_topology(args: argparse.Namespace) -> None:
    from .backends import recommend_topology
    from .parallel import estimate_sp_comm_overhead_ms

    topo = recommend_topology(args.profile, workload=args.workload)
    bw_gbps = 900.0 if "nvlink" in topo.interconnect.lower() and "c2c" not in topo.interconnect.lower() else (
        273.0 if "273" in topo.interconnect else 64.0
    )
    sp_est = estimate_sp_comm_overhead_ms(
        seq_len=int(args.sp_seq_len),
        hidden_dim=int(args.hidden_dim),
        sp_degree=topo.sp_degree,
        num_blocks=int(args.num_blocks),
        interconnect_gbps=bw_gbps,
    )
    print(json.dumps({"topology": asdict(topo), "sp_comm_estimate": sp_est}, indent=2))


def _resolve_dense_vae_and_resident_opts(
    cfg: dict[str, Any],
    *,
    video_vae_arg: str | None,
    fast_vae_arg: str | None,
    resident_arg: bool,
) -> tuple[str, str | None, bool]:
    """Resolve Stage-1 encode video VAE, optional decode-only fast VAE, and resident flag from CLI + preset."""
    encode_vae_cfg = cfg.get("encode_video_vae_name")
    raw_video_vae = video_vae_arg or encode_vae_cfg or cfg.get("video_vae_name") or "minimax_h3_video_vae_fp16.safetensors"
    fast_vae = fast_vae_arg if fast_vae_arg is not None else cfg.get("fast_video_vae_path")
    if (
        fast_vae is None
        and video_vae_arg is None
        and encode_vae_cfg
        and cfg.get("video_vae_name")
        and str(cfg["video_vae_name"]) != str(encode_vae_cfg)
        and "fast" in str(cfg["video_vae_name"]).lower()
    ):
        fast_vae = str(cfg["video_vae_name"])

    if resident_arg:
        resident_mode = True
    elif cfg.get("resident") is not None:
        resident_mode = bool(cfg.get("resident"))
    else:
        resident_mode = bool(cfg.get("runtime_paradigm") == "uma_resident" and cfg.get("offload") is False)
    return str(raw_video_vae), (str(fast_vae) if fast_vae is not None else None), resident_mode


def _cmd_dense(args: argparse.Namespace) -> None:
    from .dense.runner import DEFAULT_COMFYUI_ROOT, DEFAULT_MODELS_DIR, MiniMaxH3Runner

    cfg = _load_preset(args.preset)
    prompt_val = args.prompt
    if args.prompt_file:
        raw = json.loads(Path(args.prompt_file).read_text(encoding="utf-8"))
        prompt_val = str(raw.get("caption", raw.get("prompt", raw)))
    if not prompt_val:
        raise ValueError("Pass --prompt or --prompt-file for dense generation.")

    models_dir = str(args.models_dir or cfg.get("models_dir") or DEFAULT_MODELS_DIR)
    unet_path = args.unet or cfg.get("unet_path")
    if not unet_path:
        raise ValueError("Missing --unet or preset unet_path.")
    unet_cand = Path(unet_path)
    if not unet_cand.is_absolute():
        if unet_cand.exists():
            unet_path = str(unet_cand.resolve())
        else:
            for rel_cand in (
                Path(models_dir) / unet_cand,
                Path(models_dir) / "diffusion_models" / unet_cand.name,
                Path(models_dir) / "diffusion_models_pruned" / unet_cand.name,
            ):
                if rel_cand.exists():
                    unet_path = str(rel_cand.resolve())
                    break

    raw_keep = args.keep_gpu_blocks if args.keep_gpu_blocks is not None else cfg.get("keep_gpu_blocks")
    if isinstance(raw_keep, str) and raw_keep.strip().lstrip("+-").isdigit():
        keep_gpu_blocks: int | str | None = int(raw_keep.strip())
    else:
        keep_gpu_blocks = raw_keep

    resolved_video_vae_name, fast_vae_path, resident_mode = _resolve_dense_vae_and_resident_opts(
        cfg,
        video_vae_arg=args.video_vae,
        fast_vae_arg=args.fast_vae,
        resident_arg=bool(args.resident),
    )
    if fast_vae_path and not Path(fast_vae_path).is_absolute():
        cand = Path(fast_vae_path)
        if cand.exists():
            fast_vae_path = str(cand.resolve())
        else:
            for rel_vae in (
                Path(models_dir) / cand,
                Path(models_dir) / "vae" / cand.name,
                Path(models_dir) / "regen_2k/vae_fast" / cand.name,
            ):
                if rel_vae.exists():
                    fast_vae_path = str(rel_vae.resolve())
                    break

    stage1_budget = (
        float(args.stage1_vram_budget_gb)
        if args.stage1_vram_budget_gb is not None
        else (float(cfg["stage1_vram_budget_gb"]) if cfg.get("stage1_vram_budget_gb") is not None else None)
    )
    fast_disk_opt = True if args.fast_disk else cfg.get("fast_disk")
    ref_images = args.ref_image if args.ref_image else cfg.get("ref_images")
    ref_audios = args.ref_audio if args.ref_audio else cfg.get("ref_audios")
    if args.task and args.task != "auto":
        eff_task = str(args.task)
    elif ref_images or ref_audios:
        eff_task = "ref2va"
    else:
        eff_task = str(cfg.get("task", "fl2va"))
    ref_image_size = str(args.ref_image_size or cfg.get("ref_image_size", "match"))

    runner = MiniMaxH3Runner(
        comfyui_root=args.comfyui_root or cfg.get("comfyui_root") or str(DEFAULT_COMFYUI_ROOT),
        models_dir=models_dir,
        vram_budget_gb=float(args.vram_budget_gb if args.vram_budget_gb is not None else cfg.get("vram_budget_gb", 16.0)),
        resident=resident_mode,
        stage1_vram_budget_gb=stage1_budget,
        fast_disk=fast_disk_opt,
    )
    try:
        res = runner.generate(
            unet_path=unet_path,
            prompt=prompt_val,
            output_mp4=args.output,
            first_frame=args.first_frame,
            last_frame=args.last_frame,
            task=eff_task,
            ref_images=ref_images,
            ref_audios=ref_audios,
            ref_image_size=ref_image_size,
            width=int(args.width if args.width is not None else cfg.get("width", 1024)),
            height=int(args.height if args.height is not None else cfg.get("height", 576)),
            length=int(args.length if args.length is not None else cfg.get("length", 124)),
            steps=int(args.steps if args.steps is not None else cfg.get("steps", 20)),
            sampler_name=str(args.sampler or cfg.get("sampler", "euler")),
            scheduler_name=str(args.scheduler or cfg.get("scheduler", "simple")),
            seed=int(args.seed if args.seed is not None else cfg.get("seed", 9202)),
            clip_name=str(args.clip_name or cfg.get("clip_name", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")),
            video_vae_name=resolved_video_vae_name,
            audio_vae_name=str(args.audio_vae or cfg.get("audio_vae_name", "minimax_h3_audio_vae_fp32.safetensors")),
            fast_video_vae_path=fast_vae_path,
            pruned_loader=bool(not args.no_pruned_loader and cfg.get("pruned_loader", True)),
            keep_gpu_blocks=keep_gpu_blocks,
            mlp_chunk_size=(
                int(args.mlp_chunk_size)
                if args.mlp_chunk_size is not None
                else (int(cfg["mlp_chunk_size"]) if cfg.get("mlp_chunk_size") is not None else None)
            ),
            runtime_paradigm=cfg.get("runtime_paradigm"),
            sage_fp8_attention=bool(args.sage_fp8 or cfg.get("sage_fp8_attention", False)),
            step_cache_thresh=float(
                args.step_cache_thresh if args.step_cache_thresh is not None else cfg.get("step_cache_thresh", 0.0)
            ),
            ffmpeg_preset=str(args.ffmpeg_preset or cfg.get("ffmpeg_preset", "slow")),
        )
    finally:
        runner.close()
    print(json.dumps(asdict(res), indent=2))


def _cmd_run(args: argparse.Namespace) -> None:
    cfg = _load_preset(args.preset)
    if cfg.get("adapter") == "wan22":
        raise NotImplementedError(
            "Wan2.2-A14B dual-expert handoff is currently exposed via the Python API "
            "(orbit_x2v.adapters.Wan22DualExpertAdapter) and is not yet wired to `orbit-x2v run`."
        )

    import numpy as np
    import torch

    os.environ.setdefault("LINGBOT_MOE_REORDER_BACKEND", "triton_pack")
    os.environ.setdefault("LINGBOT_MOE_RESTORE_BACKEND", "triton")

    model_ref = args.model_root or cfg.get("model_root") or "WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static"
    model_root = _resolve_model_root(str(model_ref))
    if str(model_root) not in sys.path:
        sys.path.insert(0, str(model_root))

    import lingbot_sdnq_runtime
    from diffusers.utils import export_to_video
    from lingbot_video.pipeline_lingbot_video import DEFAULT_NEGATIVE_PROMPT, LingBotVideoPipeline

    from .adapters.lingbot import LingBotMoEAdapter
    from .scheduler import MoEDenoiseRunner, StageIsolatedPipeline

    prompt = args.prompt
    if not prompt and args.prompt_file:
        pf = Path(args.prompt_file)
        if pf.suffix == ".json":
            raw_p = json.loads(pf.read_text(encoding="utf-8"))
            prompt = raw_p["prompt"] if "prompt" in raw_p else json.dumps(raw_p.get("caption", raw_p), ensure_ascii=False)
        else:
            prompt = pf.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("Provide --prompt or --prompt-file.")

    vram_gb = float(args.vram_budget_gb if args.vram_budget_gb is not None else cfg.get("vram_budget_gb", 16.0))
    width = int(args.width if args.width is not None else cfg.get("width", 832))
    height = int(args.height if args.height is not None else cfg.get("height", 480))
    num_frames = int(args.num_frames if args.num_frames is not None else cfg.get("num_frames", 25))
    steps = int(args.steps if args.steps is not None else cfg.get("steps", 20))
    guidance_scale = float(args.guidance_scale if args.guidance_scale is not None else cfg.get("guidance_scale", 3.0))
    shift = float(args.shift if args.shift is not None else cfg.get("shift", 3.0))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 4201))
    step_cache_thresh = float(
        args.step_cache_thresh if args.step_cache_thresh is not None else cfg.get("step_cache_thresh", 0.0)
    )
    moe_top_k = int(args.moe_top_k if args.moe_top_k is not None else cfg.get("moe_top_k", 0))
    pin_layer0_full = bool(not args.no_pin_layer0 and cfg.get("pin_layer0_full", True))
    vae_tiling = bool(not args.no_vae_tiling and cfg.get("vae_tiling", True))
    kernel_mode = str(args.kernel_mode if args.kernel_mode is not None else cfg.get("kernel_mode", "fused_w4a16"))
    precision_mode = str(
        args.precision_mode if args.precision_mode is not None else cfg.get("precision_mode", "fast")
    )
    attn_backend = str(args.attn_backend if args.attn_backend is not None else cfg.get("attn_backend", "auto"))
    fuse_adaln = bool(not args.no_fuse_adaln and cfg.get("fuse_adaln", True))
    fuse_qk_rope = bool(not args.no_fuse_qk_rope and cfg.get("fuse_qk_rope", True))

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with lingbot_sdnq_runtime._patch_qwen_loader():
        pipe = LingBotVideoPipeline.from_pretrained(
            str(model_root),
            transformer=None,
            trust_remote_code=True,
            torch_dtype={"default": torch.bfloat16, "text_encoder": torch.bfloat16, "vae": torch.float32},
        )
    stage_pipe = StageIsolatedPipeline(
        pipe,
        device="cuda",
        enable_vae_tiling=vae_tiling,
        enable_vae_slicing=vae_tiling,
    )

    latent_t = (num_frames - 1) // 4 + 1
    expected_tokens = latent_t * (height // 16) * (width // 16) * (2 if args.batch_cfg else 1) + 256

    adapter = LingBotMoEAdapter.from_pretrained(
        model_root,
        vram_budget_gb=vram_gb,
        dequant_chunk_experts=int(cfg.get("dequant_chunk", 64)),
        ring_layers=int(cfg.get("ring_layers", 2)),
        expected_num_tokens=expected_tokens,
        measure_pcie=True,
        defer_gpu_alloc=True,
        step_cache_thresh=step_cache_thresh,
        step_cache_warmup=int(cfg.get("step_cache_warmup", 4)),
        step_cache_tail=int(cfg.get("step_cache_tail", 3)),
        step_cache_max_skips=int(cfg.get("step_cache_max_skips", 2)),
        moe_top_k=moe_top_k,
        pin_layer0_full=pin_layer0_full,
        kernel_mode=kernel_mode,
        fuse_adaln=fuse_adaln,
        fuse_qk_rope=fuse_qk_rope,
        attn_backend=attn_backend,
        precision_mode=precision_mode,
        device="cuda",
    )
    load_s = time.perf_counter() - t0

    tg0 = time.perf_counter()
    p_emb, p_mask, n_emb, n_mask = stage_pipe.encode_prompts(prompt, DEFAULT_NEGATIVE_PROMPT, keep_text_encoder_on_cpu=True)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    latents = torch.randn((1, 16, latent_t, height // 8, width // 8), generator=gen, device="cuda", dtype=torch.float32)

    runner = MoEDenoiseRunner(pipe.scheduler)
    latents, step_counts = runner.run(
        moe_adapter=adapter,
        latents=latents,
        prompt_embeds=p_emb,
        prompt_mask=p_mask,
        neg_embeds=n_emb,
        neg_mask=n_mask,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        shift=shift,
        generator=gen,
        batch_cfg=args.batch_cfg,
        device=torch.device("cuda"),
    )
    frames = stage_pipe.decode_latents(latents, offload_vae_after=True)
    torch.cuda.synchronize()
    gen_s = time.perf_counter() - tg0

    arr = np.asarray(frames)
    if arr.ndim == 5 and arr.shape[0] == 1:
        arr = arr[0]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(list(arr), str(out_path), fps=24)

    report = {
        "hardware": adapter.hw.to_dict(),
        "tier_plan": adapter.plan.to_dict(),
        "engine_stats": adapter.engine.stats,
        "step_cache_stats": adapter.step_cache.stats,
        "step_counts": step_counts,
        "load_seconds": round(load_s, 3),
        "generation_seconds": round(gen_s, 3),
        "torch_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024.0**2), 2),
        "torch_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024.0**2), 2),
        "output": str(out_path),
    }
    print(json.dumps(report, indent=2))
    adapter.close()


def _cmd_magi2_plan(args: argparse.Namespace) -> None:
    from .adapters.magi2 import compute_magi2_tier1_slots_per_layer

    if args.paradigm == "single":
        k, summary = compute_magi2_tier1_slots_per_layer(
            vram_budget_gb=args.vram_budget_gb,
            num_moe_layers=36,
            backbone_gb=9.941,
            activation_reserve_gb=args.activation_reserve_gb,
        )
        out = {"paradigm": "single", "tier1_experts_per_layer": k, "plan": summary}
    else:
        split_layer = int(args.split_layer)
        # MAGI-2 MoE layers are 2..37 across 40 transformer blocks (0,1 and 38,39 are dense).
        exp0 = max(1, min(36, split_layer - 2))
        exp1 = max(1, 36 - exp0)
        b0 = round(9.941 * (split_layer / 40.0), 3)
        b1 = round(9.941 - b0, 3)
        budget1 = args.vram_budget_gb_gpu1 if args.vram_budget_gb_gpu1 is not None else args.vram_budget_gb
        k0, p0 = compute_magi2_tier1_slots_per_layer(
            vram_budget_gb=args.vram_budget_gb,
            num_moe_layers=exp0,
            backbone_gb=b0,
            activation_reserve_gb=args.activation_reserve_gb,
        )
        k1, p1 = compute_magi2_tier1_slots_per_layer(
            vram_budget_gb=budget1,
            num_moe_layers=exp1,
            backbone_gb=b1,
            activation_reserve_gb=args.activation_reserve_gb,
        )
        out = {
            "paradigm": "dual_pp",
            "split_layer": split_layer,
            "stage0": {"moe_layers": exp0, "tier1_experts_per_layer": k0, "plan": p0},
            "stage1": {"moe_layers": exp1, "tier1_experts_per_layer": k1, "plan": p1},
        }
    print(json.dumps(out, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="orbit-x2v",
        description="OrbitX2V Unified Engine CLI (Dense MiniMini-H3, LingBot-30B, MAGI-2-114B, and UMA)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show presets, UMA detection, and local GPU telemetry")
    p_info.set_defaults(func=_cmd_info)

    p_dense = sub.add_parser("dense", help="Run Pruned+SVDQuant Dense MiniMax-H3 / MiniMini-H3 inference (<16G or UMA)")
    p_dense.add_argument("--preset", default=None)
    p_dense.add_argument("--unet", default=None)
    p_dense.add_argument("--comfyui-root", default=None)
    p_dense.add_argument("--models-dir", default=None)
    p_dense.add_argument("--vram-budget-gb", type=float, default=None)
    p_dense.add_argument("--prompt", default=None)
    p_dense.add_argument("--prompt-file", default=None)
    p_dense.add_argument("--first-frame", default=None)
    p_dense.add_argument("--last-frame", default=None)
    p_dense.add_argument("--task", choices=["auto", "fl2va", "ref2va"], default=None)
    p_dense.add_argument("--ref-image", action="append", default=None, help="Repeatable reference image (<Picture 1..N>)")
    p_dense.add_argument("--ref-audio", action="append", default=None, help="Repeatable reference audio (<Audio 1..N>)")
    p_dense.add_argument("--ref-image-size", choices=["match", "max"], default=None)
    p_dense.add_argument("--stage1-vram-budget-gb", type=float, default=None)
    p_dense.add_argument("--fast-disk", action="store_true")
    p_dense.add_argument("--width", type=int, default=None)
    p_dense.add_argument("--height", type=int, default=None)
    p_dense.add_argument("--length", type=int, default=None)
    p_dense.add_argument("--steps", type=int, default=None)
    p_dense.add_argument("--sampler", default=None)
    p_dense.add_argument("--scheduler", default=None)
    p_dense.add_argument("--seed", type=int, default=None)
    p_dense.add_argument("--clip-name", default=None)
    p_dense.add_argument("--video-vae", default=None)
    p_dense.add_argument("--audio-vae", default=None)
    p_dense.add_argument("--no-pruned-loader", action="store_true")
    p_dense.add_argument("--keep-gpu-blocks", type=str, default=None)
    p_dense.add_argument("--mlp-chunk-size", type=int, default=None)
    p_dense.add_argument("--resident", action="store_true")
    p_dense.add_argument("--sage-fp8", action="store_true")
    p_dense.add_argument("--step-cache-thresh", type=float, default=None)
    p_dense.add_argument("--fast-vae", default=None)
    p_dense.add_argument("--ffmpeg-preset", default=None)
    p_dense.add_argument("--output", required=True)
    p_dense.set_defaults(func=_cmd_dense)

    p_run = sub.add_parser("run", help="Run OrbitX2V Tiered-Streaming MoE inference (<12G / <16G)")
    p_run.add_argument("--preset", default=None)
    p_run.add_argument("--model-root", default=None)
    p_run.add_argument("--prompt", default=None)
    p_run.add_argument("--prompt-file", default=None)
    p_run.add_argument("--vram-budget-gb", type=float, default=None)
    p_run.add_argument("--width", type=int, default=None)
    p_run.add_argument("--height", type=int, default=None)
    p_run.add_argument("--num-frames", type=int, default=None)
    p_run.add_argument("--steps", type=int, default=None)
    p_run.add_argument("--guidance-scale", type=float, default=None)
    p_run.add_argument("--shift", type=float, default=None)
    p_run.add_argument("--seed", type=int, default=None)
    p_run.add_argument("--step-cache-thresh", type=float, default=None)
    p_run.add_argument("--moe-top-k", type=int, default=None)
    p_run.add_argument("--kernel-mode", choices=["fused_w4a16", "cublas_exact"], default=None)
    p_run.add_argument("--precision-mode", choices=["fast", "exact"], default=None)
    p_run.add_argument("--attn-backend", choices=["auto", "native", "flash", "cudnn", "sage_fp8"], default=None)
    p_run.add_argument("--no-fuse-adaln", action="store_true")
    p_run.add_argument("--no-fuse-qk-rope", action="store_true")
    p_run.add_argument("--batch-cfg", action="store_true")
    p_run.add_argument("--no-pin-layer0", action="store_true")
    p_run.add_argument("--no-vae-tiling", action="store_true")
    p_run.add_argument("--output", required=True)
    p_run.set_defaults(func=_cmd_run)

    p_m2 = sub.add_parser("magi2-plan", help="Pure-CPU capacity planning for MAGI-2-preview 114B NVFP4")
    p_m2.add_argument("--paradigm", choices=["single", "dual_pp"], default="single")
    p_m2.add_argument("--vram-budget-gb", type=float, default=44.0)
    p_m2.add_argument("--vram-budget-gb-gpu1", type=float, default=None)
    p_m2.add_argument("--split-layer", type=int, default=22)
    p_m2.add_argument("--activation-reserve-gb", type=float, default=12.0)
    p_m2.set_defaults(func=_cmd_magi2_plan)

    p_topo = sub.add_parser("topology", help="Recommend cluster/GPU parallel & concurrency topology (OrbitX2V v0.4.0)")
    p_topo.add_argument(
        "--profile",
        required=True,
        help="Hardware profile (e.g. rtx5090_32g_pcie, pro6000_96g_pcie, h100_nvlink, dgx_spark_unified)",
    )
    p_topo.add_argument("--workload", default="h3_576p", choices=("h3_576p", "h3_1080p", "h3_2k"))
    p_topo.add_argument("--sp-seq-len", type=int, default=133000)
    p_topo.add_argument("--hidden-dim", type=int, default=5376)
    p_topo.add_argument("--num-blocks", type=int, default=50)
    p_topo.set_defaults(func=_cmd_topology)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
