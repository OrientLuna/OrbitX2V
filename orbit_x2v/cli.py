"""CLI entrypoint for OrbitX2V."""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _load_preset(preset_path: str | None) -> dict[str, Any]:
    if not preset_path:
        return {}
    p = Path(preset_path)
    if not p.exists():
        raise FileNotFoundError(f"Preset config not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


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
    repo_root = Path(__file__).resolve().parent.parent
    cfg_dir = repo_root / "configs"
    presets = sorted(p.name for p in cfg_dir.glob("*.json")) if cfg_dir.exists() else []
    payload: dict[str, Any] = {
        "package": "orbit-x2v",
        "version": "0.3.0",
        "presets": presets,
    }
    try:
        from .hardware import detect_hardware

        payload["gpu_hardware"] = detect_hardware(0, measure_pcie=False).to_dict()
    except Exception as exc:
        payload["gpu_hardware"] = f"unavailable: {exc}"
    print(json.dumps(payload, indent=2))


def _cmd_run(args: argparse.Namespace) -> None:
    import torch

    os.environ.setdefault("LINGBOT_MOE_REORDER_BACKEND", "triton_pack")
    os.environ.setdefault("LINGBOT_MOE_RESTORE_BACKEND", "triton")
    cfg = _load_preset(args.preset)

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
    parser = argparse.ArgumentParser(prog="orbit-x2v", description="OrbitX2V Expert-Tiered Streaming CLI (<12G / <16G)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show presets and local GPU telemetry")
    p_info.set_defaults(func=_cmd_info)

    p_run = sub.add_parser("run", help="Run OrbitX2V inference")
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

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
