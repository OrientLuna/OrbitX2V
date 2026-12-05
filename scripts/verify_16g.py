#!/usr/bin/env python3
"""16G GPU verification & readiness helper for OrbitX2V v0.4.0 + MiniMini-H3 v1.0."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


EXPECTED_MODELS = {
    "fl2va_v1.0": (
        "diffusion_models/minimini-h3-fl2va-svdq-v1.0.safetensors",
        "diffusion_models_pruned/minimini-h3-fl2va-svdq-v1.0.safetensors",
        "minimini-h3-fl2va-svdq-v1.0.safetensors",
    ),
    "ref2va_v1.0": (
        "diffusion_models/minimini-h3-ref2va-svdq-v1.0.safetensors",
        "diffusion_models_pruned/minimini-h3-ref2va-svdq-v1.0.safetensors",
        "minimini-h3-ref2va-svdq-v1.0.safetensors",
    ),
    "regen2k_v1.0": (
        "diffusion_models/minimini-h3-regen2k-svdq-v1.0.safetensors",
        "diffusion_models_pruned/minimini-h3-regen2k-svdq-v1.0.safetensors",
        "minimini-h3-regen2k-svdq-v1.0.safetensors",
    ),
    "clip_qwen3vl": ("text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",),
    "video_vae_std": ("vae/minimax_h3_video_vae_fp16.safetensors",),
    "audio_vae": ("vae/minimax_h3_audio_vae_fp32.safetensors",),
    "video_vae_fast24": (
        "vae/fast_h3_vae_noncausal_24l_bf16.safetensors",
        "regen_2k/vae_fast/fast_h3_vae_noncausal_24l_bf16.safetensors",
    ),
}


def resolve_first(models_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    for rel in candidates:
        p = models_dir / rel
        if p.exists():
            return p
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify OrbitX2V v0.4.0 & MiniMini-H3 v1.0 on 16G GPUs (e.g. RTX 5060 Ti 16G)")
    parser.add_argument("--models-dir", type=Path, default=Path.home() / "models/minimax-h3")
    parser.add_argument("--comfyui-root", type=Path, default=Path.cwd() / "ComfyUI")
    parser.add_argument("--gpu-id", type=str, default=None, help="CUDA device ID (respects CUDA_VISIBLE_DEVICES if unset)")
    parser.add_argument("--first-frame", type=Path, default=None, help="Optional 1024x576 image for --run-fl2va")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs_16g_check")
    parser.add_argument("--run-tests", action="store_true", help="Run OrbitX2V CPU and loader test suites")
    parser.add_argument("--run-fl2va", action="store_true", help="Run live 1024x576x124f MiniMini-H3-FL2VA smoke generation")
    args = parser.parse_args()

    if args.gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from orbit_x2v import __version__, detect_unified_memory, resolve_runtime_policy

    is_uma, gpu_info = detect_unified_memory(0)
    policy = resolve_runtime_policy(0)

    print(f"=== OrbitX2V v{__version__} | 16G Readiness Check ===")
    gpu_label = gpu_info.get("gpu_name", gpu_info.get("reason", "unknown"))
    gpu_vram = gpu_info.get("gpu_total_gib", "N/A")
    print(f"Detected GPU: {gpu_label} (total VRAM: {gpu_vram} GiB, is_uma={is_uma})")
    print(json.dumps({"is_uma": is_uma, "gpu": gpu_info, "policy": policy.to_dict()}, indent=2))

    found_paths: dict[str, Path | None] = {
        k: resolve_first(args.models_dir, cands) for k, cands in EXPECTED_MODELS.items()
    }
    fl2va_unet = found_paths["fl2va_v1.0"]

    if args.run_tests:
        test_summary = {"passed": [], "skipped": [], "failed": []}
        env = {
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT),
            "ORBIT_X2V_H3_MODELS_DIR": str(args.models_dir),
            "ORBIT_X2V_COMFYUI_ROOT": str(args.comfyui_root),
        }
        if fl2va_unet is not None:
            env["ORBIT_X2V_H3_TEST_UNET"] = str(fl2va_unet)
        for test_name in (
            "test_offline_cpu.py",
            "test_backends_and_streaming.py",
            "test_engine_core.py",
            "test_uma_paradigm.py",
            "test_dense_loader.py",
        ):
            tpath = REPO_ROOT / "tests" / test_name
            print(f"[RUN TEST] {tpath.name}", flush=True)
            test_env = {**env, "CUDA_VISIBLE_DEVICES": ""} if test_name == "test_offline_cpu.py" else env
            proc = subprocess.run(
                [sys.executable, "-B", str(tpath)],
                env=test_env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.stdout:
                print(proc.stdout.rstrip())
            if proc.stderr:
                print(proc.stderr.rstrip(), file=sys.stderr)
            if proc.returncode != 0:
                test_summary["failed"].append(test_name)
            elif "[SKIP]" in proc.stdout:
                test_summary["skipped"].append(test_name)
            else:
                test_summary["passed"].append(test_name)
        print("Test summary:", json.dumps(test_summary))
        if test_summary["failed"]:
            return 1

    inv = {}
    for k, cands in EXPECTED_MODELS.items():
        p = found_paths[k]
        inv[k] = {
            "path": str(p if p is not None else args.models_dir / cands[0]),
            "exists": p is not None,
            "gb": round(p.stat().st_size / (1024**3), 2) if p is not None else 0.0,
        }
    print("\n=== Model Asset Inventory ===")
    print(json.dumps(inv, indent=2))

    missing_fl2va = [k for k in ("fl2va_v1.0", "clip_qwen3vl", "video_vae_std", "audio_vae") if found_paths[k] is None]
    if args.run_fl2va:
        if missing_fl2va:
            print(
                f"\n[ERROR] Cannot run --run-fl2va; missing required assets under {args.models_dir}: {', '.join(missing_fl2va)}",
                file=sys.stderr,
            )
            return 1
        if not args.comfyui_root.exists():
            print(f"\n[ERROR] ComfyUI runtime not found at {args.comfyui_root}", file=sys.stderr)
            return 1
    elif fl2va_unet is None:
        print("\n[INFO] FL2VA v1.0 checkpoint not present under --models-dir; copy weights before running --run-fl2va.")
        return 0

    if not args.run_fl2va:
        print("\n=== Recommended FL2VA 16G Smoke Test Command ===")
        ff_hint = str(args.first_frame) if args.first_frame else "<path/to/keyframe_1024x576.png>"
        gpu_hint = args.gpu_id if args.gpu_id is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "0") or "0"
        print(
            f"CUDA_VISIBLE_DEVICES={gpu_hint} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\\n"
            f"  orbit-x2v dense \\\n"
            f"  --preset configs/minimini_h3_fl2va_svdq_16g.json \\\n"
            f"  --unet {fl2va_unet} \\\n"
            f"  --models-dir {args.models_dir} \\\n"
            f"  --comfyui-root {args.comfyui_root} \\\n"
            f"  --first-frame {ff_hint} \\\n"
            f"  --prompt 'Steady medium cinematic shot inside the blacksmith forge: glowing steel struck cleanly with metallic anvil rings and golden sparks.' \\\n"
            f"  --output {args.output_dir / 'smoke_fl2va_16g.mp4'}"
        )
        return 0

    from orbit_x2v.dense.runner import MiniMaxH3Runner

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = args.output_dir / "smoke_fl2va_16g.mp4"
    t0 = time.perf_counter()
    runner = MiniMaxH3Runner(
        comfyui_root=str(args.comfyui_root),
        models_dir=str(args.models_dir),
        vram_budget_gb=16.0,
    )
    res = runner.generate(
        unet_path=str(fl2va_unet),
        prompt=(
            "Steady medium cinematic shot inside a cozy studio: gentle camera push-in, "
            "natural motion and ambient room sound."
        ),
        output_mp4=str(out_mp4),
        first_frame=str(args.first_frame) if args.first_frame else None,
        width=1024,
        height=576,
        length=124,
        steps=20,
        keep_gpu_blocks="auto",
        mlp_chunk_size=None,
    )
    print("\n=== Live FL2VA Smoke Result ===")
    print(
        json.dumps(
            {
                "tested_model": "MiniMini-H3-FL2VA-v1.0",
                "gpu_name": gpu_label,
                "gpu_total_gib": gpu_vram,
                "elapsed_wall_s": round(time.perf_counter() - t0, 2),
                "result": res.__dict__,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
