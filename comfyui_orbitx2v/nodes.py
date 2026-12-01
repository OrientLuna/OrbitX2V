"""Standalone ComfyUI custom nodes for OrbitX2V."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

HF_MIRROR_CHOICES = [
    "auto (follow env)",
    "https://hf-mirror.com (China Mirror)",
    "https://huggingface.co (Official)",
]


def _apply_hf_mirror(hf_mirror: str) -> str | None:
    """Configure HF_ENDPOINT based on node selector without mutating when set to auto."""
    choice = (hf_mirror or "").strip()
    if choice.startswith("https://hf-mirror.com"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        return "https://hf-mirror.com"
    if choice.startswith("https://huggingface.co"):
        os.environ["HF_ENDPOINT"] = "https://huggingface.co"
        return "https://huggingface.co"
    return os.environ.get("HF_ENDPOINT")


def _resolve_model_root(model_ref: str, hf_mirror: str = "auto (follow env)") -> Path:
    ref = (model_ref or "").strip()
    if not ref:
        raise ValueError(
            "model_root is empty / 模型路径为空。请填写本地模型目录路径，或填写 HuggingFace 仓库 ID "
            "(WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static)。"
        )
    p = Path(ref).expanduser()
    if p.exists():
        # Local path found on disk: bypass network completely (best for offline/pre-downloaded weights).
        return p.resolve()

    endpoint = _apply_hf_mirror(hf_mirror)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "Missing huggingface-hub / 缺少 huggingface-hub 依赖，请执行：\n"
            "pip install -r custom_nodes/ComfyUI-OrbitX2V/requirements.txt"
        ) from exc

    try:
        return Path(snapshot_download(ref)).resolve()
    except Exception as exc:
        raise RuntimeError(
            f"无法加载或下载模型 '{ref}' (当前 HF_ENDPOINT={endpoint or 'https://huggingface.co'})。\n"
            "国内用户防超时解决方案：\n"
            "  1) 在节点的 hf_mirror 下拉框直接选择 'https://hf-mirror.com (China Mirror)'；\n"
            "  2) 或提前用魔搭/hf-mirror/迅雷把模型下载到本地文件夹，直接把本地绝对路径填入 model_root。\n"
            f"原始错误 / Underlying error: {exc}"
        ) from exc


def _get_comfy_output_dir() -> Path:
    try:
        import folder_paths  # type: ignore

        return Path(folder_paths.get_output_directory()).resolve()
    except Exception:
        out = Path.cwd() / "output"
        out.mkdir(parents=True, exist_ok=True)
        return out


def _frames_to_comfy_image(frames: Any) -> torch.Tensor:
    """Convert decoded video frames into standard ComfyUI IMAGE tensor [T, H, W, 3] float32 in [0, 1]."""
    if isinstance(frames, torch.Tensor):
        t = frames.detach().cpu()
        if t.ndim == 5 and t.shape[0] == 1:
            t = t[0]
        if t.ndim == 4 and t.shape[1] in (3, 4) and t.shape[-1] not in (3, 4):
            t = t.permute(0, 2, 3, 1)
        if t.dtype == torch.uint8 or float(t.max()) > 1.5:
            t = t.float() / 255.0
        else:
            t = t.float()
        return t[..., :3].clamp(0.0, 1.0).contiguous()

    if isinstance(frames, (list, tuple)):
        items = [np.asarray(x) for x in frames]
        arr = np.stack(items, axis=0)
    else:
        arr = np.asarray(frames)

    if arr.ndim == 5 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 4 and arr.shape[1] in (3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.transpose(arr, (0, 2, 3, 1))
    if arr.ndim != 4 or arr.shape[-1] < 3:
        raise ValueError(f"Expected decoded video frames shape [T, H, W, 3], got {arr.shape}")

    arr = arr[..., :3]
    if np.issubdtype(arr.dtype, np.integer) or float(np.max(arr)) > 1.5:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
    return torch.from_numpy(np.clip(arr, 0.0, 1.0)).contiguous()


@dataclass
class OrbitLingBotHandle:
    stage_pipe: Any
    adapter: Any
    scheduler: Any
    model_root: str
    config: dict[str, Any] = field(default_factory=dict)

    def close(self) -> None:
        if self.adapter is not None and hasattr(self.adapter, "close"):
            try:
                self.adapter.close()
            except Exception:
                pass


_ACTIVE_HANDLE_CACHE: dict[tuple[Any, ...], OrbitLingBotHandle] = {}


def _clear_cached_handles(keep_key: tuple[Any, ...] | None = None) -> None:
    for key in list(_ACTIVE_HANDLE_CACHE.keys()):
        if key == keep_key:
            continue
        handle = _ACTIVE_HANDLE_CACHE.pop(key)
        handle.close()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class OrbitX2VLingBotLoader:
    """Load LingBot-Video-MoE-30B-A3B with OrbitX2V expert-tiered streaming."""

    CATEGORY = "OrbitX2V"
    RETURN_TYPES = ("ORBIT_LINGBOT_PIPE",)
    RETURN_NAMES = ("orbit_pipe",)
    FUNCTION = "load_pipeline"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model_root": (
                    "STRING",
                    {"default": "WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static", "multiline": False},
                ),
                "hf_mirror": (HF_MIRROR_CHOICES, {"default": "auto (follow env)"}),
                "vram_budget_gb": ("FLOAT", {"default": 16.0, "min": 8.0, "max": 80.0, "step": 0.5}),
                "precision_mode": (["fast", "exact"], {"default": "fast"}),
                "step_cache_thresh": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 0.35, "step": 0.01}),
                "attn_backend": (["auto", "native", "flash", "cudnn", "sage_fp8"], {"default": "auto"}),
                "kernel_mode": (["fused_w4a16", "cublas_exact"], {"default": "fused_w4a16"}),
                "fuse_adaln": ("BOOLEAN", {"default": True}),
                "fuse_qk_rope": ("BOOLEAN", {"default": True}),
                "vae_tiling": ("BOOLEAN", {"default": True}),
                "moe_top_k": ("INT", {"default": 0, "min": 0, "max": 16, "step": 1}),
            }
        }

    def load_pipeline(
        self,
        model_root: str,
        hf_mirror: str,
        vram_budget_gb: float,
        precision_mode: str,
        step_cache_thresh: float,
        attn_backend: str,
        kernel_mode: str,
        fuse_adaln: bool,
        fuse_qk_rope: bool,
        vae_tiling: bool,
        moe_top_k: int,
    ) -> tuple[OrbitLingBotHandle]:
        cache_key = (
            model_root,
            hf_mirror,
            float(vram_budget_gb),
            precision_mode,
            round(float(step_cache_thresh), 4),
            attn_backend,
            kernel_mode,
            bool(fuse_adaln),
            bool(fuse_qk_rope),
            bool(vae_tiling),
            int(moe_top_k),
        )
        cached = _ACTIVE_HANDLE_CACHE.get(cache_key)
        if cached is not None:
            return (cached,)

        _clear_cached_handles(keep_key=cache_key)

        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("LINGBOT_MOE_REORDER_BACKEND", "triton_pack")
        os.environ.setdefault("LINGBOT_MOE_RESTORE_BACKEND", "triton")

        try:
            from orbit_x2v.adapters.lingbot import LingBotMoEAdapter
            from orbit_x2v.scheduler import StageIsolatedPipeline
        except ImportError as exc:
            raise RuntimeError(
                "Missing 'orbit-x2v' package or LingBot runtime dependency / 未检测到 orbit-x2v 引擎包或 LingBot 依赖。\n"
                "请在当前 ComfyUI Python 环境中安装：\n"
                "  pip install orbit-x2v  （如未发版可用 pip install -r requirements.txt）\n"
                f"原始错误 / Underlying error: {exc}"
            ) from exc

        resolved_root = _resolve_model_root(model_root, hf_mirror=hf_mirror)
        if str(resolved_root) not in sys.path:
            sys.path.insert(0, str(resolved_root))

        try:
            import lingbot_sdnq_runtime
            from lingbot_video.pipeline_lingbot_video import LingBotVideoPipeline
        except ImportError as exc:
            raise RuntimeError(
                f"在 '{resolved_root}' 下未能加载 lingbot_video / sdnq 运行时。\n"
                "请确认模型目录完整（含 lingbot_sdnq_runtime.py 与 lingbot_video/），且已安装 sdnq：\n"
                "  pip install git+https://github.com/Disty0/sdnq.git\n"
                f"原始错误 / Underlying error: {exc}"
            ) from exc

        with lingbot_sdnq_runtime._patch_qwen_loader():
            pipe = LingBotVideoPipeline.from_pretrained(
                str(resolved_root),
                transformer=None,
                trust_remote_code=True,
                torch_dtype={"default": torch.bfloat16, "text_encoder": torch.bfloat16, "vae": torch.float32},
            )

        stage_pipe = StageIsolatedPipeline(
            pipe,
            device="cuda",
            enable_vae_tiling=bool(vae_tiling),
            enable_vae_slicing=bool(vae_tiling),
        )
        adapter = LingBotMoEAdapter.from_pretrained(
            resolved_root,
            vram_budget_gb=float(vram_budget_gb),
            dequant_chunk_experts=64,
            ring_layers=2,
            expected_num_tokens=12000,
            measure_pcie=True,
            defer_gpu_alloc=True,
            step_cache_thresh=float(step_cache_thresh),
            moe_top_k=int(moe_top_k),
            pin_layer0_full=True,
            kernel_mode=kernel_mode,
            fuse_adaln=bool(fuse_adaln),
            fuse_qk_rope=bool(fuse_qk_rope),
            attn_backend=attn_backend,
            precision_mode=precision_mode,
            device="cuda",
        )
        handle = OrbitLingBotHandle(
            stage_pipe=stage_pipe,
            adapter=adapter,
            scheduler=pipe.scheduler,
            model_root=str(resolved_root),
            config={
                "vram_budget_gb": float(vram_budget_gb),
                "precision_mode": precision_mode,
                "step_cache_thresh": float(step_cache_thresh),
                "attn_backend": attn_backend,
                "kernel_mode": kernel_mode,
                "hf_mirror": hf_mirror,
            },
        )
        _ACTIVE_HANDLE_CACHE[cache_key] = handle
        return (handle,)


class OrbitX2VLingBotSampler:
    """Run Stage-Isolated Text Encode -> MoE Denoise -> VAE Decode and output ComfyUI IMAGE frames."""

    CATEGORY = "OrbitX2V"
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("images", "mp4_path", "metrics_json")
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "orbit_pipe": ("ORBIT_LINGBOT_PIPE",),
                "prompt": (
                    "STRING",
                    {
                        "default": "Cinematic anime lighthouse by storm waves at golden sunset, dramatic volumetric light",
                        "multiline": True,
                    },
                ),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 832, "min": 256, "max": 1920, "step": 16}),
                "height": ("INT", {"default": 480, "min": 256, "max": 1088, "step": 16}),
                "num_frames": ("INT", {"default": 25, "min": 5, "max": 125, "step": 4}),
                "steps": ("INT", {"default": 20, "min": 4, "max": 60, "step": 1}),
                "guidance_scale": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 12.0, "step": 0.1}),
                "shift": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 10.0, "step": 0.1}),
                "seed": ("INT", {"default": 4201, "min": 0, "max": 2147483647}),
                "batch_cfg": ("BOOLEAN", {"default": False}),
                "save_mp4": ("BOOLEAN", {"default": True}),
                "output_filename_prefix": ("STRING", {"default": "orbit_x2v", "multiline": False}),
                "fps": ("INT", {"default": 24, "min": 8, "max": 60, "step": 1}),
                "release_after": ("BOOLEAN", {"default": False}),
            }
        }

    def generate(
        self,
        orbit_pipe: OrbitLingBotHandle,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        num_frames: int,
        steps: int,
        guidance_scale: float,
        shift: float,
        seed: int,
        batch_cfg: bool,
        save_mp4: bool,
        output_filename_prefix: str,
        fps: int,
        release_after: bool,
    ) -> tuple[torch.Tensor, str, str]:
        from orbit_x2v.scheduler import MoEDenoiseRunner

        neg = negative_prompt.strip()
        if not neg:
            try:
                from lingbot_video.pipeline_lingbot_video import DEFAULT_NEGATIVE_PROMPT

                neg = DEFAULT_NEGATIVE_PROMPT
            except Exception:
                neg = ""

        dev = orbit_pipe.stage_pipe.device
        t0 = time.perf_counter()
        if torch.cuda.is_available() and dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        p_emb, p_mask, n_emb, n_mask = orbit_pipe.stage_pipe.encode_prompts(
            prompt, neg, keep_text_encoder_on_cpu=True
        )
        latent_t = (int(num_frames) - 1) // 4 + 1
        gen = torch.Generator(device=dev.type).manual_seed(int(seed))
        latents = torch.randn(
            (1, 16, latent_t, int(height) // 8, int(width) // 8),
            generator=gen,
            device=dev,
            dtype=torch.float32,
        )

        runner = MoEDenoiseRunner(orbit_pipe.scheduler)
        latents, step_counts = runner.run(
            moe_adapter=orbit_pipe.adapter,
            latents=latents,
            prompt_embeds=p_emb,
            prompt_mask=p_mask,
            neg_embeds=n_emb,
            neg_mask=n_mask,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
            shift=float(shift),
            generator=gen,
            batch_cfg=bool(batch_cfg),
            device=dev,
        )
        frames = orbit_pipe.stage_pipe.decode_latents(latents, offload_vae_after=True)
        if torch.cuda.is_available() and dev.type == "cuda":
            torch.cuda.synchronize(dev)
        gen_s = time.perf_counter() - t0

        images = _frames_to_comfy_image(frames)

        mp4_path_str = ""
        if save_mp4:
            from diffusers.utils import export_to_video

            out_dir = _get_comfy_output_dir()
            out_dir.mkdir(parents=True, exist_ok=True)
            mp4_file = out_dir / f"{output_filename_prefix}_{int(seed)}_{int(num_frames)}f.mp4"
            np_frames = (images.numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            export_to_video(list(np_frames), str(mp4_file), fps=int(fps))
            mp4_path_str = str(mp4_file)

        adapter = orbit_pipe.adapter
        metrics = {
            "generation_seconds": round(gen_s, 3),
            "num_frames": int(images.shape[0]),
            "width": int(images.shape[2]),
            "height": int(images.shape[1]),
            "step_counts": step_counts,
            "engine_stats": getattr(getattr(adapter, "engine", None), "stats", {}),
            "step_cache_stats": getattr(getattr(adapter, "step_cache", None), "stats", {}),
            "torch_peak_allocated_mb": (
                round(torch.cuda.max_memory_allocated(dev) / (1024.0**2), 2)
                if (torch.cuda.is_available() and dev.type == "cuda")
                else 0.0
            ),
            "mp4_path": mp4_path_str,
        }

        if release_after:
            _clear_cached_handles()
            orbit_pipe.close()

        return (images, mp4_path_str, json.dumps(metrics, indent=2, ensure_ascii=False))


class OrbitX2VMagi2Planner:
    """Pure-CPU Tier-1 / Tier-2 VRAM planner for MAGI-2-preview 114B NVFP4."""

    CATEGORY = "OrbitX2V"
    RETURN_TYPES = ("STRING", "INT", "FLOAT")
    RETURN_NAMES = ("plan_json", "tier1_experts_per_layer", "tier2_pinned_gb")
    FUNCTION = "plan_capacity"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "paradigm": (["single", "dual_pp"], {"default": "single"}),
                "vram_budget_gb": ("FLOAT", {"default": 44.0, "min": 24.0, "max": 96.0, "step": 1.0}),
                "vram_budget_gb_gpu1": ("FLOAT", {"default": 44.0, "min": 24.0, "max": 96.0, "step": 1.0}),
                "split_layer": ("INT", {"default": 22, "min": 4, "max": 36, "step": 1}),
                "activation_reserve_gb": ("FLOAT", {"default": 12.0, "min": 4.0, "max": 24.0, "step": 0.5}),
            }
        }

    def plan_capacity(
        self,
        paradigm: str,
        vram_budget_gb: float,
        vram_budget_gb_gpu1: float,
        split_layer: int,
        activation_reserve_gb: float,
    ) -> tuple[str, int, float]:
        from orbit_x2v.adapters.magi2 import compute_magi2_tier1_slots_per_layer

        if paradigm == "single":
            k, summary = compute_magi2_tier1_slots_per_layer(
                vram_budget_gb=float(vram_budget_gb),
                num_moe_layers=36,
                backbone_gb=9.941,
                activation_reserve_gb=float(activation_reserve_gb),
            )
            payload = {"paradigm": "single", "tier1_experts_per_layer": k, "plan": summary}
            tier2_gb = float(summary.get("tier2_pinned_gb", summary.get("tier2_gb", 0.0)))
            return (json.dumps(payload, indent=2), int(k), round(tier2_gb, 3))

        exp0 = max(1, min(36, int(split_layer) - 2))
        exp1 = max(1, 36 - exp0)
        b0 = round(9.941 * (int(split_layer) / 40.0), 3)
        b1 = round(9.941 - b0, 3)
        k0, p0 = compute_magi2_tier1_slots_per_layer(
            vram_budget_gb=float(vram_budget_gb),
            num_moe_layers=exp0,
            backbone_gb=b0,
            activation_reserve_gb=float(activation_reserve_gb),
        )
        k1, p1 = compute_magi2_tier1_slots_per_layer(
            vram_budget_gb=float(vram_budget_gb_gpu1),
            num_moe_layers=exp1,
            backbone_gb=b1,
            activation_reserve_gb=float(activation_reserve_gb),
        )
        tier2_total = float(p0.get("tier2_pinned_gb", p0.get("tier2_gb", 0.0))) + float(
            p1.get("tier2_pinned_gb", p1.get("tier2_gb", 0.0))
        )
        payload = {
            "paradigm": "dual_pp",
            "split_layer": int(split_layer),
            "stage0": {"moe_layers": exp0, "tier1_experts_per_layer": k0, "plan": p0},
            "stage1": {"moe_layers": exp1, "tier1_experts_per_layer": k1, "plan": p1},
        }
        return (json.dumps(payload, indent=2), int(k0 + k1) // 2, round(tier2_total, 3))


class OrbitX2VHardwareProbe:
    """Detect local GPU VRAM, host RAM, and cgroup v2 headroom inside ComfyUI."""

    CATEGORY = "OrbitX2V"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("telemetry_json",)
    FUNCTION = "probe"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "gpu_index": ("INT", {"default": 0, "min": 0, "max": 7, "step": 1}),
            }
        }

    def probe(self, gpu_index: int) -> tuple[str]:
        from orbit_x2v.hardware import detect_hardware, read_cgroup_available_mb

        vm = psutil.virtual_memory()
        payload: dict[str, Any] = {
            "host_total_gb": round(vm.total / (1024.0**3), 2),
            "host_available_gb": round(vm.available / (1024.0**3), 2),
            "host_cgroup_available_mb": read_cgroup_available_mb(),
            "cuda_available": bool(torch.cuda.is_available()),
            "hf_endpoint": os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        }
        try:
            hw = detect_hardware(int(gpu_index), measure_pcie=False)
            payload["gpu_hardware"] = hw.to_dict()
        except Exception as exc:
            payload["gpu_hardware"] = {"status": "unavailable", "reason": str(exc)}
        return (json.dumps(payload, indent=2),)


NODE_CLASS_MAPPINGS = {
    "OrbitX2VLingBotLoader": OrbitX2VLingBotLoader,
    "OrbitX2VLingBotSampler": OrbitX2VLingBotSampler,
    "OrbitX2VMagi2Planner": OrbitX2VMagi2Planner,
    "OrbitX2VHardwareProbe": OrbitX2VHardwareProbe,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OrbitX2VLingBotLoader": "OrbitX2V LingBot-30B Loader",
    "OrbitX2VLingBotSampler": "OrbitX2V LingBot-30B Sampler",
    "OrbitX2VMagi2Planner": "OrbitX2V MAGI-2 114B Planner (CPU)",
    "OrbitX2VHardwareProbe": "OrbitX2V Hardware Probe",
}
