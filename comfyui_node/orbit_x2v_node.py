"""ComfyUI custom node adapter for OrbitX2V (LingBot-Video-MoE-30B-A3B <12G / <16G)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


class OrbitX2VLingBotGenerate:
    """Runs OrbitX2V Tiered-Streaming LingBot-Video-MoE-30B-A3B and returns IMAGE frames."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model_root": ("STRING", {"default": ""}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "vram_budget_gb": ("FLOAT", {"default": 16.0, "min": 8.0, "max": 48.0, "step": 0.5}),
                "width": ("INT", {"default": 832, "min": 256, "max": 1920, "step": 16}),
                "height": ("INT", {"default": 480, "min": 256, "max": 1088, "step": 16}),
                "num_frames": ("INT", {"default": 25, "min": 5, "max": 121, "step": 4}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 50}),
                "step_cache_thresh": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 0.30, "step": 0.01}),
                "seed": ("INT", {"default": 4201, "min": 0, "max": 2**31 - 1}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"
    CATEGORY = "OrbitX2V"

    def generate(
        self,
        model_root: str,
        prompt: str,
        vram_budget_gb: float,
        width: int,
        height: int,
        num_frames: int,
        steps: int,
        step_cache_thresh: float,
        seed: int,
    ):
        os.environ.setdefault("LINGBOT_MOE_REORDER_BACKEND", "triton_pack")
        os.environ.setdefault("LINGBOT_MOE_RESTORE_BACKEND", "triton")
        root_str = str(Path(model_root).resolve())
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

        import lingbot_sdnq_runtime
        from lingbot_video.pipeline_lingbot_video import DEFAULT_NEGATIVE_PROMPT, LingBotVideoPipeline

        from orbit_x2v.adapters.lingbot import LingBotMoEAdapter
        from orbit_x2v.scheduler import MoEDenoiseRunner, StageIsolatedPipeline

        with lingbot_sdnq_runtime._patch_qwen_loader():
            pipe = LingBotVideoPipeline.from_pretrained(
                root_str,
                transformer=None,
                trust_remote_code=True,
                torch_dtype={"default": torch.bfloat16, "text_encoder": torch.bfloat16, "vae": torch.float32},
            )
        stage_pipe = StageIsolatedPipeline(pipe, device="cuda", enable_vae_tiling=True, enable_vae_slicing=True)
        latent_t = (num_frames - 1) // 4 + 1
        expected_tokens = latent_t * (height // 16) * (width // 16) + 256
        adapter = LingBotMoEAdapter.from_pretrained(
            root_str,
            vram_budget_gb=float(vram_budget_gb),
            dequant_chunk_experts=64,
            ring_layers=2,
            expected_num_tokens=expected_tokens,
            defer_gpu_alloc=True,
            step_cache_thresh=float(step_cache_thresh),
            pin_layer0_full=True,
            kernel_mode="fused_w4a16",
            device="cuda",
        )
        try:
            p_emb, p_mask, n_emb, n_mask = stage_pipe.encode_prompts(
                prompt, DEFAULT_NEGATIVE_PROMPT, keep_text_encoder_on_cpu=True
            )
            gen = torch.Generator(device="cuda").manual_seed(int(seed))
            latents = torch.randn((1, 16, latent_t, height // 8, width // 8), generator=gen, device="cuda", dtype=torch.float32)
            runner = MoEDenoiseRunner(pipe.scheduler)
            latents, _ = runner.run(
                moe_adapter=adapter,
                latents=latents,
                prompt_embeds=p_emb,
                prompt_mask=p_mask,
                neg_embeds=n_emb,
                neg_mask=n_mask,
                num_inference_steps=int(steps),
                guidance_scale=3.0,
                shift=3.0,
                generator=gen,
                batch_cfg=False,
                device=torch.device("cuda"),
            )
            frames = stage_pipe.decode_latents(latents, offload_vae_after=True)
            arr = np.asarray(frames, dtype=np.float32)
            if arr.ndim == 5 and arr.shape[0] == 1:
                arr = arr[0]
            return (torch.from_numpy(np.clip(arr, 0.0, 1.0)),)
        finally:
            adapter.close()


NODE_CLASS_MAPPINGS = {
    "OrbitX2VLingBotGenerate": OrbitX2VLingBotGenerate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OrbitX2VLingBotGenerate": "OrbitX2V LingBot Generate (<12G / <16G)",
}
