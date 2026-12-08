"""Stage-isolated diffusion runner for OrbitX2V (Text Encode -> DiT Denoise -> VAE Decode)."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Optional

import torch


def _release_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class StageIsolatedPipeline:
    """Strictly isolates Text Encode -> DiT Denoise -> VAE Decode GPU lifetimes.

    Prevents Qwen3-VL (~8.3 GiB) and AutoencoderKLWan from overlapping with the
    MoE Transformer during finite-VRAM inference.
    """

    def __init__(
        self,
        pipe: Any,
        *,
        device: torch.device | str = "cuda",
        enable_vae_tiling: bool = True,
        enable_vae_slicing: bool = True,
    ) -> None:
        self.pipe = pipe
        self.device = torch.device(device)
        self.enable_vae_tiling = enable_vae_tiling
        self.enable_vae_slicing = enable_vae_slicing

    @torch.no_grad()
    def encode_prompts(
        self,
        prompt: str,
        negative_prompt: str | None = None,
        *,
        keep_text_encoder_on_cpu: bool = True,
        free_text_encoder: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stage 1: Run text encoder on GPU, cache embeddings to CPU, and vacate GPU."""
        if negative_prompt is None:
            negative_prompt = str(getattr(self.pipe, "default_negative_prompt", ""))
            if not negative_prompt:
                try:
                    from lingbot_video.pipeline_lingbot_video import DEFAULT_NEGATIVE_PROMPT

                    negative_prompt = DEFAULT_NEGATIVE_PROMPT
                except ImportError:
                    negative_prompt = ""
        self.pipe.text_encoder.to(self.device)
        prompt_embeds, prompt_mask = self.pipe.encode_prompt(prompt, device=self.device)
        neg_embeds, neg_mask = self.pipe.encode_prompt(negative_prompt, device=self.device)
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

        prompt_embeds = prompt_embeds.detach().cpu()
        prompt_mask = prompt_mask.detach().cpu()
        neg_embeds = neg_embeds.detach().cpu()
        neg_mask = neg_mask.detach().cpu()

        if free_text_encoder:
            self.pipe.text_encoder = None
        elif keep_text_encoder_on_cpu:
            self.pipe.text_encoder.to("cpu")
        _release_cuda_cache()
        if free_text_encoder:
            from .pinned_memory import malloc_trim

            malloc_trim(0)
        return prompt_embeds, prompt_mask, neg_embeds, neg_mask

    @torch.no_grad()
    def decode_latents(
        self,
        latents: torch.Tensor,
        *,
        offload_vae_after: bool = True,
    ) -> Any:
        """Stage 3: Move VAE to GPU (with tiling/slicing), decode latents, and vacate GPU."""
        vae = self.pipe.vae
        if self.enable_vae_tiling and hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
        if self.enable_vae_slicing and hasattr(vae, "enable_slicing"):
            vae.enable_slicing()
        vae.to(self.device)
        frames = self.pipe._decode_latents(latents.to(self.device))
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        if offload_vae_after:
            vae.to("cpu")
            _release_cuda_cache()
        return frames


class MoEDenoiseRunner:
    """Executes Stage-2 denoising loop on an OrbitX2V-wrapped transformer."""

    def __init__(self, scheduler: Any) -> None:
        self.scheduler = scheduler

    @staticmethod
    @torch.no_grad()
    def _eval_cfg_pred(
        transformer: Any,
        latents: torch.Tensor,
        t: torch.Tensor,
        *,
        p_in: torch.Tensor,
        p_mask: torch.Tensor,
        n_in: torch.Tensor,
        n_mask: torch.Tensor,
        guidance_scale: float,
        batch_cfg: bool,
        device: torch.device,
    ) -> torch.Tensor:
        from lingbot_video.pipeline_lingbot_video import (
            _module_dtype,
            _transformer_autocast,
            _transformer_timestep,
        )

        t_dtype = _module_dtype(transformer)
        do_cfg = guidance_scale > 1.0
        p_t = p_in.to(dtype=t_dtype)
        n_t = n_in.to(dtype=t_dtype)
        t_batch = _transformer_timestep(t, t_dtype).expand(1).to(device)
        if do_cfg and batch_cfg:
            from lingbot_video.pipeline_lingbot_video import batch_cfg_prompt_inputs

            cfg_embeds, cfg_mask = batch_cfg_prompt_inputs(
                p_t, p_mask, n_t, n_mask, null_cond_clone_zero=False
            )
            cfg_lat = torch.cat([latents, latents], dim=0)
            cfg_t = torch.cat([t_batch, t_batch], dim=0)
            with _transformer_autocast(device, t_dtype):
                pred_b = transformer(
                    cfg_lat, cfg_t, cfg_embeds, encoder_attention_mask=cfg_mask, return_dict=False
                )[0].float()
            pred_c, pred_u = pred_b.chunk(2, dim=0)
            return pred_u + guidance_scale * (pred_c - pred_u)

        with _transformer_autocast(device, t_dtype):
            pred_c = transformer(
                latents, t_batch, p_t, encoder_attention_mask=p_mask, return_dict=False
            )[0].float()
        if do_cfg:
            with _transformer_autocast(device, t_dtype):
                pred_u = transformer(
                    latents, t_batch, n_t, encoder_attention_mask=n_mask, return_dict=False
                )[0].float()
            return pred_u + guidance_scale * (pred_c - pred_u)
        return pred_c

    @torch.no_grad()
    def run(
        self,
        *,
        moe_adapter: Any,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_mask: torch.Tensor,
        neg_embeds: torch.Tensor,
        neg_mask: torch.Tensor,
        num_inference_steps: int,
        guidance_scale: float,
        shift: float,
        generator: Optional[torch.Generator],
        batch_cfg: bool,
        device: torch.device,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        self.scheduler.set_timesteps(num_inference_steps, device=device, shift=shift)
        timesteps = self.scheduler.timesteps
        num_branches = 2 if (guidance_scale > 1.0 and not batch_cfg) else 1
        if hasattr(moe_adapter, "configure_step_cache"):
            moe_adapter.configure_step_cache(total_steps=len(timesteps), num_branches=num_branches)

        moe_adapter.activate_gpu()
        p_in = prompt_embeds.to(device=device)
        p_mask = prompt_mask.to(device=device)
        n_in = neg_embeds.to(device=device)
        n_mask = neg_mask.to(device=device)

        try:
            for t in timesteps:
                noise_pred = self._eval_cfg_pred(
                    moe_adapter.transformer,
                    latents,
                    t,
                    p_in=p_in,
                    p_mask=p_mask,
                    n_in=n_in,
                    n_mask=n_mask,
                    guidance_scale=guidance_scale,
                    batch_cfg=batch_cfg,
                    device=device,
                )
                latents = self.scheduler.step(
                    noise_pred, t, latents, return_dict=False, generator=generator
                )[0]
        finally:
            moe_adapter.deactivate_gpu(release_backbone=True, release_ring=True)

        return latents, {"moe_steps": len(timesteps)}


@dataclass(frozen=True)
class DraftGuidedRouterHint:
    """Routing and step-cache budget hint derived from 1.3B draft anchor agreement."""

    anchor_cos: float
    anchor_rel_err: float
    suggested_min_k: int
    suggested_max_k: int
    suggested_step_cache_thresh: float
    mode: str


def recommend_router_hint(
    anchor_cos: float,
    anchor_rel_err: float,
    *,
    base_min_k: int = 2,
    base_max_k: int = 8,
) -> DraftGuidedRouterHint:
    """Adapt MoE active-expert bounds & step-cache tolerance using draft anchor calibration."""
    lo = max(1, int(base_min_k))
    hi = max(lo, int(base_max_k))
    cos = float(anchor_cos)
    rel = float(anchor_rel_err)

    if cos >= 0.94 and rel <= 0.25:
        s_min = lo
        s_max = max(s_min, (lo + hi) // 2)
        cache_t = 0.08
        mode = "draft_tight"
    elif cos >= 0.85 and rel <= 0.45:
        s_min = lo
        s_max = hi
        cache_t = 0.05
        mode = "balanced"
    else:
        s_min = min(hi, max(lo + 2, (lo + hi + 1) // 2))
        s_max = hi
        cache_t = 0.0
        mode = "moe_conservative"

    return DraftGuidedRouterHint(
        anchor_cos=cos,
        anchor_rel_err=rel,
        suggested_min_k=s_min,
        suggested_max_k=s_max,
        suggested_step_cache_thresh=cache_t,
        mode=mode,
    )
