"""Unified multi-family headless runners bridged over explicit ComfyUI execution.

Lives strictly inside ``orbit_x2v/comfy_bridge/`` so ``core/``, ``worker/``, and ``tui/``
remain 100% ComfyUI-free.
"""

from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager
import gc
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np
from PIL import Image

StepCallback = Callable[[int, Any, Any, int], None]
StageCallback = Callable[[str, dict[str, Any]], None]

_LTX25_DISTILLED_8_SIGMAS = (1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0)


def _infer_models_dir(spec: Any) -> Path:
    explicit = spec.model.get("models_dir")
    if explicit:
        return Path(str(explicit)).expanduser().resolve()
    ckpt = Path(str(spec.model["checkpoint"])).expanduser().resolve()
    # Handle <models_dir>/diffusion_models/<ckpt> or <models_dir>/patch055/<ckpt>
    parent = ckpt.parent
    if parent.name in ("diffusion_models", "diffusion_models_pruned", "patch055", "checkpoints"):
        return parent.parent
    return parent


def _bootstrap_comfy(comfyui_root: str, models_dir: Path) -> None:
    cr = str(Path(comfyui_root).expanduser().resolve())
    if cr not in sys.path:
        sys.path.insert(0, cr)
    import folder_paths

    pairs = {
        "diffusion_models": [models_dir / "diffusion_models", models_dir / "diffusion_models_pruned", models_dir / "patch055"],
        "text_encoders": [models_dir / "text_encoders", models_dir / "Qwen3-VL-8B-Instruct"],
        "vae": [models_dir / "vae", models_dir / "regen_2k" / "vae_fast"],
        # LTXVAudioVAELoader resolves audio VAE files under "checkpoints".
        "checkpoints": [models_dir / "vae", models_dir / "checkpoints"],
        "loras": [models_dir / "loras"],
        "latent_upscale_models": [models_dir / "regen_2k" / "latent_upsampler", models_dir / "latent_upscale_models"],
    }
    for cat, dirs in pairs.items():
        for d in dirs:
            if d.exists():
                folder_paths.add_model_folder_path(cat, str(d))


def _find_asset(
    models_dir: Path,
    explicit: str | None,
    patterns: tuple[str, ...],
    subdirs: tuple[str, ...],
) -> Path:
    if explicit:
        p = Path(str(explicit)).expanduser()
        if p.is_absolute() and p.is_file():
            return p.resolve()
        for sub in subdirs:
            cand = models_dir / sub / p.name if sub else models_dir / p.name
            if cand.is_file():
                return cand.resolve()
        raise FileNotFoundError(f"Asset {explicit!r} not found under {models_dir} ({subdirs})")
    for sub in subdirs:
        base = models_dir / sub if sub else models_dir
        if not base.is_dir():
            continue
        for pat in patterns:
            matches = sorted(m for m in base.glob(pat) if m.is_file())
            if matches:
                return matches[0].resolve()
    raise FileNotFoundError(f"No asset matching {patterns} found under {models_dir} ({subdirs})")


def _load_image_bhwc(path: str | Path) -> Any:
    import torch

    with Image.open(Path(path).expanduser()) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _frames_to_u8(vid_tensor: Any) -> np.ndarray:
    """Convert a ``[T,H,W,C]`` or ``[1,T,H,W,C]`` float tensor to uint8 frame-by-frame to curb peak RAM."""
    import torch

    t = vid_tensor.detach()
    if t.ndim == 5:
        t = t[0]
    n_frames = int(t.shape[0])
    h = int(t.shape[1])
    w = int(t.shape[2])
    out = np.empty((n_frames, h, w, 3), dtype=np.uint8)
    for i in range(n_frames):
        frame = t[i, ..., :3].to(device="cpu", dtype=torch.float32)
        out[i] = (torch.clamp(frame, 0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()
    return out


def _mux_tensor_video_only_mp4(vid_tensor: Any, out_mp4: Path, *, fps: int = 24, preset: str = "medium") -> None:
    """Stream video frames directly into ffmpeg stdin to avoid multi-GiB CPU float32/uint8 copies."""
    import torch

    t = vid_tensor.detach()
    if t.ndim == 5:
        t = t[0]
    n_frames = int(t.shape[0])
    h = int(t.shape[1])
    w = int(t.shape[2])
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
        "-c:v", "libx264", "-crf", "16", "-preset", str(preset), "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(n_frames):
            frame = t[i, ..., :3].to(device="cpu", dtype=torch.float32)
            u8 = (torch.clamp(frame, 0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()
            proc.stdin.write(u8.tobytes())
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg mux failed with exit code {ret}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if not proc.stdin.closed:
            proc.stdin.close()


def _mux_video_only_mp4(frames_u8: np.ndarray, out_mp4: Path, *, fps: int = 24, preset: str = "medium") -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    n_frames, h, w, _ = frames_u8.shape
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
        "-c:v", "libx264", "-crf", "16", "-preset", str(preset), "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(n_frames):
            proc.stdin.write(frames_u8[i].tobytes())
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg mux failed with exit code {ret}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if not proc.stdin.closed:
            proc.stdin.close()


def _emit_stage(stage_callback: StageCallback | None, name: str, **info: Any) -> None:
    if stage_callback is not None:
        try:
            stage_callback(name, info)
        except Exception:
            pass


def _cleanup_cuda(mps: list[Any] | None = None) -> None:
    import torch
    import comfy.model_management as mm

    for mp in mps or ():
        try:
            if hasattr(mp, "detach"):
                mp.detach(unpatch_all=True)
        except Exception:
            pass
    try:
        mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception:
        pass
    gc.collect()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def _cleanup_on_error():
    """Ensure ComfyUI/CUDA cache is released if a headless family runner exits via error or cancel."""
    try:
        yield
    except BaseException:
        _cleanup_cuda()
        raise


def _sample_with_callback(
    model_patcher: Any,
    positive: Any,
    negative: Any,
    latent: dict[str, Any],
    *,
    steps: int,
    seed: int,
    sigmas: Any = None,
    cfg: float = 1.0,
    sampler_name: str = "euler",
    scheduler_name: str = "simple",
    add_noise: bool = True,
    step_callback: StepCallback | None = None,
    step_offset: int = 0,
    total_steps_override: int | None = None,
) -> dict[str, Any]:
    import comfy.model_management
    import comfy.sample
    import comfy.utils
    import latent_preview
    from comfy_extras.nodes_custom_sampler import (
        BasicGuider,
        BasicScheduler,
        CFGGuider,
        DisableNoise,
        KSamplerSelect,
        RandomNoise,
    )

    if sigmas is None:
        sigmas = BasicScheduler.execute(model_patcher, scheduler_name, int(steps), 1.0)[0]
    sampler = KSamplerSelect.execute(sampler_name)[0]
    noise = RandomNoise.execute(int(seed))[0] if add_noise else DisableNoise.execute()[0]
    if float(cfg) > 1.0 and negative is not None:
        guider = CFGGuider.execute(model_patcher, positive, negative, float(cfg))[0]
    else:
        guider = BasicGuider.execute(model_patcher, positive)[0]

    latent_d = latent.copy()
    latent_samples = comfy.sample.fix_empty_latent_channels(
        guider.model_patcher,
        latent_d["samples"],
        latent_d.get("downscale_ratio_spacial", None),
        latent_d.get("downscale_ratio_temporal", None),
    )
    latent_d["samples"] = latent_samples
    noise_mask = latent_d.get("noise_mask", None)
    x0_output: dict[str, Any] = {}
    n_tot = int(sigmas.shape[-1] - 1)
    base_cb = latent_preview.prepare_callback(guider.model_patcher, n_tot, x0_output)

    def _wrapped_cb(step: int, x0: Any, x: Any, total_steps: int) -> None:
        base_cb(step, x0, x, total_steps)
        if step_callback is not None:
            try:
                step_callback(int(step_offset) + int(step), x0, x, int(total_steps_override or total_steps))
            except InterruptedError:
                raise
            except Exception:
                pass

    samples = guider.sample(
        noise.generate_noise(latent_d),
        latent_samples,
        sampler,
        sigmas,
        denoise_mask=noise_mask,
        callback=_wrapped_cb,
        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED,
        seed=noise.seed,
    )
    samples = samples.to(comfy.model_management.intermediate_device())
    out = latent_d.copy()
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = samples
    return out


def _open_dit_for_sampling(
    ckpt_path: Path,
    *,
    vram_budget_gb: float,
    keep_gpu_blocks: int | str | None,
    sage_fp8: bool,
    step_cache_thresh: float,
    width: int,
    height: int,
    length: int,
    steps: int,
    parallel_workers: int = 4,
) -> tuple[Any, ExitStack, Any, Any]:
    import torch
    from ..dense.fast_attention import install_dense_sage_fp8
    from ..dense.loader import load_pruned_diffusion_model
    from ..dense.runner import _sampling_streamer, resolve_keep_gpu_blocks
    from ..dense.step_cache import install_dense_step_cache
    from ..uma import resolve_runtime_policy

    mp = load_pruned_diffusion_model(str(ckpt_path), disable_dynamic=True, parallel_workers=parallel_workers)
    dm = getattr(mp, "model", None)
    blocks = getattr(dm, "blocks", None) or getattr(dm, "transformer_blocks", None) or ()
    n_blocks = len(blocks) if hasattr(blocks, "__len__") else 0
    policy = resolve_runtime_policy(0) if torch.cuda.is_available() else resolve_runtime_policy(0, override_paradigm="discrete_offload")
    unet_gib = ckpt_path.stat().st_size / (1024.0**3) if ckpt_path.exists() else None
    eff_budget = float(vram_budget_gb)
    if torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info(0)
            eff_budget = min(eff_budget, float(free_b) / (1024.0**3) + 0.5)
        except Exception:
            pass
    with ExitStack() as leases:
        if n_blocks > 0 and policy.offload:
            keep = resolve_keep_gpu_blocks(
                eff_budget,
                n_blocks,
                keep_gpu_blocks,
                runtime_paradigm=policy.paradigm,
                unet_size_gib=unet_gib,
                width=int(width),
                height=int(height),
                length=int(length),
                chunked_mlp=False,
            )
            if keep < n_blocks and not getattr(mp, "is_dynamic", lambda: False)():
                leases.enter_context(_sampling_streamer(mp, dm, keep, torch.device("cuda:0")))

        sage_h = None
        cache_h = None
        if sage_fp8:
            try:
                sage_h = install_dense_sage_fp8(mp)
                leases.callback(sage_h.uninstall)
            except Exception:
                sage_h = None
        if float(step_cache_thresh) > 0.0:
            try:
                cache_h = install_dense_step_cache(
                    mp,
                    thresh=float(step_cache_thresh),
                    total_steps=int(steps),
                    auto_distilled_guard=True,
                )
                leases.callback(cache_h.uninstall)
            except Exception:
                cache_h = None
        return mp, leases.pop_all(), sage_h, cache_h


def _emit_headless_perf_line(
    *,
    family: str,
    variant: str,
    sage_fp8: bool,
    step_cache_thresh: float,
    fast_vae: bool,
    peak_vram_gib: float | None,
    enc_s: float | None,
    den_s: float | None,
    dec_s: float | None,
    total_s: float | None,
    fallback: str = "none",
) -> str:
    """Emit one non-silent ``[orbit:perf]`` summary line for headless generation."""
    from ..perf_telemetry import emit_perf_line

    fast_path = bool(sage_fp8 or step_cache_thresh > 0.0 or fast_vae)
    if fast_path:
        parts = []
        if sage_fp8:
            parts.append("sage_fp8")
        if step_cache_thresh > 0.0:
            parts.append("step_cache")
        if fast_vae:
            parts.append("fast_vae")
        backend = "+".join(parts)
        fb = fallback or "none"
    else:
        backend = "dense_sdpa"
        fb = fallback if fallback and fallback != "none" else "baseline_dense"

    return emit_perf_line(
        "headless_run",
        fast_path=fast_path,
        backend=backend,
        fallback=fb,
        family=family,
        variant=variant,
        sage_fp8=sage_fp8,
        step_cache=step_cache_thresh,
        fast_vae=fast_vae,
        peak_vram_gib=peak_vram_gib,
        enc_s=enc_s,
        den_s=den_s,
        dec_s=dec_s,
        total_s=total_s,
    )


def run_h3_family(
    spec: Any,
    job_dir: Path,
    out_mp4: Path,
    *,
    comfyui_dir: str,
    step_callback: StepCallback | None = None,
    stage_callback: StageCallback | None = None,
) -> dict[str, Any]:
    """Run MiniMax-H3 base and derivatives (TriPrism/FastH3, Ref2VA, pi-H3, Regen2K, FastVAE)."""
    from .legacy import create_h3_runner_v07

    models_dir = _infer_models_dir(spec)
    ckpt_p = Path(str(spec.model["checkpoint"])).expanduser().resolve()
    name_low = ckpt_p.name.lower()
    steps = int(spec.sampling.get("steps", 20))
    task = str(spec.model.get("task", "fl2va")).strip().lower()
    first_frame = spec.input.get("first_frame")
    ref_images = list(spec.input.get("ref_images") or ())
    if ("ref2va" in name_low or ref_images) and not ref_images and first_frame:
        ref_images = [first_frame]
        task = "ref2va"
    elif task == "t2v":
        task = "t2va"
    elif task == "i2v":
        task = "fl2va"

    custom_sigmas = spec.sampling.get("custom_sigmas")
    variant = "base"
    step_cache_thresh = float(spec.execution.get("step_cache_thresh", 0.0))
    if any(k in name_low for k in ("triprism", "fasth3", "fast_h3")) and custom_sigmas is None:
        from ..dense.fasth3 import build_fasth3_sigmas

        vid_sig, _ = build_fasth3_sigmas(
            None,
            variant="preview_4step" if steps <= 4 else "omni_8step",
            steps=steps,
        )
        custom_sigmas = [float(x) for x in vid_sig.tolist()]
        variant = "triprism" if "triprism" in name_low else "fasth3"
        step_cache_thresh = 0.0  # distilled short-step protection
    elif "ref2va" in name_low:
        variant = "ref2va"
    elif "regen" in name_low:
        variant = "regen2k"

    runner = create_h3_runner_v07(
        comfyui_root=str(comfyui_dir),
        models_dir=str(models_dir),
        vram_budget_gb=float(spec.execution.get("vram_budget_gb", 24.0)),
        resident=bool(spec.execution.get("resident", False)),
        text_encoder_mode=str(spec.model.get("text_encoder_mode", "fidelity_32b")),
        preserve_fidelity=bool(spec.model.get("preserve_fidelity", True)),
    )
    raw_video_vae = str(spec.model.get("video_vae") or "minimax_h3_video_vae_fp16.safetensors")
    fast_video_vae_path = spec.model.get("fast_video_vae_path")
    encode_video_vae_name = raw_video_vae
    if not fast_video_vae_path and spec.model.get("video_vae"):
        v_low = Path(raw_video_vae).name.lower()
        fast_cand = models_dir / "regen_2k" / "vae_fast" / Path(raw_video_vae).name
        std_cand = models_dir / "vae" / Path(raw_video_vae).name
        if "fast_h3_vae" in v_low or "noncausal" in v_low or (fast_cand.is_file() and not std_cand.is_file()):
            fast_video_vae_path = str(fast_cand if fast_cand.is_file() else raw_video_vae)
            encode_video_vae_name = "minimax_h3_video_vae_fp16.safetensors"

    gen_kwargs: dict[str, Any] = dict(
        unet_path=str(ckpt_p),
        prompt=str(spec.input.get("prompt", "")),
        output_mp4=str(out_mp4),
        first_frame=first_frame,
        task=task,
        width=int(spec.sampling.get("width", 832)),
        height=int(spec.sampling.get("height", 480)),
        length=int(spec.sampling.get("frames", 56)),
        steps=steps,
        seed=int(spec.input.get("seed", 42)),
        clip_name=str(spec.model.get("clip_name", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")),
        video_vae_name=encode_video_vae_name,
        audio_vae_name=str(spec.model.get("audio_vae", "minimax_h3_audio_vae_fp32.safetensors")),
        keep_gpu_blocks=spec.execution.get("keep_gpu_blocks", -1),
        sage_fp8_attention=bool(spec.execution.get("sage_fp8_attention", False)),
        step_cache_thresh=step_cache_thresh,
    )
    if ref_images:
        gen_kwargs["ref_images"] = ref_images
    if custom_sigmas is not None:
        gen_kwargs["custom_sigmas"] = custom_sigmas
    if spec.model.get("pi_h3_adapter"):
        gen_kwargs["pi_h3_adapter"] = spec.model["pi_h3_adapter"]
    if fast_video_vae_path:
        gen_kwargs["fast_video_vae_path"] = str(fast_video_vae_path)
    if step_callback is not None:
        gen_kwargs["step_callback"] = step_callback
    if stage_callback is not None:
        gen_kwargs["stage_callback"] = stage_callback
    res = runner.generate(**gen_kwargs)

    peak_alloc_mb = getattr(res, "torch_peak_allocated_mb", None)
    peak_resv_mb = getattr(res, "torch_peak_reserved_mb", None)
    total_s = getattr(res, "total_seconds", None)
    peak_vram_gib = round(float(peak_alloc_mb) / 1024.0, 3) if peak_alloc_mb is not None else None
    sage_eff = bool(getattr(res, "sage_fp8", gen_kwargs["sage_fp8_attention"]))
    enc_s = getattr(res, "stage1_encode_s", None)
    den_s = getattr(res, "stage2_denoise_s", None)
    dec_s = getattr(res, "stage3_decode_s", None)
    perf_line = _emit_headless_perf_line(
        family="minimini-h3",
        variant=variant,
        sage_fp8=sage_eff,
        step_cache_thresh=step_cache_thresh,
        fast_vae=bool(fast_video_vae_path),
        peak_vram_gib=peak_vram_gib,
        enc_s=enc_s,
        den_s=den_s,
        dec_s=dec_s,
        total_s=round(float(total_s), 3) if total_s is not None else None,
        fallback="distilled_protected" if variant in ("triprism", "fasth3") and not sage_eff and not fast_video_vae_path else "none",
    )
    return {
        "output_mp4": str(out_mp4),
        "family": "minimini-h3",
        "variant": variant,
        "peak_vram_gb": peak_vram_gib,
        "total_time_s": round(float(total_s), 3) if total_s is not None else None,
        "torch_peak_allocated_mb": round(float(peak_alloc_mb), 2) if peak_alloc_mb is not None else None,
        "torch_peak_reserved_mb": round(float(peak_resv_mb), 2) if peak_resv_mb is not None else None,
        "stage1_encode_s": enc_s,
        "stage2_denoise_s": den_s,
        "stage3_decode_s": dec_s,
        "cache_skipped_steps": getattr(res, "cache_skipped_steps", None),
        "cache_total_steps": getattr(res, "cache_total_steps", None),
        "sage_fp8": getattr(res, "sage_fp8", None),
        "perf_line": perf_line,
    }


def run_ltx25_family(
    spec: Any,
    job_dir: Path,
    out_mp4: Path,
    *,
    comfyui_dir: str,
    step_callback: StepCallback | None = None,
    stage_callback: StageCallback | None = None,
) -> dict[str, Any]:
    """Run LTX-2.5 22B audio-video generation via explicit ComfyUI bridge."""
    del job_dir
    import torch

    models_dir = _infer_models_dir(spec)
    _bootstrap_comfy(comfyui_dir, models_dir)
    import nodes as comfy_nodes
    from comfy_extras.nodes_lt import (
        EmptyLTXVLatentVideo,
        LTXVConcatAVLatent,
        LTXVConditioning,
        LTXVImgToVideoInplace,
        LTXVSeparateAVLatent,
    )
    from comfy_extras.nodes_lt_audio import LTXVAudioVAEDecode, LTXVAudioVAELoader, LTXVEmptyLatentAudio
    from ..dense.runner import _mux_mp4

    ckpt_p = Path(str(spec.model["checkpoint"])).expanduser().resolve()
    clip_p = _find_asset(models_dir, spec.model.get("clip_name"), ("*gemma*ltx*.safetensors", "*ltx*.safetensors"), ("text_encoders",))
    vvae_p = _find_asset(models_dir, spec.model.get("video_vae"), ("*ltx*video*vae*.safetensors",), ("vae",))
    avae_p = _find_asset(models_dir, spec.model.get("audio_vae"), ("*ltx*audio*vae*.safetensors",), ("vae", "checkpoints"))

    width = int(spec.sampling.get("width", 768))
    height = int(spec.sampling.get("height", 448))
    length = int(spec.sampling.get("frames", 65))
    steps = int(spec.sampling.get("steps", 8))
    seed = int(spec.input.get("seed", 42))
    prompt = str(spec.input.get("prompt", ""))
    first_frame = spec.input.get("first_frame")
    budget_gb = float(spec.execution.get("vram_budget_gb", 24.0))
    sage_fp8 = bool(spec.execution.get("sage_fp8_attention", False))

    t0 = time.perf_counter()
    with torch.no_grad(), _cleanup_on_error():
        # Stage 1: encode
        t1 = time.perf_counter()
        _emit_stage(stage_callback, "encode", family="ltx25", width=width, height=height, frames=length)
        torch.cuda.reset_peak_memory_stats(0) if torch.cuda.is_available() else None
        clip = comfy_nodes.CLIPLoader().load_clip(clip_p.name, type="ltxv")[0]
        pos_raw = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
        neg_raw = clip.encode_from_tokens_scheduled(clip.tokenize(""))
        pos, neg = LTXVConditioning.execute(pos_raw, neg_raw, frame_rate=24.0)
        del clip
        _cleanup_cuda()

        vvae = comfy_nodes.VAELoader().load_vae(vvae_p.name)[0]
        avae = LTXVAudioVAELoader.execute(avae_p.name)[0]
        vid_lat = EmptyLTXVLatentVideo.execute(width=width, height=height, length=length, batch_size=1)[0]
        if first_frame:
            img_t = _load_image_bhwc(first_frame)
            vid_lat = LTXVImgToVideoInplace.execute(vae=vvae, image=img_t, latent=vid_lat, strength=1.0)[0]
        aud_lat = LTXVEmptyLatentAudio.execute(frames_number=length, frame_rate=24, batch_size=1, audio_vae=avae)[0]
        av_lat = LTXVConcatAVLatent.execute(video_latent=vid_lat, audio_latent=aud_lat)[0]
        s1_alloc = torch.cuda.max_memory_allocated(0) / (1024**2) if torch.cuda.is_available() else 0.0
        s1_res = torch.cuda.max_memory_reserved(0) / (1024**2) if torch.cuda.is_available() else 0.0
        del vvae, avae
        _cleanup_cuda()
        s1_time = time.perf_counter() - t1

        # Stage 2: denoise
        t2 = time.perf_counter()
        _emit_stage(stage_callback, "denoise", family="ltx25", steps=steps, width=width, height=height, frames=length)
        torch.cuda.reset_peak_memory_stats(0) if torch.cuda.is_available() else None
        mp, leases, sage_h, _ = _open_dit_for_sampling(
            ckpt_p,
            vram_budget_gb=budget_gb,
            keep_gpu_blocks=spec.execution.get("keep_gpu_blocks", -1),
            sage_fp8=sage_fp8,
            step_cache_thresh=0.0 if "distilled" in ckpt_p.name.lower() else float(spec.execution.get("step_cache_thresh", 0.0)),
            width=width,
            height=height,
            length=length,
            steps=steps,
        )
        sigmas = None
        if "distilled" in ckpt_p.name.lower() and steps == 8:
            sigmas = torch.tensor(_LTX25_DISTILLED_8_SIGMAS, dtype=torch.float32)
        try:
            out_lat = _sample_with_callback(
                mp, pos, neg, av_lat, steps=steps, seed=seed, sigmas=sigmas, cfg=1.0, step_callback=step_callback
            )
            vid_out_lat, aud_out_lat = LTXVSeparateAVLatent.execute(av_latent=out_lat)
            vid_cpu = {"samples": vid_out_lat["samples"].detach().cpu()}
            aud_cpu = {"samples": aud_out_lat["samples"].detach().cpu()}
        finally:
            leases.close()
        s2_alloc = torch.cuda.max_memory_allocated(0) / (1024**2) if torch.cuda.is_available() else 0.0
        s2_res = torch.cuda.max_memory_reserved(0) / (1024**2) if torch.cuda.is_available() else 0.0
        _cleanup_cuda([mp])
        del mp, sage_h, out_lat, vid_out_lat, aud_out_lat
        s2_time = time.perf_counter() - t2

        # Stage 3: decode video + audio
        t3 = time.perf_counter()
        _emit_stage(stage_callback, "decode", family="ltx25")
        torch.cuda.reset_peak_memory_stats(0) if torch.cuda.is_available() else None
        vvae = comfy_nodes.VAELoader().load_vae(vvae_p.name)[0]
        vid_dec = comfy_nodes.VAEDecode().decode(vvae, vid_cpu)[0]
        frames_u8 = _frames_to_u8(vid_dec)
        del vvae, vid_dec
        _cleanup_cuda()

        avae = LTXVAudioVAELoader.execute(avae_p.name)[0]
        aud_dec = LTXVAudioVAEDecode.execute(samples=aud_cpu, audio_vae=avae)[0]
        waveform = aud_dec["waveform"][0].detach().float().cpu().numpy()
        sr = int(aud_dec["sample_rate"])
        s3_alloc = torch.cuda.max_memory_allocated(0) / (1024**2) if torch.cuda.is_available() else 0.0
        s3_res = torch.cuda.max_memory_reserved(0) / (1024**2) if torch.cuda.is_available() else 0.0
        del avae, aud_dec
        _cleanup_cuda()
        _mux_mp4(frames_u8, waveform, sr, out_mp4, fps=24, preset="medium")
        s3_time = time.perf_counter() - t3

    peak_alloc = max(s1_alloc, s2_alloc, s3_alloc)
    peak_res = max(s1_res, s2_res, s3_res)
    total_s = time.perf_counter() - t0
    ltx_variant = "22b_distilled" if "distilled" in ckpt_p.name.lower() else "22b"
    ltx_sc = 0.0 if "distilled" in ckpt_p.name.lower() else float(spec.execution.get("step_cache_thresh", 0.0))
    ltx_peak_gib = round(peak_alloc / 1024.0, 3)
    perf_line = _emit_headless_perf_line(
        family="ltx25",
        variant=ltx_variant,
        sage_fp8=sage_fp8,
        step_cache_thresh=ltx_sc,
        fast_vae=False,
        peak_vram_gib=ltx_peak_gib,
        enc_s=round(s1_time, 2),
        den_s=round(s2_time, 2),
        dec_s=round(s3_time, 2),
        total_s=round(total_s, 3),
        fallback="distilled_protected" if "distilled" in ckpt_p.name.lower() and not sage_fp8 else "none",
    )
    _emit_stage(stage_callback, "complete", output_mp4=str(out_mp4), total_seconds=round(total_s, 2))
    return {
        "output_mp4": str(out_mp4),
        "family": "ltx25",
        "variant": ltx_variant,
        "peak_vram_gb": ltx_peak_gib,
        "total_time_s": round(total_s, 3),
        "torch_peak_allocated_mb": round(peak_alloc, 2),
        "torch_peak_reserved_mb": round(peak_res, 2),
        "stage1_encode_s": round(s1_time, 2),
        "stage2_denoise_s": round(s2_time, 2),
        "stage3_decode_s": round(s3_time, 2),
        "sage_fp8": sage_fp8,
        "perf_line": perf_line,
    }


def run_hunyuan15_family(
    spec: Any,
    job_dir: Path,
    out_mp4: Path,
    *,
    comfyui_dir: str,
    step_callback: StepCallback | None = None,
    stage_callback: StageCallback | None = None,
) -> dict[str, Any]:
    """Run HunyuanVideo 1.5 generation via explicit ComfyUI bridge."""
    del job_dir
    import torch

    models_dir = _infer_models_dir(spec)
    _bootstrap_comfy(comfyui_dir, models_dir)
    import nodes as comfy_nodes
    from comfy_extras.nodes_hunyuan import EmptyHunyuanVideo15Latent

    ckpt_p = Path(str(spec.model["checkpoint"])).expanduser().resolve()
    qwen_p = _find_asset(models_dir, spec.model.get("clip_name"), ("*qwen_2.5_vl*.safetensors", "*qwen2.5*.safetensors"), ("text_encoders",))
    byt5_p = _find_asset(models_dir, spec.model.get("clip2_name"), ("*byt5*.safetensors",), ("text_encoders",))
    vae_p = _find_asset(models_dir, spec.model.get("video_vae"), ("*hunyuanvideo15*vae*.safetensors", "*hy15*vae*.safetensors"), ("vae",))

    width = int(spec.sampling.get("width", 832))
    height = int(spec.sampling.get("height", 480))
    length = int(spec.sampling.get("frames", 49))
    steps = int(spec.sampling.get("steps", 8))
    seed = int(spec.input.get("seed", 42))
    prompt = str(spec.input.get("prompt", ""))
    budget_gb = float(spec.execution.get("vram_budget_gb", 24.0))
    sage_fp8 = bool(spec.execution.get("sage_fp8_attention", False))

    t0 = time.perf_counter()
    with torch.no_grad(), _cleanup_on_error():
        t1 = time.perf_counter()
        _emit_stage(stage_callback, "encode", family="hunyuan15", width=width, height=height, frames=length)
        torch.cuda.reset_peak_memory_stats(0) if torch.cuda.is_available() else None
        clip = comfy_nodes.DualCLIPLoader().load_clip(qwen_p.name, byt5_p.name, type="hunyuan_video_15")[0]
        pos = comfy_nodes.CLIPTextEncode().encode(clip=clip, text=prompt)[0]
        neg = comfy_nodes.CLIPTextEncode().encode(clip=clip, text="")[0]
        del clip
        lat = EmptyHunyuanVideo15Latent.execute(width=width, height=height, length=length, batch_size=1)[0]
        s1_alloc = torch.cuda.max_memory_allocated(0) / (1024**2) if torch.cuda.is_available() else 0.0
        s1_res = torch.cuda.max_memory_reserved(0) / (1024**2) if torch.cuda.is_available() else 0.0
        _cleanup_cuda()
        s1_time = time.perf_counter() - t1

        t2 = time.perf_counter()
        _emit_stage(stage_callback, "denoise", family="hunyuan15", steps=steps, width=width, height=height, frames=length)
        torch.cuda.reset_peak_memory_stats(0) if torch.cuda.is_available() else None
        mp, leases, sage_h, _ = _open_dit_for_sampling(
            ckpt_p,
            vram_budget_gb=budget_gb,
            keep_gpu_blocks=spec.execution.get("keep_gpu_blocks", -1),
            sage_fp8=sage_fp8,
            step_cache_thresh=float(spec.execution.get("step_cache_thresh", 0.0)),
            width=width,
            height=height,
            length=length,
            steps=steps,
        )
        cfg = 1.0 if "distilled" in ckpt_p.name.lower() else float(spec.sampling.get("cfg", 3.5))
        try:
            out_lat = _sample_with_callback(
                mp, pos, neg, lat, steps=steps, seed=seed, cfg=cfg, step_callback=step_callback
            )
            lat_cpu = {"samples": out_lat["samples"].detach().cpu()}
        finally:
            leases.close()
        s2_alloc = torch.cuda.max_memory_allocated(0) / (1024**2) if torch.cuda.is_available() else 0.0
        s2_res = torch.cuda.max_memory_reserved(0) / (1024**2) if torch.cuda.is_available() else 0.0
        _cleanup_cuda([mp])
        del mp, sage_h, out_lat
        s2_time = time.perf_counter() - t2

        t3 = time.perf_counter()
        _emit_stage(stage_callback, "decode", family="hunyuan15")
        torch.cuda.reset_peak_memory_stats(0) if torch.cuda.is_available() else None
        vae = comfy_nodes.VAELoader().load_vae(vae_p.name)[0]
        vid_dec = comfy_nodes.VAEDecode().decode(vae, lat_cpu)[0]
        s3_alloc = torch.cuda.max_memory_allocated(0) / (1024**2) if torch.cuda.is_available() else 0.0
        s3_res = torch.cuda.max_memory_reserved(0) / (1024**2) if torch.cuda.is_available() else 0.0
        del vae
        _cleanup_cuda()
        _mux_tensor_video_only_mp4(vid_dec, out_mp4, fps=24)
        del vid_dec
        s3_time = time.perf_counter() - t3

    peak_alloc = max(s1_alloc, s2_alloc, s3_alloc)
    peak_res = max(s1_res, s2_res, s3_res)
    total_s = time.perf_counter() - t0
    hy_variant = "480p_distilled" if "distilled" in ckpt_p.name.lower() else "480p"
    hy_sc = float(spec.execution.get("step_cache_thresh", 0.0))
    hy_peak_gib = round(peak_alloc / 1024.0, 3)
    perf_line = _emit_headless_perf_line(
        family="hunyuan15",
        variant=hy_variant,
        sage_fp8=sage_fp8,
        step_cache_thresh=hy_sc,
        fast_vae=False,
        peak_vram_gib=hy_peak_gib,
        enc_s=round(s1_time, 2),
        den_s=round(s2_time, 2),
        dec_s=round(s3_time, 2),
        total_s=round(total_s, 3),
    )
    _emit_stage(stage_callback, "complete", output_mp4=str(out_mp4), total_seconds=round(total_s, 2))
    return {
        "output_mp4": str(out_mp4),
        "family": "hunyuan15",
        "variant": hy_variant,
        "peak_vram_gb": hy_peak_gib,
        "total_time_s": round(total_s, 3),
        "torch_peak_allocated_mb": round(peak_alloc, 2),
        "torch_peak_reserved_mb": round(peak_res, 2),
        "stage1_encode_s": round(s1_time, 2),
        "stage2_denoise_s": round(s2_time, 2),
        "stage3_decode_s": round(s3_time, 2),
        "sage_fp8": sage_fp8,
        "perf_line": perf_line,
    }


def run_wan22_family(
    spec: Any,
    job_dir: Path,
    out_mp4: Path,
    *,
    comfyui_dir: str,
    step_callback: StepCallback | None = None,
    stage_callback: StageCallback | None = None,
) -> dict[str, Any]:
    """Run Wan2.2 14B single or dual-expert (high_noise -> low_noise) video generation."""
    del job_dir
    import torch

    models_dir = _infer_models_dir(spec)
    _bootstrap_comfy(comfyui_dir, models_dir)
    import nodes as comfy_nodes
    from comfy_extras.nodes_custom_sampler import BasicScheduler
    from comfy_extras.nodes_hunyuan import EmptyHunyuanLatentVideo
    from comfy_extras.nodes_wan import WanImageToVideo

    ckpt_p = Path(str(spec.model["checkpoint"])).expanduser().resolve()
    clip_p = _find_asset(models_dir, spec.model.get("clip_name"), ("*umt5*xxl*.safetensors", "*t5*.safetensors"), ("text_encoders",))
    vae_p = _find_asset(models_dir, spec.model.get("video_vae"), ("wan_2.1_vae.safetensors", "wan2.2_vae.safetensors", "*wan*vae*.safetensors"), ("vae",))

    # Auto-pair sibling high_noise -> low_noise expert checkpoint when present.
    low_ckpt_p: Path | None = None
    explicit_low = spec.model.get("low_noise_checkpoint")
    if explicit_low:
        cand = Path(str(explicit_low)).expanduser().resolve()
        if cand.is_file():
            low_ckpt_p = cand
    elif "high_noise" in ckpt_p.name:
        cand = ckpt_p.with_name(ckpt_p.name.replace("high_noise", "low_noise"))
        if cand.is_file():
            low_ckpt_p = cand

    width = int(spec.sampling.get("width", 832))
    height = int(spec.sampling.get("height", 480))
    length = int(spec.sampling.get("frames", 49))
    steps = max(2, int(spec.sampling.get("steps", 12)))
    seed = int(spec.input.get("seed", 42))
    prompt = str(spec.input.get("prompt", ""))
    first_frame = spec.input.get("first_frame")
    cfg = float(spec.sampling.get("cfg", 3.5))
    budget_gb = float(spec.execution.get("vram_budget_gb", 24.0))
    sage_fp8 = bool(spec.execution.get("sage_fp8_attention", False))

    t0 = time.perf_counter()
    with torch.no_grad(), _cleanup_on_error():
        t1 = time.perf_counter()
        _emit_stage(stage_callback, "encode", family="wan22", width=width, height=height, frames=length)
        torch.cuda.reset_peak_memory_stats(0) if torch.cuda.is_available() else None
        clip = comfy_nodes.CLIPLoader().load_clip(clip_p.name, type="wan")[0]
        pos = comfy_nodes.CLIPTextEncode().encode(clip=clip, text=prompt)[0]
        neg = comfy_nodes.CLIPTextEncode().encode(clip=clip, text="")[0]
        del clip
        _cleanup_cuda()

        if first_frame:
            vae_enc = comfy_nodes.VAELoader().load_vae(vae_p.name)[0]
            img_t = _load_image_bhwc(first_frame)
            pos, neg, lat = WanImageToVideo.execute(
                positive=pos, negative=neg, vae=vae_enc, width=width, height=height, length=length, batch_size=1, start_image=img_t
            )
            del vae_enc
        else:
            lat = EmptyHunyuanLatentVideo.execute(width=width, height=height, length=length, batch_size=1)[0]
        s1_alloc = torch.cuda.max_memory_allocated(0) / (1024**2) if torch.cuda.is_available() else 0.0
        s1_res = torch.cuda.max_memory_reserved(0) / (1024**2) if torch.cuda.is_available() else 0.0
        _cleanup_cuda()
        s1_time = time.perf_counter() - t1

        t2 = time.perf_counter()
        _emit_stage(stage_callback, "denoise", family="wan22", steps=steps, width=width, height=height, frames=length)
        torch.cuda.reset_peak_memory_stats(0) if torch.cuda.is_available() else None
        mp_hi, leases_hi, sage_hi, _ = _open_dit_for_sampling(
            ckpt_p,
            vram_budget_gb=budget_gb,
            keep_gpu_blocks=spec.execution.get("keep_gpu_blocks", -1),
            sage_fp8=sage_fp8,
            step_cache_thresh=float(spec.execution.get("step_cache_thresh", 0.0)),
            width=width,
            height=height,
            length=length,
            steps=steps,
        )
        full_sigmas = BasicScheduler.execute(mp_hi, "simple", steps, 1.0)[0]
        if low_ckpt_p is not None:
            split = max(1, steps // 2)
            hi_sigmas = full_sigmas[: split + 1]
            lo_sigmas = full_sigmas[split:]
            try:
                mid_lat = _sample_with_callback(
                    mp_hi,
                    pos,
                    neg,
                    lat,
                    steps=split,
                    seed=seed,
                    sigmas=hi_sigmas,
                    cfg=cfg,
                    step_callback=step_callback,
                    step_offset=0,
                    total_steps_override=steps,
                )
            finally:
                leases_hi.close()
            s2_alloc = torch.cuda.max_memory_allocated(0) / (1024**2) if torch.cuda.is_available() else 0.0
            s2_res = torch.cuda.max_memory_reserved(0) / (1024**2) if torch.cuda.is_available() else 0.0
            _cleanup_cuda([mp_hi])
            del mp_hi, sage_hi

            mp_lo, leases_lo, sage_lo, _ = _open_dit_for_sampling(
                low_ckpt_p,
                vram_budget_gb=budget_gb,
                keep_gpu_blocks=spec.execution.get("keep_gpu_blocks", -1),
                sage_fp8=sage_fp8,
                step_cache_thresh=float(spec.execution.get("step_cache_thresh", 0.0)),
                width=width,
                height=height,
                length=length,
                steps=steps,
            )
            try:
                out_lat = _sample_with_callback(
                    mp_lo,
                    pos,
                    neg,
                    mid_lat,
                    steps=steps - split,
                    seed=seed,
                    sigmas=lo_sigmas,
                    cfg=cfg,
                    add_noise=False,
                    step_callback=step_callback,
                    step_offset=split,
                    total_steps_override=steps,
                )
                lat_cpu = {"samples": out_lat["samples"].detach().cpu()}
            finally:
                leases_lo.close()
            s2_alloc = max(s2_alloc, torch.cuda.max_memory_allocated(0) / (1024**2) if torch.cuda.is_available() else 0.0)
            s2_res = max(s2_res, torch.cuda.max_memory_reserved(0) / (1024**2) if torch.cuda.is_available() else 0.0)
            _cleanup_cuda([mp_lo])
            del mp_lo, sage_lo, out_lat, mid_lat
            variant = "14b_dual_expert"
        else:
            try:
                out_lat = _sample_with_callback(
                    mp_hi,
                    pos,
                    neg,
                    lat,
                    steps=steps,
                    seed=seed,
                    sigmas=full_sigmas,
                    cfg=cfg,
                    step_callback=step_callback,
                )
                lat_cpu = {"samples": out_lat["samples"].detach().cpu()}
            finally:
                leases_hi.close()
            s2_alloc = torch.cuda.max_memory_allocated(0) / (1024**2) if torch.cuda.is_available() else 0.0
            s2_res = torch.cuda.max_memory_reserved(0) / (1024**2) if torch.cuda.is_available() else 0.0
            _cleanup_cuda([mp_hi])
            del mp_hi, sage_hi, out_lat
            variant = "14b_single"
        s2_time = time.perf_counter() - t2

        t3 = time.perf_counter()
        _emit_stage(stage_callback, "decode", family="wan22")
        torch.cuda.reset_peak_memory_stats(0) if torch.cuda.is_available() else None
        vae = comfy_nodes.VAELoader().load_vae(vae_p.name)[0]
        vid_dec = comfy_nodes.VAEDecode().decode(vae, lat_cpu)[0]
        s3_alloc = torch.cuda.max_memory_allocated(0) / (1024**2) if torch.cuda.is_available() else 0.0
        s3_res = torch.cuda.max_memory_reserved(0) / (1024**2) if torch.cuda.is_available() else 0.0
        del vae
        _cleanup_cuda()
        _mux_tensor_video_only_mp4(vid_dec, out_mp4, fps=16)
        del vid_dec
        s3_time = time.perf_counter() - t3

    peak_alloc = max(s1_alloc, s2_alloc, s3_alloc)
    peak_res = max(s1_res, s2_res, s3_res)
    total_s = time.perf_counter() - t0
    wan_sc = float(spec.execution.get("step_cache_thresh", 0.0))
    wan_peak_gib = round(peak_alloc / 1024.0, 3)
    perf_line = _emit_headless_perf_line(
        family="wan22",
        variant=variant,
        sage_fp8=sage_fp8,
        step_cache_thresh=wan_sc,
        fast_vae=False,
        peak_vram_gib=wan_peak_gib,
        enc_s=round(s1_time, 2),
        den_s=round(s2_time, 2),
        dec_s=round(s3_time, 2),
        total_s=round(total_s, 3),
    )
    _emit_stage(stage_callback, "complete", output_mp4=str(out_mp4), total_seconds=round(total_s, 2))
    return {
        "output_mp4": str(out_mp4),
        "family": "wan22",
        "variant": variant,
        "peak_vram_gb": wan_peak_gib,
        "total_time_s": round(total_s, 3),
        "torch_peak_allocated_mb": round(peak_alloc, 2),
        "torch_peak_reserved_mb": round(peak_res, 2),
        "stage1_encode_s": round(s1_time, 2),
        "stage2_denoise_s": round(s2_time, 2),
        "stage3_decode_s": round(s3_time, 2),
        "sage_fp8": sage_fp8,
        "perf_line": perf_line,
    }
