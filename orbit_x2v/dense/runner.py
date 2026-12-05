"""Standalone headless stage-isolated runner for Pruned Dense MiniMax-H3 (< 16 GiB)."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


DEFAULT_COMFYUI_ROOT = Path(
    os.environ.get("ORBIT_X2V_COMFYUI_ROOT") or str(Path.cwd() / "ComfyUI")
)
DEFAULT_MODELS_DIR = Path(
    os.environ.get("ORBIT_X2V_H3_MODELS_DIR") or str(Path.home() / "models/minimax-h3")
)


def _prepare_image_tensor(path: str | Path, width: int, height: int) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    sw, sh = im.size
    tr, cr = width / height, sw / sh
    if abs(cr - tr) > 1e-4:
        if cr > tr:
            nw = int(round(sh * tr))
            left = (sw - nw) // 2
            im = im.crop((left, 0, left + nw, sh))
        else:
            nh = int(round(sw / tr))
            top = (sh - nh) // 2
            im = im.crop((0, top, sw, top + nh))
    if im.size != (width, height):
        im = im.resize((width, height), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).contiguous()


def _write_wav_pcm16(path: Path, waveform: np.ndarray, sample_rate: int) -> None:
    """Write [C, N] float32 [-1, 1] waveform to 16-bit PCM WAV using stdlib wave."""
    pcm = np.clip(waveform, -1.0, 1.0)
    if pcm.ndim == 1:
        pcm = pcm[None, :]
    channels = pcm.shape[0]
    interleaved = (pcm.T * 32767.0).round().astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(interleaved.tobytes())


def _mux_mp4(frames_u8: np.ndarray, waveform: np.ndarray, sample_rate: int, out_mp4: Path, fps: int = 24) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    t_len, h, w, _ = frames_u8.shape
    with tempfile.TemporaryDirectory() as tmpd:
        wav_path = Path(tmpd) / "audio.wav"
        _write_wav_pcm16(wav_path, waveform, sample_rate)
        cmd = [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
            "-i", str(wav_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-crf", "15", "-preset", "slow", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-t", f"{t_len / fps:.6f}",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            proc.stdin.write(frames_u8.tobytes())
            proc.stdin.close()
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"ffmpeg mux failed with exit code {ret}")
        finally:
            if proc.poll() is None:
                proc.kill()


def resolve_keep_gpu_blocks(
    vram_budget_gb: float,
    n_blocks: int,
    keep_gpu_blocks: int | str | None = None,
    *,
    runtime_paradigm: str | None = None,
) -> int:
    """Resolve how many DiT blocks stay GPU-resident before 2-slot FixedSlotBlockStreamer takes over."""
    n = max(0, int(n_blocks))
    if isinstance(keep_gpu_blocks, str):
        val = keep_gpu_blocks.strip().lower()
        if val == "all":
            return n
        if val != "auto":
            return max(0, min(int(val), n))
    elif keep_gpu_blocks is not None:
        return max(0, min(int(keep_gpu_blocks), n))
    if runtime_paradigm == "uma_resident":
        return n
    if float(vram_budget_gb) >= 15.0:
        return n
    if float(vram_budget_gb) >= 10.0:
        return min(20, n)
    return 0


@dataclass
class DenseGenerationResult:
    output_mp4: str
    width: int
    height: int
    frames: int
    steps: int
    seed: int
    audio_sample_rate: int
    vram_budget_gb: float
    stage1_encode_s: float
    stage2_denoise_s: float
    stage3_decode_s: float
    total_seconds: float
    stage1_peak_allocated_mb: float
    stage2_peak_allocated_mb: float
    stage3_peak_allocated_mb: float
    torch_peak_allocated_mb: float
    torch_peak_reserved_mb: float


class MiniMaxH3Runner:
    """Headless 3-stage isolated MiniMax-H3 runner (no ComfyUI HTTP server required)."""

    def __init__(
        self,
        *,
        comfyui_root: str | Path = DEFAULT_COMFYUI_ROOT,
        models_dir: str | Path = DEFAULT_MODELS_DIR,
        vram_budget_gb: float = 16.0,
        offline: bool = True,
    ) -> None:
        self.comfyui_root = Path(comfyui_root).resolve()
        self.models_dir = Path(models_dir).resolve()
        self.vram_budget_gb = float(vram_budget_gb)
        if not self.comfyui_root.exists():
            raise FileNotFoundError(
                f"ComfyUI backend runtime not found at {self.comfyui_root}. Pass --comfyui-root or set ORBIT_X2V_COMFYUI_ROOT."
            )
        if offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        self._bootstrapped = False

    def _bootstrap(self) -> None:
        if self._bootstrapped:
            return
        root_str = str(self.comfyui_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

        orig_argv = list(sys.argv)
        sys.argv = [orig_argv[0], "--models-directory", str(self.models_dir), "--disable-comfy-compiler"]
        try:
            import comfy.cli_args
            comfy.cli_args.args.models_directory = str(self.models_dir)
            comfy.cli_args.args.disable_comfy_compiler = True
            if torch.cuda.is_available() and self.vram_budget_gb > 0:
                total_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
                # Leave 0.8 GiB allocator/CUDA-context headroom inside budget.
                effective_gb = max(8.0, self.vram_budget_gb - 0.8)
                if total_gb > effective_gb:
                    comfy.cli_args.args.reserve_vram = round(total_gb - effective_gb, 3)
            import folder_paths  # noqa: F401
            import comfy.model_management  # noqa: F401
            import nodes  # noqa: F401
            import comfy_extras.nodes_minimax_h3  # noqa: F401
            import comfy_extras.nodes_custom_sampler  # noqa: F401
            import comfy_extras.nodes_audio  # noqa: F401
        finally:
            sys.argv = orig_argv
        self._bootstrapped = True

    @staticmethod
    def _clear_vram() -> None:
        import comfy.model_management

        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def generate(
        self,
        *,
        unet_path: str | Path,
        prompt: str,
        output_mp4: str | Path,
        first_frame: str | Path | None = None,
        last_frame: str | Path | None = None,
        width: int = 1024,
        height: int = 576,
        length: int = 124,
        steps: int = 20,
        sampler_name: str = "euler",
        scheduler_name: str = "simple",
        seed: int = 9202,
        clip_name: str = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        video_vae_name: str = "minimax_h3_video_vae_fp16.safetensors",
        audio_vae_name: str = "minimax_h3_audio_vae_fp32.safetensors",
        pruned_loader: bool = True,
        keep_gpu_blocks: int | str | None = None,
        mlp_chunk_size: int | None = None,
        runtime_paradigm: str | None = None,
    ) -> DenseGenerationResult:
        self._bootstrap()

        import comfy.sd
        import folder_paths
        import nodes
        from comfy_extras.nodes_audio import vae_decode_audio
        from comfy_extras.nodes_custom_sampler import BasicGuider, BasicScheduler, KSamplerSelect, RandomNoise, SamplerCustomAdvanced
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo
        from ..uma import resolve_runtime_policy
        from .loader import load_pruned_diffusion_model
        from .streaming import FixedSlotBlockStreamer, install_sequence_chunked_mlp

        policy = resolve_runtime_policy(0, override_paradigm=runtime_paradigm)
        if policy.paradigm == "uma_resident" and not policy.sequence_chunked_mlp and mlp_chunk_size is None:
            eff_chunk_size = 0
        else:
            eff_chunk_size = 16384 if mlp_chunk_size is None else int(mlp_chunk_size)

        torch.cuda.reset_peak_memory_stats()
        t_all0 = time.perf_counter()

        # Stage 1: Qwen3-VL text/vision encode + optional keyframe VAE encode -> vacate VRAM completely
        t1 = time.perf_counter()
        self._clear_vram()
        torch.cuda.reset_peak_memory_stats()
        clip = nodes.CLIPLoader().load_clip(clip_name, type="minimax", device="default")[0]
        video_vae = nodes.VAELoader().load_vae(video_vae_name)[0]
        ff_t = _prepare_image_tensor(first_frame, width, height) if first_frame is not None else None
        lf_t = _prepare_image_tensor(last_frame, width, height) if last_frame is not None else None
        positive, latent = MiniMaxH3ImageToVideo.execute(
            clip, video_vae, prompt, width, height, length, first_frame=ff_t, last_frame=lf_t
        )
        s1_alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
        s1_res_mb = torch.cuda.max_memory_reserved() / (1024**2)
        del clip, video_vae, ff_t, lf_t
        self._clear_vram()
        s1_time = time.perf_counter() - t1

        # Stage 2: Load Pruned+SVDQuant UNET cleanly and denoise -> vacate VRAM completely
        t2 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        unet_p = Path(unet_path)
        if not unet_p.is_absolute():
            unet_p = Path(folder_paths.get_full_path_or_raise("diffusion_models", str(unet_path)))
        if pruned_loader:
            model_patcher = load_pruned_diffusion_model(unet_p)
        else:
            model_patcher = comfy.sd.load_diffusion_model(str(unet_p))

        dm = model_patcher.model.diffusion_model
        if eff_chunk_size > 0:
            install_sequence_chunked_mlp(model_patcher, chunk_size=eff_chunk_size)
        n_blocks = len(getattr(dm, "blocks", []))
        resolved_keep = resolve_keep_gpu_blocks(
            self.vram_budget_gb, n_blocks, keep_gpu_blocks, runtime_paradigm=policy.paradigm
        )
        streamer = FixedSlotBlockStreamer(dm, keep_gpu_blocks=resolved_keep) if (policy.offload and resolved_keep < n_blocks) else None
        orig_load = model_patcher.load
        orig_model_size = model_patcher.model_size
        if streamer is not None:
            # Prevent ComfyUI load_models_gpu() inside SamplerCustomAdvanced from pulling offloaded blocks to VRAM.
            model_patcher.load = lambda *a, **kw: None
            model_patcher.model_size = lambda: 0

        try:
            sigmas = BasicScheduler.execute(model_patcher, scheduler_name, int(steps), 1.0)[0]
            sampler = KSamplerSelect.execute(sampler_name)[0]
            noise = RandomNoise.execute(int(seed))[0]
            guider = BasicGuider.execute(model_patcher, positive)[0]
            out_latent, _ = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent)
        finally:
            model_patcher.load = orig_load
            model_patcher.model_size = orig_model_size
            if streamer is not None:
                streamer.close()
        s2_alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
        s2_res_mb = torch.cuda.max_memory_reserved() / (1024**2)
        del dm, model_patcher, guider, noise, sampler, sigmas, positive, latent
        self._clear_vram()
        s2_time = time.perf_counter() - t2

        # Stage 3: Sequential Video VAE decode + Audio VAE decode -> mux MP4
        t3 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        video_vae = nodes.VAELoader().load_vae(video_vae_name)[0]
        images = nodes.VAEDecode().decode(video_vae, out_latent)[0]
        frames_u8 = (torch.clamp(images, 0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
        del video_vae, images
        self._clear_vram()

        audio_vae = nodes.VAELoader().load_vae(audio_vae_name)[0]
        audio_out = vae_decode_audio(audio_vae, out_latent)
        waveform = audio_out["waveform"][0].detach().float().cpu().numpy()
        sr = int(audio_out["sample_rate"])
        s3_alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
        s3_res_mb = torch.cuda.max_memory_reserved() / (1024**2)
        del audio_vae, audio_out, out_latent
        self._clear_vram()

        out_path = Path(output_mp4)
        _mux_mp4(frames_u8, waveform, sr, out_path, fps=24)
        s3_time = time.perf_counter() - t3

        return DenseGenerationResult(
            output_mp4=str(out_path),
            width=int(frames_u8.shape[2]),
            height=int(frames_u8.shape[1]),
            frames=int(frames_u8.shape[0]),
            steps=int(steps),
            seed=int(seed),
            audio_sample_rate=sr,
            vram_budget_gb=self.vram_budget_gb,
            stage1_encode_s=round(s1_time, 2),
            stage2_denoise_s=round(s2_time, 2),
            stage3_decode_s=round(s3_time, 2),
            total_seconds=round(time.perf_counter() - t_all0, 2),
            stage1_peak_allocated_mb=round(s1_alloc_mb, 2),
            stage2_peak_allocated_mb=round(s2_alloc_mb, 2),
            stage3_peak_allocated_mb=round(s3_alloc_mb, 2),
            torch_peak_allocated_mb=round(max(s1_alloc_mb, s2_alloc_mb, s3_alloc_mb), 2),
            torch_peak_reserved_mb=round(max(s1_res_mb, s2_res_mb, s3_res_mb), 2),
        )
