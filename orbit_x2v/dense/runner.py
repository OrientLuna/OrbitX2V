"""Standalone headless stage-isolated runner for Pruned Dense MiniMax-H3 (< 16 GiB)."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
import time
import wave
import weakref
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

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


def _load_image_tensor_raw(path: str | Path) -> torch.Tensor:
    """Load RGB image as `[1, H, W, 3]` float32 `[0, 1]` without forcing aspect crop (for Ref2VA)."""
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).contiguous()


def _normalize_path_list(val: str | Path | Sequence[str | Path] | None) -> list[str | Path]:
    if val is None:
        return []
    if isinstance(val, (str, Path)):
        return [val] if str(val) else []
    return [p for p in val if p]


def _load_audio_tensor_dict(
    path: str | Path,
    *,
    target_sr: int = 32000,
    max_duration_s: float | None = None,
) -> dict[str, Any]:
    """Decode any ffmpeg-supported audio/video file into ComfyUI AUDIO dict `[1, 2, N]` float32."""
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-v", "error",
        "-i", str(path),
    ]
    if max_duration_s is not None and float(max_duration_s) > 0.0:
        cmd.extend(["-t", f"{float(max_duration_s):.3f}"])
    cmd.extend([
        "-f", "f32le", "-acodec", "pcm_f32le",
        "-ac", "2", "-ar", str(int(target_sr)),
        "pipe:1",
    ])
    pcm_bytes = subprocess.check_output(cmd)
    arr = np.frombuffer(pcm_bytes, dtype=np.float32).copy()
    n_samples = len(arr) // 2
    wav = torch.from_numpy(arr[: n_samples * 2].reshape(n_samples, 2).T).unsqueeze(0).contiguous()
    return {"waveform": wav, "sample_rate": int(target_sr)}


from .runner_core import (
    _align_h3_ref_frame_count,
    _align_h3_target_frame_count,
    _select_video_stream,
    _video_rotation_swaps_dims,
    resolve_stage_reserve_vram_gb,
)


def _load_video_tensor_and_audio(
    path: str | Path,
    *,
    target_fps: int = 24,
    target_sr: int = 32000,
    max_frames: int | None = None,
    include_audio: bool = True,
    align_h3_grid: bool = True,
) -> tuple[torch.Tensor, dict[str, Any] | None]:
    """Decode any ffmpeg-supported video as `[T, H, W, 3]` float32 `[0, 1]` and duration-matched 32 kHz AUDIO."""
    vid_path = Path(path)
    if not vid_path.exists():
        raise FileNotFoundError(f"Reference video not found: {vid_path}")

    probe_out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(vid_path)],
        stderr=subprocess.PIPE,
    )
    streams = json.loads(probe_out.decode("utf-8")).get("streams") or []
    v_stream = _select_video_stream(streams)
    if v_stream is None:
        raise ValueError(f"Reference video contains no video stream: {vid_path}")
    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)
    if _video_rotation_swaps_dims(v_stream):
        width, height = height, width
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid video dimensions ({width}x{height}) in {vid_path}")
    v_index = int(v_stream.get("index", 0))
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    cmd = [
        "ffmpeg", "-y", "-nostdin", "-v", "error",
        "-i", str(vid_path),
        "-map", f"0:{v_index}",
        "-vf", f"fps={int(target_fps)}",
    ]
    if max_frames is not None and int(max_frames) > 0:
        cmd.extend(["-frames:v", str(int(max_frames))])
    cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    raw = subprocess.check_output(cmd)
    frame_bytes = width * height * 3
    if len(raw) % frame_bytes != 0:
        raise ValueError(
            f"Decoded rawvideo length ({len(raw)}) is not a multiple of frame_bytes={frame_bytes} "
            f"({width}x{height}x3) for {vid_path}"
        )
    n_frames = len(raw) // frame_bytes
    if n_frames < 5:
        raise ValueError(
            f"Reference video {vid_path} yielded only {n_frames} frame(s) at {int(target_fps)} fps; "
            "MiniMax H3 Ref2VA requires at least 5 frames (~0.2s)."
        )
    n_use = _align_h3_ref_frame_count(n_frames) if align_h3_grid else n_frames
    arr_view = np.frombuffer(raw, dtype=np.uint8, count=n_use * frame_bytes).reshape(n_use, height, width, 3)
    video_t = torch.empty((n_use, height, width, 3), dtype=torch.float32)
    video_t.copy_(torch.from_numpy(arr_view.copy()))
    video_t.div_(255.0)
    del arr_view, raw

    audio_dict: dict[str, Any] | None = None
    if include_audio and has_audio:
        target_dur = float(n_use) / float(target_fps)
        audio_dict = _load_audio_tensor_dict(
            vid_path,
            target_sr=target_sr,
            max_duration_s=target_dur + 0.5,
        )
        # Trim audio to match the (aligned) video clip duration so DiT RoPE cursor stays synchronized.
        max_audio_samples = int(round(target_dur * float(target_sr)))
        if max_audio_samples > 0 and audio_dict["waveform"].shape[-1] > max_audio_samples:
            audio_dict["waveform"] = audio_dict["waveform"][..., :max_audio_samples].contiguous()
        if audio_dict["waveform"].shape[-1] == 0:
            audio_dict = None
    return video_t, audio_dict


def _malloc_trim_linux() -> None:
    """Return freed glibc heap arenas (after unloading 15G CLIP / 8.8G UNET) back to Linux OS."""
    from ..pinned_memory import malloc_trim
    malloc_trim()


def _apply_comfy_reserve_vram_gb(reserve_gb: float) -> None:
    import comfy.cli_args
    import comfy.model_management

    res_val = round(max(0.0, float(reserve_gb)), 3)
    comfy.cli_args.args.reserve_vram = res_val
    comfy.model_management.EXTRA_RESERVED_VRAM = int(res_val * (1024**3))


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


def _center_crop_frames_hw(images: torch.Tensor, target_w: int, target_h: int) -> torch.Tensor:
    """Center-crop decoded [T, H, W, C] frames when latent grid alignment padded H/W (e.g. 1088 -> 1080)."""
    cur_h, cur_w = int(images.shape[1]), int(images.shape[2])
    if cur_h > int(target_h) and int(target_h) > 0:
        h0 = (cur_h - int(target_h)) // 2
        images = images[:, h0 : h0 + int(target_h), :, :]
    if cur_w > int(target_w) and int(target_w) > 0:
        w0 = (cur_w - int(target_w)) // 2
        images = images[:, :, w0 : w0 + int(target_w), :]
    return images


def _run_latent_upscale_stage(
    upscaler_path: Path,
    samples_dict: dict[str, Any],
    *,
    target_w: int,
    target_h: int,
    device: torch.device,
) -> tuple[dict[str, Any], int, int]:
    """Run MiniMaxH3LatentUpscaler on Stage-1 video latent while passing audio latent through unchanged."""
    import comfy.nested_tensor
    import comfy.ops
    import comfy.utils
    from comfy.ldm.minimax.latent_upscaler import MiniMaxH3LatentUpscaler

    up_w = max(32, ((int(target_w) + 31) // 32) * 32)
    up_h = max(32, ((int(target_h) + 31) // 32) * 32)
    sd_up = comfy.utils.load_torch_file(str(upscaler_path))
    upscaler = MiniMaxH3LatentUpscaler(
        in_channels=sd_up["conv_in.weight"].shape[1],
        channels=sd_up["conv_in.weight"].shape[0],
        in_blocks=len({k.split(".")[1] for k in sd_up if k.startswith("in_blocks.") and ".in_layers." in k}),
        out_blocks=len({k.split(".")[1] for k in sd_up if k.startswith("out_blocks.") and ".in_layers." in k}),
        temporal_kernel=sd_up["in_blocks.1.dwconv.weight"].shape[2],
        dtype=torch.bfloat16,
        operations=comfy.ops.disable_weight_init,
    )
    upscaler.load_state_dict(sd_up, strict=True)
    del sd_up
    upscaler = upscaler.to(device=device, dtype=torch.bfloat16).eval()
    try:
        samples_t = samples_dict["samples"]
        is_nested = bool(getattr(samples_t, "is_nested", False))
        vid_lat = samples_t.tensors[0] if is_nested else samples_t
        aud_lat = samples_t.tensors[1] if is_nested else None
        target_size = (int(vid_lat.shape[2]), up_h // 16, up_w // 16)
        z_up = upscaler(vid_lat.to(device=device, dtype=torch.bfloat16), target_size).detach().cpu().to(vid_lat.dtype)
        out = samples_dict.copy()
        out["samples"] = comfy.nested_tensor.NestedTensor((z_up, aud_lat)) if aud_lat is not None else z_up
        out.pop("noise_mask", None)
        return out, up_w, up_h
    finally:
        del upscaler


def _mux_mp4(
    frames_u8: np.ndarray,
    waveform: np.ndarray,
    sample_rate: int,
    out_mp4: Path,
    fps: int = 24,
    preset: str = "slow",
) -> None:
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
            "-c:v", "libx264", "-crf", "15", "-preset", str(preset), "-pix_fmt", "yuv420p",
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
                proc.wait()
            proc.stdin.close()


def resolve_keep_gpu_blocks(
    vram_budget_gb: float,
    n_blocks: int,
    keep_gpu_blocks: int | str | None = None,
    *,
    runtime_paradigm: str | None = None,
    unet_size_gib: float | None = None,
    width: int = 1024,
    height: int = 576,
    length: int = 124,
    chunked_mlp: bool = False,
    block_bytes: Sequence[int] | None = None,
    fixed_bytes: int | None = None,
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
    if block_bytes is not None and len(block_bytes) == n and n > 0 and sum(int(x) for x in block_bytes) > 0:
        from ..plugins.recommender import estimate_dense_stage2_activation_gib, estimate_latent_tokens

        tokens = estimate_latent_tokens(width, height, length)
        act_gib = estimate_dense_stage2_activation_gib(tokens, chunked_mlp=bool(chunked_mlp))
        usable_gib = max(1.0, float(vram_budget_gb) - 0.5)
        weight_budget_b = max(0.0, (usable_gib - act_gib - 1.25) * (1024.0**3))
        fx = max(0, int(fixed_bytes or 0))
        blk_b = [max(0, int(x)) for x in block_bytes]
        if fx + sum(blk_b) <= weight_budget_b:
            return n
        prefix_sum = 0
        best_k = 0
        for k in range(n):
            max_tail = max(blk_b[k:])
            needed = fx + prefix_sum + 2 * max_tail
            if needed <= weight_budget_b:
                best_k = k
            prefix_sum += blk_b[k]
        return max(0, min(best_k, n))
    if unet_size_gib is not None and float(unet_size_gib) > 0.0 and n > 0:
        from ..plugins.recommender import (
            estimate_dense_stage2_activation_gib,
            estimate_latent_tokens,
            solve_dense_keep_gpu_blocks,
        )

        tokens = estimate_latent_tokens(width, height, length)
        act_gib = estimate_dense_stage2_activation_gib(tokens, chunked_mlp=bool(chunked_mlp))
        usable = max(1.0, float(vram_budget_gb) - 0.5)
        keep, _ = solve_dense_keep_gpu_blocks(
            usable,
            unet_size_gib=float(unet_size_gib),
            num_blocks=n,
            act_gib=act_gib,
        )
        return max(0, min(int(keep), n))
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
    cache_skipped_steps: int = 0
    cache_total_steps: int = 0
    sage_fp8: bool = False
    resident: bool = False
    conditioning_cache_hit: bool = False


@contextmanager
def _sampling_streamer(mp, dm, keep, device):
    """Scope CLI ownership and Comfy accounting to one sampling call."""
    from .streaming import FixedSlotBlockStreamer, measure_model_block_bytes

    if getattr(mp, "is_dynamic", lambda: False)():
        raise RuntimeError("CLI block streaming requires a static patcher")
    fixed, blocks = measure_model_block_bytes(dm)
    with closing(FixedSlotBlockStreamer(dm, keep_gpu_blocks=keep, device=device)) as streamer:
        resident = fixed + sum(blocks[:keep]) + sum(t.numel() * t.element_size() for t in getattr(streamer, "slot_arenas", ()))
        # Slots are already allocated. Comfy should neither load the rest nor
        # partially evict individual leaves while the sampler owns the arenas.
        def load_objects_only(*args, **kwargs):
            patch = getattr(mp, "patch_model", None)
            if callable(patch):
                patch(load_weights=False)
            return 0

        overrides = {
            "load": lambda *a, **kw: None,
            "partially_load": load_objects_only,
            "model_size": lambda: resident,
            "loaded_size": lambda: resident,
            "current_loaded_device": lambda: device,
            "partially_unload": lambda *a, **kw: 0,
        }
        missing = object()
        saved = {key: vars(mp).get(key, missing) for key in overrides}
        vars(mp).update(overrides)
        try:
            yield streamer
        finally:
            for key, value in saved.items():
                if value is missing:
                    vars(mp).pop(key, None)
                else:
                    vars(mp)[key] = value


class MiniMaxH3Runner:
    """Headless 3-stage isolated or persistent-resident MiniMax-H3 runner (no ComfyUI HTTP server required)."""

    def __init__(
        self,
        *,
        comfyui_root: str | Path = DEFAULT_COMFYUI_ROOT,
        models_dir: str | Path = DEFAULT_MODELS_DIR,
        vram_budget_gb: float = 16.0,
        offline: bool = True,
        resident: bool = False,
        stage1_vram_budget_gb: float | None = None,
        fast_disk: bool | None = None,
        device: int | str | torch.device = 0,
        budget_contract: Any | None = None,
        strict_admission: bool = False,
        text_encoder_mode: str = "fidelity_32b",
        preserve_fidelity: bool = True,
        donor_model_path: str | Path | None = None,
        projection_path: str | Path | None = None,
        projection_mlp_act: str = "gelu",
        weight_quant: str = "auto",
        conditioning_cache: Any | None = None,
        conditioning_cache_max_mb: float = 512.0,
    ) -> None:
        from ..backends.runtime import get_device_runtime
        from ..conditioning_cache import BoundedConditioningCache

        self.comfyui_root = Path(comfyui_root).resolve()
        self.models_dir = Path(models_dir).resolve()
        self.vram_budget_gb = float(vram_budget_gb)
        self.resident = bool(resident)
        self.stage1_vram_budget_gb = float(stage1_vram_budget_gb) if stage1_vram_budget_gb is not None else None
        self.fast_disk = fast_disk
        self.budget_contract = budget_contract
        self.strict_admission = bool(strict_admission)
        self.text_encoder_mode = str(text_encoder_mode)
        self.preserve_fidelity = bool(preserve_fidelity)
        self.donor_model_path = Path(donor_model_path).resolve() if donor_model_path else None
        self.projection_path = Path(projection_path).resolve() if projection_path else None
        self.projection_mlp_act = str(projection_mlp_act)
        self.weight_quant = str(weight_quant)
        if conditioning_cache is not None:
            self.conditioning_cache = conditioning_cache
        elif float(conditioning_cache_max_mb) > 0.0:
            self.conditioning_cache = BoundedConditioningCache(
                max_bytes=int(float(conditioning_cache_max_mb) * 1024.0 * 1024.0)
            )
        else:
            self.conditioning_cache = None
        self.runtime = get_device_runtime(device if device is not None else "auto")
        self.device = self.runtime.normalize_device(device)
        self.device_index = int(self.device.index) if self.device.index is not None else 0
        if not self.comfyui_root.exists():
            raise FileNotFoundError(
                f"ComfyUI backend runtime not found at {self.comfyui_root}. Pass --comfyui-root or set ORBIT_X2V_COMFYUI_ROOT."
            )
        if offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        self._bootstrapped = False
        self._resident_cache: dict[str, Any] = {}
        self._owned_model_ids: set[int] = set()
        self._total_vram_gb: float = 0.0

    def _track_owned(self, obj: Any) -> Any:
        if obj is None:
            return obj
        # LoadedModel holds a patcher. A sibling can share its inner model
        # without belonging to this runner. Expire ids before Python reuses them.
        ids = self._owned_model_ids
        for owner in (obj, getattr(obj, "patcher", None)):
            if owner is None:
                continue
            key = id(owner)
            if key not in ids:
                try:
                    weakref.finalize(owner, ids.discard, key).atexit = False
                except TypeError:
                    continue
                ids.add(key)
        return obj

    def close(self) -> None:
        """Release any resident cached models and empty CUDA cache."""
        if self._resident_cache:
            self._resident_cache.clear()
        if self._bootstrapped:
            if self._owned_model_ids:
                self._clear_vram(
                    discard_models=True,
                    owned_model_ids=set(self._owned_model_ids),
                    runtime=self.runtime,
                )
                self._owned_model_ids.clear()
            else:
                self.runtime.empty_cache()

    def __enter__(self) -> "MiniMaxH3Runner":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _should_enable_fast_disk(
        self,
        total_gb: float,
        *,
        runtime_paradigm: str | None = None,
        storage_path: Path | None = None,
    ) -> bool:
        if self.fast_disk is not None:
            return bool(self.fast_disk)
        if runtime_paradigm == "uma_resident":
            return False
        check_path = storage_path or getattr(self, "models_dir", None)
        if check_path is not None:
            try:
                from .loader import detect_storage_kind

                if Path(check_path).exists() and detect_storage_kind(check_path) == "rotational":
                    return False
            except Exception:
                pass
        return self.vram_budget_gb <= 20.0 or (total_gb > 0.0 and total_gb <= 20.0)

    def _bootstrap(self) -> None:
        if self._bootstrapped:
            return
        from ..uma import install_uma_mem_info_patch, resolve_runtime_policy

        root_str = str(self.comfyui_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

        is_acc = self.runtime.is_available() and self.runtime.backend_name in ("cuda", "rocm")
        policy = resolve_runtime_policy(self.device_index) if is_acc else None
        paradigm = policy.paradigm if policy is not None else None
        if policy is not None and policy.paradigm in ("uma_resident", "uma_staged_resident"):
            install_uma_mem_info_patch(self.device_index, headroom_gib=policy.memory_pool_headroom_gib)

        if is_acc:
            _, total_b = self.runtime.mem_get_info(self.device)
            total_gb = float(total_b) / (1024.0**3)
        else:
            total_gb = 0.0
        self._total_vram_gb = float(total_gb)
        enable_fast_disk = self._should_enable_fast_disk(total_gb, runtime_paradigm=paradigm)
        use_highvram = bool(self.resident and paradigm == "uma_resident")

        orig_argv = list(sys.argv)
        boot_argv = [orig_argv[0], "--models-directory", str(self.models_dir), "--disable-comfy-compiler"]
        if self.device.type == "cpu":
            boot_argv.append("--cpu")
        if enable_fast_disk:
            boot_argv.append("--fast-disk")
        if use_highvram:
            boot_argv.append("--highvram")
        sys.argv = boot_argv
        try:
            import comfy.cli_args
            comfy.cli_args.args.models_directory = str(self.models_dir)
            comfy.cli_args.args.disable_comfy_compiler = True
            if self.device.type == "cpu":
                comfy.cli_args.args.cpu = True
            if enable_fast_disk:
                comfy.cli_args.args.fast_disk = True
            if use_highvram:
                comfy.cli_args.args.highvram = True
            reserve_gb = resolve_stage_reserve_vram_gb(
                total_gb, self.vram_budget_gb, stage=2, runtime_paradigm=paradigm
            )
            comfy.cli_args.args.reserve_vram = reserve_gb
            import folder_paths  # noqa: F401
            import comfy.model_management  # noqa: F401
            _apply_comfy_reserve_vram_gb(reserve_gb)
            import nodes  # noqa: F401
            import comfy_extras.nodes_minimax_h3  # noqa: F401
            import comfy_extras.nodes_custom_sampler  # noqa: F401
            import comfy_extras.nodes_audio  # noqa: F401
        finally:
            sys.argv = orig_argv
        self._bootstrapped = True

    @staticmethod
    def _clear_vram(
        *,
        discard_models: bool = False,
        drop_cache_paths: Sequence[str | Path] = (),
        owned_model_ids: set[int] | None = None,
        runtime: Any | None = None,
    ) -> None:
        import comfy.model_management
        from ..pinned_memory import fadvise_dontneed

        is_explicit_cpu = runtime is not None and getattr(runtime, "backend_name", None) == "cpu"
        if runtime is None:
            from ..backends.runtime import get_device_runtime

            runtime = get_device_runtime("auto")

        if discard_models:
            # Prefer LoadedModel.model_unload so Comfy owns its finalizers.
            registry = getattr(comfy.model_management, "current_loaded_models", [])
            loaded = list(registry)
            to_drop: list[Any] = []
            for lm in loaded:
                mp = getattr(lm, "model", None)
                if mp is not None and (owned_model_ids is None or id(mp) in owned_model_ids):
                    to_drop.append((lm, mp))
            for lm, owner in to_drop:
                if getattr(lm, "model", None) is not owner or not any(item is lm for item in registry):
                    continue
                unload = getattr(lm, "model_unload", None)
                if callable(unload) and unload() is False:
                    continue
                registry[:] = [item for item in registry if item is not lm]
                if callable(unload):
                    continue
                # Legacy LoadedModel without a lifecycle API.
                fin = getattr(lm, "model_finalizer", None)
                if fin is not None:
                    try:
                        fin.detach()
                    except Exception:
                        pass
                    lm.model_finalizer = None
                pfin = getattr(lm, "_patcher_finalizer", None)
                if pfin is not None:
                    try:
                        pfin.detach()
                    except Exception:
                        pass
                    lm._patcher_finalizer = None
                mp = getattr(lm, "model", None)
                if mp is not None:
                    if callable(getattr(mp, "is_dynamic", None)) and mp.is_dynamic():
                        if hasattr(mp, "unpatch_model"):
                            mp.unpatch_model(None, unpatch_weights=True)
                    if hasattr(mp, "cleanup"):
                        mp.cleanup()
                    if hasattr(mp, "detach"):
                        mp.detach(unpatch_all=False)
                if hasattr(lm, "real_model"):
                    lm.real_model = None
                mp = None
                lm = None
            del loaded, to_drop

        if not is_explicit_cpu:
            comfy.model_management.soft_empty_cache()
        if drop_cache_paths:
            from .loader import _should_drop_page_cache

            for p in drop_cache_paths:
                if p and _should_drop_page_cache(p):
                    fadvise_dontneed(p)
        gc.collect()
        _malloc_trim_linux()
        runtime.empty_cache()

    @staticmethod
    def _load_fast_video_vae(fast_vae_path: Path):
        import comfy.sd
        import comfy.utils

        sd_fast = comfy.utils.load_torch_file(str(fast_vae_path))
        vae = comfy.sd.VAE(sd=sd_fast, dtype=torch.bfloat16)
        vae.vae_dtype = torch.bfloat16
        vae.first_stage_model.to(torch.bfloat16)
        del sd_fast
        return vae

    def _get_clip(self, clip_name: str, *, clip_path: str | Path | None = None):
        import comfy.sd
        import folder_paths
        import nodes

        if clip_path is not None:
            cp = Path(clip_path).resolve()
            key = f"clip_path:{cp}"
            if self.resident and key in self._resident_cache:
                return self._resident_cache[key]
            clip_type = getattr(comfy.sd.CLIPType, "MINIMAX", comfy.sd.CLIPType.STABLE_DIFFUSION)
            clip = self._track_owned(
                comfy.sd.load_clip(
                    ckpt_paths=[str(cp)],
                    embedding_directory=folder_paths.get_folder_paths("embeddings"),
                    clip_type=clip_type,
                    model_options={},
                )
            )
        else:
            key = f"clip:{clip_name}"
            if self.resident and key in self._resident_cache:
                return self._resident_cache[key]
            clip = self._track_owned(nodes.CLIPLoader().load_clip(clip_name, type="minimax", device="default")[0])
        if self.resident:
            self._resident_cache[key] = clip
        return clip

    def _get_std_video_vae(self, video_vae_name: str, *, video_vae_path: str | Path | None = None):
        import comfy.sd
        import comfy.utils
        import nodes

        if video_vae_path is not None:
            vp = Path(video_vae_path).resolve()
            key = f"std_vae_path:{vp}"
            if self.resident and key in self._resident_cache:
                return self._resident_cache[key]
            sd_v, meta_v = comfy.utils.load_torch_file(str(vp), return_metadata=True)
            vae = comfy.sd.VAE(sd=sd_v, metadata=meta_v)
            del sd_v
        else:
            key = f"std_vae:{video_vae_name}"
            if self.resident and key in self._resident_cache:
                return self._resident_cache[key]
            vae = nodes.VAELoader().load_vae(video_vae_name)[0]
        if self.resident:
            self._resident_cache[key] = self._track_owned(vae)
            return vae
        return self._track_owned(vae)

    def _get_decode_video_vae(
        self,
        video_vae_name: str,
        fast_video_vae_path: str | Path | None,
        *,
        video_vae_path: str | Path | None = None,
    ):
        if fast_video_vae_path is None:
            return self._get_std_video_vae(video_vae_name, video_vae_path=video_vae_path)
        fvp = Path(fast_video_vae_path)
        key = f"fast_vae:{fvp.resolve()}"
        if self.resident and key in self._resident_cache:
            return self._resident_cache[key]
        vae = self._load_fast_video_vae(fvp)
        if self.resident:
            self._resident_cache[key] = self._track_owned(vae)
            return vae
        return self._track_owned(vae)

    def _get_audio_vae(self, audio_vae_name: str):
        import nodes

        key = f"audio_vae:{audio_vae_name}"
        if self.resident and key in self._resident_cache:
            return self._resident_cache[key]
        vae = nodes.VAELoader().load_vae(audio_vae_name)[0]
        if self.resident:
            self._resident_cache[key] = self._track_owned(vae)
            return vae
        return self._track_owned(vae)

    def _get_unet(self, unet_path: Path, *, pruned_loader: bool, parallel_workers: int, disable_dynamic: bool = False):
        import comfy.sd

        key = f"unet:{unet_path.resolve()}:pruned={bool(pruned_loader)}:static={disable_dynamic}"
        if self.resident and key in self._resident_cache:
            return self._resident_cache[key]
        unet_opts: dict[str, Any] = {"load_device": self.device}
        if not self.resident:
            unet_opts["offload_device"] = torch.device("cpu")
        if pruned_loader:
            from .loader import load_pruned_diffusion_model

            mp = load_pruned_diffusion_model(
                unet_path,
                model_options=unet_opts,
                parallel_workers=int(parallel_workers),
                disable_dynamic=disable_dynamic,
            )
        else:
            mp = comfy.sd.load_diffusion_model(str(unet_path), model_options=unet_opts, disable_dynamic=disable_dynamic)
        self._track_owned(mp)
        if self.resident:
            self._resident_cache[key] = mp
        return mp

    def _resolve_asset_path(
        self,
        raw_path: str | Path,
        *,
        subdirs: tuple[str, ...],
        folder_key: str | None = None,
    ) -> Path:
        import folder_paths

        p = Path(raw_path)
        if p.is_absolute():
            if not p.exists():
                raise FileNotFoundError(f"Asset not found: {p}")
            return p.resolve()
        cands = [Path(self.models_dir) / p, *(Path(self.models_dir) / sub / p.name for sub in subdirs)]
        for cand in cands:
            if cand.exists():
                return cand.resolve()
        if folder_key is not None:
            try:
                fp = folder_paths.get_full_path(folder_key, p.name)
                if fp and Path(fp).exists():
                    return Path(fp).resolve()
            except Exception:
                pass
        raise FileNotFoundError(f"Asset {raw_path!r} not found under models_dir={self.models_dir} ({subdirs})")

    def _run_dit_stage(
        self,
        *,
        unet_p: Path,
        pruned_loader: bool,
        parallel_workers: int,
        policy: Any,
        eff_chunk_size: int,
        keep_gpu_blocks: int | str | None,
        conditioning: Any,
        latent: dict[str, Any],
        seed: int,
        steps: int,
        sampler_name: str,
        scheduler_name: str,
        custom_sigmas: Sequence[float] | None,
        width: int,
        height: int,
        length: int,
        sage_fp8_attention: bool,
        step_cache_thresh: float,
        step_cache_warmup: int,
        step_cache_tail: int,
        step_cache_max_skips: int,
        step_cache_mode: str = "residual_k0",
        step_cache_video_damping: float = 0.0,
        step_cache_audio_damping: float = 0.25,
        step_cache_offload_to_cpu: bool | None = None,
        pi_h3_adapter: str | Path | None = None,
        pi_h3_strength: float = 1.0,
        pi_h3_dwd: bool = True,
        pi_h3_final_step_scale: float = 0.5,
        pi_h3_skip_mismatched_lora: bool = False,
        step_callback: Callable[[int, Any, Any, int], None] | None = None,
    ) -> tuple[dict[str, Any], Any, int, int, int, float, float]:
        from comfy_extras.nodes_custom_sampler import BasicGuider, BasicScheduler, KSamplerSelect, RandomNoise, SamplerCustomAdvanced
        from .fast_attention import install_dense_sage_fp8
        from .loader import detect_storage_kind
        from .step_cache import install_dense_step_cache
        from .streaming import _find_block_container, install_sequence_chunked_mlp

        self.runtime.reset_peak_memory_stats(self.device)
        eff_parallel_workers = 1 if detect_storage_kind(unet_p) != "non_rotational" else int(parallel_workers)
        model_patcher = self._get_unet(unet_p, pruned_loader=pruned_loader, parallel_workers=eff_parallel_workers, disable_dynamic=policy.offload)

        pi_contract = None
        if pi_h3_adapter is not None:
            from .pi_h3 import apply_pi_h3_adapter

            model_patcher, pi_contract = apply_pi_h3_adapter(
                model_patcher,
                pi_h3_adapter,
                strength=float(pi_h3_strength),
                steps=int(steps),
                enable_dwd=bool(pi_h3_dwd),
                comfyui_root=self.comfyui_root,
                skip_mismatched_lora=bool(pi_h3_skip_mismatched_lora),
                materialize_patches=True,
            )
            self._track_owned(model_patcher)

        dm = model_patcher.model.diffusion_model
        _, blocks_raw = _find_block_container(dm)
        blocks = blocks_raw if blocks_raw is not None else []
        if blocks and (
            eff_chunk_size > 0
            or any(hasattr(getattr(blocks[0], a, None), "chunk_size") for a in ("mlp", "ffn", "ff", "audio_ff", "img_mlp", "txt_mlp"))
        ):
            install_sequence_chunked_mlp(model_patcher, chunk_size=eff_chunk_size)
        n_blocks = len(blocks)
        unet_size_gib = unet_p.stat().st_size / (1024.0**3) if unet_p.exists() else None
        eff_budget_gb = self.vram_budget_gb
        if not self.resident and self.runtime.backend_name in ("cuda", "rocm") and self.runtime.is_available():
            try:
                free_b, _ = self.runtime.mem_get_info(self.device)
                eff_budget_gb = min(eff_budget_gb, float(free_b) / (1024.0**3) + 0.5)
            except Exception:
                pass
        if pi_contract is not None:
            extra_pi_gib = float(pi_contract.adapter_patch_size_gib) + (
                float(pi_contract.dwd_size_gib) if (bool(pi_h3_dwd) and pi_contract.is_dwd) else 0.0
            )
            eff_budget_gb = max(1.0, eff_budget_gb - extra_pi_gib)
        resolved_keep = resolve_keep_gpu_blocks(
            eff_budget_gb,
            n_blocks,
            keep_gpu_blocks,
            runtime_paradigm=policy.paradigm,
            unet_size_gib=unet_size_gib,
            width=int(width),
            height=int(height),
            length=int(length),
            chunked_mlp=(eff_chunk_size > 0),
        )
        streamer = None
        sage_handle = None
        cache_handle = None
        leases = ExitStack()
        cache_skipped = 0
        eff_steps = len(custom_sigmas) - 1 if (custom_sigmas is not None and len(custom_sigmas) >= 2) else int(steps)
        cache_total = int(eff_steps)
        dwd_loaded: list[Any] = []
        guider = noise = sampler = sigmas = None
        try:
            try:
                if policy.offload and resolved_keep < n_blocks:
                    streamer = leases.enter_context(_sampling_streamer(model_patcher, dm, resolved_keep, self.device))

                if pi_contract is not None and bool(pi_h3_dwd) and pi_contract.is_dwd and hasattr(model_patcher, "get_additional_models_with_key"):
                    dwd_loaded = list(model_patcher.get_additional_models_with_key("lakonlab_dwd") or ())
                    if dwd_loaded:
                        import comfy.model_management

                        for head in dwd_loaded:
                            self._track_owned(head)
                        comfy.model_management.load_models_gpu(dwd_loaded)

                if sage_fp8_attention:
                    sage_handle = install_dense_sage_fp8(model_patcher)
                    leases.callback(sage_handle.uninstall)
                if float(step_cache_thresh) > 0.0:
                    eff_offload = (streamer is not None) if step_cache_offload_to_cpu is None else bool(step_cache_offload_to_cpu)
                    cache_handle = install_dense_step_cache(
                        model_patcher,
                        thresh=float(step_cache_thresh),
                        warmup_steps=int(step_cache_warmup),
                        tail_steps=int(step_cache_tail),
                        max_consecutive_skips=int(step_cache_max_skips),
                        total_steps=int(eff_steps),
                        mode=str(step_cache_mode),
                        video_damping=float(step_cache_video_damping),
                        audio_damping=float(step_cache_audio_damping),
                        offload_cache_to_cpu=eff_offload,
                        auto_distilled_guard=True,
                    )
                    leases.callback(cache_handle.uninstall)

                if custom_sigmas is not None and len(custom_sigmas) >= 2:
                    sigmas = torch.tensor([float(s) for s in custom_sigmas], dtype=torch.float32)
                elif pi_contract is not None:
                    from .pi_h3 import build_pi_h3_sigmas

                    sigmas = build_pi_h3_sigmas(
                        model_patcher.get_model_object("model_sampling"),
                        steps=int(steps),
                        min_raw_t=0.0,
                        max_raw_t=1.0,
                        final_step_size_scale=float(pi_h3_final_step_scale),
                    )
                else:
                    sigmas = BasicScheduler.execute(model_patcher, scheduler_name, int(steps), 1.0)[0]
                sampler = KSamplerSelect.execute(sampler_name)[0]
                noise = RandomNoise.execute(int(seed))[0]
                guider = BasicGuider.execute(model_patcher, conditioning)[0]
                if step_callback is None:
                    out_latent, _ = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent)
                else:
                    import comfy.model_management
                    import comfy.sample
                    import comfy.utils
                    import latent_preview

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
                    base_cb = latent_preview.prepare_callback(guider.model_patcher, sigmas.shape[-1] - 1, x0_output)

                    def _wrapped_cb(step: int, x0: Any, x: Any, total_steps: int) -> None:
                        base_cb(step, x0, x, total_steps)
                        try:
                            step_callback(int(step), x0, x, int(total_steps))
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
                    out_latent = latent_d.copy()
                    out_latent.pop("downscale_ratio_spacial", None)
                    out_latent.pop("downscale_ratio_temporal", None)
                    out_latent["samples"] = samples
                if cache_handle is not None:
                    st = cache_handle.stats
                    cache_skipped = st.steps_cached
                    cache_total = st.steps_total
            finally:
                try:
                    if dwd_loaded and not self.resident:
                        self._clear_vram(discard_models=True, owned_model_ids={id(h) for h in dwd_loaded},
                                         runtime=self.runtime)
                finally:
                    leases.close()
                if pi_h3_adapter is not None:
                    from .pi_h3 import restore_pi_h3_materialized_patches

                    restore_pi_h3_materialized_patches(model_patcher)
            alloc_mb = self.runtime.max_memory_allocated(self.device) / (1024**2)
            res_mb = self.runtime.max_memory_reserved(self.device) / (1024**2)
            return out_latent, pi_contract, eff_steps, cache_skipped, cache_total, alloc_mb, res_mb
        finally:
            del guider, noise, sampler, sigmas, blocks, blocks_raw, leases, streamer, sage_handle, cache_handle, dm, model_patcher
            if not self.resident:
                self._clear_vram(
                    discard_models=True,
                    drop_cache_paths=[unet_p],
                    owned_model_ids=set(self._owned_model_ids),
                    runtime=self.runtime,
                )

    @torch.no_grad()
    def generate(
        self,
        *,
        unet_path: str | Path,
        prompt: str,
        output_mp4: str | Path,
        first_frame: str | Path | None = None,
        last_frame: str | Path | None = None,
        task: str = "fl2va",
        ref_images: Sequence[str | Path] | None = None,
        ref_videos: Sequence[str | Path] | None = None,
        include_ref_video_audio: bool = True,
        ref_audios: Sequence[str | Path] | None = None,
        ref_image_size: str = "match",
        width: int = 1024,
        height: int = 576,
        length: int = 124,
        steps: int = 20,
        sampler_name: str = "euler",
        scheduler_name: str = "simple",
        seed: int = 9202,
        clip_name: str = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        clip_path: str | Path | None = None,
        video_vae_name: str = "minimax_h3_video_vae_fp16.safetensors",
        video_vae_path: str | Path | None = None,
        audio_vae_name: str = "minimax_h3_audio_vae_fp32.safetensors",
        fast_video_vae_path: str | Path | None = None,
        pruned_loader: bool = True,
        keep_gpu_blocks: int | str | None = None,
        mlp_chunk_size: int | None = None,
        runtime_paradigm: str | None = None,
        sage_fp8_attention: bool = False,
        step_cache_thresh: float = 0.0,
        step_cache_warmup: int = 4,
        step_cache_tail: int = 3,
        step_cache_max_skips: int = 2,
        step_cache_mode: str = "residual_k0",
        step_cache_video_damping: float = 0.0,
        step_cache_audio_damping: float = 0.25,
        step_cache_offload_to_cpu: bool | None = None,
        parallel_workers: int = 8,
        ffmpeg_preset: str = "slow",
        custom_sigmas: Sequence[float] | None = None,
        regen_unet_path: str | Path | None = None,
        latent_upscaler_path: str | Path | None = None,
        regen_width: int = 1920,
        regen_height: int = 1080,
        regen_seed: int | None = None,
        regen_sigmas: Sequence[float] | None = None,
        pi_h3_adapter: str | Path | None = None,
        pi_h3_strength: float = 1.0,
        pi_h3_dwd: bool = True,
        pi_h3_final_step_scale: float = 0.5,
        pi_h3_skip_mismatched_lora: bool = False,
        step_callback: Callable[[int, Any, Any, int], None] | None = None,
        stage_callback: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> DenseGenerationResult:
        self._bootstrap()

        import folder_paths
        import nodes
        from comfy_extras.nodes_audio import vae_decode_audio
        import comfy_extras.nodes_minimax_h3 as _h3_nodes

        MiniMaxH3ImageToVideo = _h3_nodes.MiniMaxH3ImageToVideo
        MiniMaxH3ReferenceToVideo = _h3_nodes.MiniMaxH3ReferenceToVideo
        _empty_av_latent_fn = getattr(_h3_nodes, "_empty_av_latent", None)
        from ..conditioning_cache import build_conditioning_cache_key, fingerprint_file
        from ..uma import resolve_runtime_policy

        ref_imgs_list = _normalize_path_list(ref_images)
        ref_vids_list = _normalize_path_list(ref_videos)
        ref_auds_list = _normalize_path_list(ref_audios)
        if len(ref_vids_list) > 3:
            raise ValueError(
                f"MiniMax H3 Ref2VA supports at most 3 reference videos (--ref-video), got {len(ref_vids_list)}. / "
                f"MiniMax H3 Ref2VA 最多支持 3 个参考视频 (--ref-video)，当前传入 {len(ref_vids_list)} 个。"
            )
        eff_task = str(task or "fl2va").strip().lower()
        if ref_imgs_list or ref_vids_list or ref_auds_list:
            eff_task = "ref2va"
        if eff_task == "ref2va" and not ref_imgs_list and not ref_vids_list and not ref_auds_list:
            raise ValueError(
                "Ref2VA task requires at least one reference image (--ref-image <path>, repeatable for <Picture 1..N>), "
                "reference video (--ref-video <path>, repeatable for <Video 1..3>), "
                "or reference audio (--ref-audio <path>). / "
                "Ref2VA 模式至少需要提供一个参考图 (--ref-image)、参考视频 (--ref-video) 或参考音频 (--ref-audio)。"
            )

        is_acc = self.runtime.is_available() and self.runtime.backend_name in ("cuda", "rocm")
        if runtime_paradigm is not None or is_acc:
            policy = resolve_runtime_policy(self.device_index, override_paradigm=runtime_paradigm)
        else:
            policy = resolve_runtime_policy(0, override_paradigm="discrete_offload")
        if policy.paradigm == "uma_resident" and not policy.sequence_chunked_mlp and mlp_chunk_size is None:
            eff_chunk_size = 0
        elif self.vram_budget_gb >= 32.0 and mlp_chunk_size is None:
            eff_chunk_size = 0
        else:
            eff_chunk_size = 16384 if mlp_chunk_size is None else int(mlp_chunk_size)

        self.runtime.reset_peak_memory_stats(self.device)
        t_all0 = time.perf_counter()
        if stage_callback is not None:
            try:
                stage_callback("encode", {"task": eff_task, "width": int(width), "height": int(height), "frames": int(length)})
            except Exception:
                pass

        def _resolve_model_file(folder: str, name: str | Path | None) -> Path | None:
            if not name:
                return None
            cand = Path(name)
            if cand.is_absolute() and cand.exists():
                return cand
            try:
                p = folder_paths.get_full_path(folder, str(name))
                return Path(p) if p else None
            except Exception:
                return None

        clip_file = Path(clip_path).resolve() if clip_path else _resolve_model_file("text_encoders", clip_name)
        std_vae_file = Path(video_vae_path).resolve() if video_vae_path else _resolve_model_file("vae", video_vae_name)
        audio_vae_file = _resolve_model_file("vae", audio_vae_name)

        from .text_encoder import LightweightPlatoClipProxy, Stage1EncodeConfig, enforce_stage1_mode_policy

        te_mode = str(self.text_encoder_mode)
        if te_mode not in ("fidelity_32b", "lightweight_plato"):
            raise ValueError(f"Unsupported text_encoder_mode={te_mode!r}; expected 'fidelity_32b' or 'lightweight_plato'.")
        s1_cfg = Stage1EncodeConfig(
            mode=te_mode,  # type: ignore[arg-type]
            preserve_fidelity=bool(self.preserve_fidelity),
            clip_path=clip_file,
            donor_model_path=self.donor_model_path,
            projection_path=self.projection_path,
            mlp_act=self.projection_mlp_act,  # type: ignore[arg-type]
            weight_quant=self.weight_quant,  # type: ignore[arg-type]
            vram_budget_gib=float(self.stage1_vram_budget_gb or self.vram_budget_gb),
            ram_budget_gib=(
                getattr(self.budget_contract, "ram_budget_gib", None)
                if self.budget_contract is not None
                else None
            ),
            device=self.device,
        )
        if self.strict_admission or self.budget_contract is not None or (te_mode == "fidelity_32b" and self.preserve_fidelity):
            if self.strict_admission:
                enforce_stage1_mode_policy(s1_cfg, contract=self.budget_contract)

        # Stage 1: Qwen3-VL text/vision encode + keyframe/ref VAE encode (with bounded CPU LRU cache reuse)
        t1 = time.perf_counter()
        cond_cache_hit = False
        cond_cache_key: str | None = None
        cached_stage1: Any | None = None
        if self.conditioning_cache is not None:
            enc_id = (
                fingerprint_file(clip_file)
                if te_mode == "fidelity_32b"
                else f"{fingerprint_file(self.donor_model_path)}|{fingerprint_file(self.projection_path)}"
            )
            media_fps: list[str] = []
            if first_frame is not None:
                media_fps.append(f"ff:{fingerprint_file(first_frame)}")
            if last_frame is not None:
                media_fps.append(f"lf:{fingerprint_file(last_frame)}")
            media_fps.extend(f"img:{fingerprint_file(p)}" for p in ref_imgs_list)
            media_fps.extend(f"vid:{fingerprint_file(p)}" for p in ref_vids_list)
            media_fps.extend(f"aud:{fingerprint_file(p)}" for p in ref_auds_list)
            cond_cache_key = build_conditioning_cache_key(
                encoder_identity=enc_id,
                prompt=prompt,
                ref_media_fingerprints=media_fps,
                quant_and_precision=f"{te_mode}|pf={self.preserve_fidelity}|wq={self.weight_quant}|act={self.projection_mlp_act}",
                conditioning_cfg={
                    "task": eff_task,
                    "width": int(width),
                    "height": int(height),
                    "length": int(length),
                    "ref_image_size": str(ref_image_size),
                    "include_ref_video_audio": bool(include_ref_video_audio),
                    "std_vae": fingerprint_file(std_vae_file),
                    "aud_vae": fingerprint_file(audio_vae_file) if (ref_auds_list or ref_vids_list) else "none",
                    "has_regen": bool(regen_unet_path is not None),
                },
            )
            cached_stage1 = self.conditioning_cache.get(cond_cache_key)

        if cached_stage1 is not None and _empty_av_latent_fn is not None:
            positive, regen_positive = cached_stage1
            latent, _ = _empty_av_latent_fn(int(width), int(height), int(length))
            s1_alloc_mb = 0.0
            s1_res_mb = 0.0
            cond_cache_hit = True
        else:
            if not self.resident:
                self._clear_vram(discard_models=True, owned_model_ids=set(self._owned_model_ids), runtime=self.runtime)
                s1_reserve = resolve_stage_reserve_vram_gb(
                    self._total_vram_gb,
                    self.vram_budget_gb,
                    stage=1,
                    stage1_vram_budget_gb=self.stage1_vram_budget_gb,
                    runtime_paradigm=policy.paradigm,
                )
                _apply_comfy_reserve_vram_gb(s1_reserve)
            self.runtime.reset_peak_memory_stats(self.device)
            try:
                if te_mode == "lightweight_plato":
                    clip = LightweightPlatoClipProxy(s1_cfg)
                else:
                    clip = self._get_clip(clip_name, clip_path=clip_path)
                    if not self.resident and clip_file is not None:
                        from .loader import _should_drop_page_cache
                        from ..pinned_memory import fadvise_dontneed

                        if _should_drop_page_cache(clip_file):
                            fadvise_dontneed(clip_file)
                video_vae = self._get_std_video_vae(video_vae_name, video_vae_path=video_vae_path)
                if not self.resident and std_vae_file is not None:
                    from .loader import _should_drop_page_cache
                    from ..pinned_memory import fadvise_dontneed

                    if _should_drop_page_cache(std_vae_file):
                        fadvise_dontneed(std_vae_file)
                if eff_task == "ref2va":
                    ref_img_map = {f"ref_image_{i + 1}": _load_image_tensor_raw(p) for i, p in enumerate(ref_imgs_list)}
                    aligned_len = _align_h3_target_frame_count(length)
                    ref_vid_map: dict[str, torch.Tensor] = {}
                    ref_vid_aud_map: dict[str, dict[str, Any]] = {}
                    for i, p in enumerate(ref_vids_list):
                        v_frames, v_aud = _load_video_tensor_and_audio(
                            p,
                            target_fps=24,
                            target_sr=32000,
                            max_frames=aligned_len,
                            include_audio=bool(include_ref_video_audio),
                            align_h3_grid=True,
                        )
                        idx = i + 1
                        ref_vid_map[f"ref_video_{idx}"] = v_frames
                        if v_aud is not None:
                            ref_vid_aud_map[f"ref_video_audio_{idx}"] = v_aud
                    ref_aud_map = {f"ref_audio_{i + 1}": _load_audio_tensor_dict(p) for i, p in enumerate(ref_auds_list)}
                    s1_audio_vae = self._get_audio_vae(audio_vae_name) if (ref_aud_map or ref_vid_aud_map) else None
                    positive, latent = MiniMaxH3ReferenceToVideo.execute(
                        clip,
                        prompt,
                        width,
                        height,
                        length,
                        ref_image_size=str(ref_image_size),
                        vae=video_vae,
                        audio_vae=s1_audio_vae,
                        ref_images=ref_img_map or None,
                        ref_videos=ref_vid_map or None,
                        ref_video_audios=ref_vid_aud_map or None,
                        ref_audios=ref_aud_map or None,
                    )
                    del ref_img_map, ref_vid_map, ref_vid_aud_map, ref_aud_map
                    if "v_frames" in locals():
                        del v_frames
                    if "v_aud" in locals():
                        del v_aud
                    if not self.resident and s1_audio_vae is not None:
                        del s1_audio_vae
                else:
                    ff_t = _prepare_image_tensor(first_frame, width, height) if first_frame is not None else None
                    lf_t = _prepare_image_tensor(last_frame, width, height) if last_frame is not None else None
                    positive, latent = MiniMaxH3ImageToVideo.execute(
                        clip, video_vae, prompt, width, height, length, first_frame=ff_t, last_frame=lf_t
                    )
                    del ff_t, lf_t
                regen_positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=[])) if regen_unet_path is not None else None
                if self.conditioning_cache is not None and cond_cache_key is not None:
                    self.conditioning_cache.put(cond_cache_key, (positive, regen_positive))
                s1_alloc_mb = self.runtime.max_memory_allocated(self.device) / (1024**2)
                s1_res_mb = self.runtime.max_memory_reserved(self.device) / (1024**2)
            finally:
                if not self.resident:
                    _apply_comfy_reserve_vram_gb(
                        resolve_stage_reserve_vram_gb(
                            self._total_vram_gb,
                            self.vram_budget_gb,
                            stage=2,
                            runtime_paradigm=policy.paradigm,
                        )
                    )
            if not self.resident:
                del clip, video_vae
                s1_drop = [p for p in (clip_file, std_vae_file) if p is not None]
                if eff_task == "ref2va" and ref_auds_list and audio_vae_file is not None:
                    s1_drop.append(audio_vae_file)
                self._clear_vram(
                    discard_models=True,
                    drop_cache_paths=s1_drop,
                    owned_model_ids=set(self._owned_model_ids),
                    runtime=self.runtime,
                )
        s1_time = time.perf_counter() - t1

        # Stage 2: Load Pruned+SVDQuant UNET cleanly and denoise (+ optional 2-stage LatentUpscaler + Regen2K refine)
        t2 = time.perf_counter()
        if stage_callback is not None:
            try:
                stage_callback("denoise", {"steps": int(steps), "width": int(width), "height": int(height), "frames": int(length)})
            except Exception:
                pass
        unet_p = self._resolve_asset_path(
            unet_path,
            subdirs=("diffusion_models", "diffusion_models_pruned"),
            folder_key="diffusion_models",
        )
        two_stage_regen = regen_unet_path is not None
        out_latent, pi_contract, eff_steps, cache_skipped, cache_total, s2_alloc_mb, s2_res_mb = self._run_dit_stage(
            unet_p=unet_p,
            pruned_loader=pruned_loader,
            parallel_workers=parallel_workers,
            policy=policy,
            eff_chunk_size=eff_chunk_size,
            keep_gpu_blocks=keep_gpu_blocks,
            conditioning=positive,
            latent=latent,
            seed=int(seed),
            steps=int(steps),
            sampler_name=sampler_name,
            scheduler_name=scheduler_name,
            custom_sigmas=None if two_stage_regen else custom_sigmas,
            width=int(width),
            height=int(height),
            length=int(length),
            sage_fp8_attention=sage_fp8_attention,
            step_cache_thresh=step_cache_thresh,
            step_cache_warmup=step_cache_warmup,
            step_cache_tail=step_cache_tail,
            step_cache_max_skips=step_cache_max_skips,
            step_cache_mode=step_cache_mode,
            step_cache_video_damping=step_cache_video_damping,
            step_cache_audio_damping=step_cache_audio_damping,
            step_cache_offload_to_cpu=step_cache_offload_to_cpu,
            pi_h3_adapter=pi_h3_adapter,
            pi_h3_strength=pi_h3_strength,
            pi_h3_dwd=bool(pi_h3_dwd) and (not two_stage_regen),
            pi_h3_final_step_scale=pi_h3_final_step_scale,
            pi_h3_skip_mismatched_lora=pi_h3_skip_mismatched_lora,
            step_callback=step_callback,
        )
        del positive, latent

        stage1_out_latent = None
        if two_stage_regen:
            stage1_out_latent = out_latent
            upscaler_p = self._resolve_asset_path(
                latent_upscaler_path or "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
                subdirs=("regen_2k/latent_upsampler", "latent_upscale_models"),
                folder_key="latent_upscale_models",
            )
            self.runtime.reset_peak_memory_stats(self.device)
            upscaled_latent, up_w, up_h = _run_latent_upscale_stage(
                upscaler_p,
                stage1_out_latent,
                target_w=int(regen_width),
                target_h=int(regen_height),
                device=self.device,
            )
            s2_up_alloc_mb = self.runtime.max_memory_allocated(self.device) / (1024**2)
            s2_up_res_mb = self.runtime.max_memory_reserved(self.device) / (1024**2)
            if not self.resident:
                self._clear_vram(
                    discard_models=True,
                    drop_cache_paths=[upscaler_p],
                    owned_model_ids=set(self._owned_model_ids),
                    runtime=self.runtime,
                )

            regen_unet_p = self._resolve_asset_path(
                regen_unet_path,
                subdirs=("diffusion_models_pruned", "diffusion_models"),
                folder_key="diffusion_models",
            )
            eff_regen_chunk = (
                16384
                if (policy.paradigm != "uma_resident" and self.vram_budget_gb < 32.0 and mlp_chunk_size is None)
                else eff_chunk_size
            )
            eff_regen_sigmas = (
                regen_sigmas
                if regen_sigmas is not None
                else (custom_sigmas if custom_sigmas is not None else (0.5, 0.3, 0.12, 0.0))
            )
            out_latent, _, eff_steps, cache_skipped, cache_total, s2r_alloc_mb, s2r_res_mb = self._run_dit_stage(
                unet_p=regen_unet_p,
                pruned_loader=pruned_loader,
                parallel_workers=parallel_workers,
                policy=policy,
                eff_chunk_size=eff_regen_chunk,
                keep_gpu_blocks=keep_gpu_blocks,
                conditioning=regen_positive,
                latent=upscaled_latent,
                seed=int(regen_seed if regen_seed is not None else seed),
                steps=len(eff_regen_sigmas) - 1,
                sampler_name=sampler_name,
                scheduler_name=scheduler_name,
                custom_sigmas=eff_regen_sigmas,
                width=up_w,
                height=up_h,
                length=int(length),
                sage_fp8_attention=sage_fp8_attention,
                step_cache_thresh=0.0,
                step_cache_warmup=step_cache_warmup,
                step_cache_tail=step_cache_tail,
                step_cache_max_skips=step_cache_max_skips,
                step_callback=step_callback,
            )
            del upscaled_latent, regen_positive
            s2_alloc_mb = max(s2_alloc_mb, s2_up_alloc_mb, s2r_alloc_mb)
            s2_res_mb = max(s2_res_mb, s2_up_res_mb, s2r_res_mb)
        s2_time = time.perf_counter() - t2

        # Stage 3: Video VAE decode (DWD pixel head, Fast 24L, custom H3-VAE-MT, or Std 36L) + Audio VAE decode -> mux MP4
        t3 = time.perf_counter()
        if stage_callback is not None:
            try:
                stage_callback("decode", {"two_stage_regen": bool(two_stage_regen)})
            except Exception:
                pass
        self.runtime.reset_peak_memory_stats(self.device)
        used_dwd = False
        images = None
        if (not two_stage_regen) and pi_contract is not None and bool(pi_h3_dwd) and pi_contract.is_dwd:
            from .pi_h3 import decode_pi_h3_video_pixels

            try:
                images, used_dwd = decode_pi_h3_video_pixels(out_latent, comfyui_root=self.comfyui_root)
            except torch.OutOfMemoryError:
                raise
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    raise
                used_dwd = False
        if not used_dwd:
            dec_vae = self._get_decode_video_vae(video_vae_name, fast_video_vae_path, video_vae_path=video_vae_path)
            images = nodes.VAEDecode().decode(dec_vae, out_latent)[0]
        assert images is not None
        if two_stage_regen:
            images = _center_crop_frames_hw(images, int(regen_width), int(regen_height))
        frames_u8 = (torch.clamp(images, 0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
        del images
        if not self.resident and not used_dwd:
            del dec_vae
            dec_file = Path(fast_video_vae_path) if fast_video_vae_path is not None else std_vae_file
            self._clear_vram(
                discard_models=True,
                drop_cache_paths=[dec_file] if dec_file is not None else (),
                owned_model_ids=set(self._owned_model_ids),
                runtime=self.runtime,
            )

        audio_vae = self._get_audio_vae(audio_vae_name)
        audio_out = vae_decode_audio(audio_vae, stage1_out_latent if stage1_out_latent is not None else out_latent)
        waveform = audio_out["waveform"][0].detach().float().cpu().numpy()
        sr = int(audio_out["sample_rate"])
        s3_alloc_mb = self.runtime.max_memory_allocated(self.device) / (1024**2)
        s3_res_mb = self.runtime.max_memory_reserved(self.device) / (1024**2)
        del audio_out, out_latent, stage1_out_latent
        if not self.resident:
            del audio_vae
            self._clear_vram(
                discard_models=True,
                drop_cache_paths=[audio_vae_file] if audio_vae_file is not None else (),
                owned_model_ids=set(self._owned_model_ids),
                runtime=self.runtime,
            )

        out_path = Path(output_mp4)
        _mux_mp4(frames_u8, waveform, sr, out_path, fps=24, preset=ffmpeg_preset)
        s3_time = time.perf_counter() - t3
        if stage_callback is not None:
            try:
                stage_callback("complete", {"output_mp4": str(out_path), "total_seconds": round(time.perf_counter() - t_all0, 2)})
            except Exception:
                pass

        return DenseGenerationResult(
            output_mp4=str(out_path),
            width=int(frames_u8.shape[2]),
            height=int(frames_u8.shape[1]),
            frames=int(frames_u8.shape[0]),
            steps=int(eff_steps),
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
            cache_skipped_steps=cache_skipped,
            cache_total_steps=cache_total,
            sage_fp8=bool(sage_fp8_attention),
            resident=bool(self.resident),
            conditioning_cache_hit=cond_cache_hit,
        )

    @torch.no_grad()
    def generate_image(
        self,
        *,
        unet_path: str | Path,
        prompt: str,
        output_png: str | Path,
        ref_images: Sequence[str | Path] | None = None,
        width: int = 1024,
        height: int = 1024,
        steps: int = 20,
        sampler_name: str = "euler",
        scheduler_name: str = "simple",
        seed: int = 9202,
        clip_name: str | None = None,
        clip_path: str | Path | None = None,
        image_vae_name: str | None = None,
        image_vae_path: str | Path | None = None,
        is_ph3: bool = False,
        pruned_loader: bool = True,
        keep_gpu_blocks: int | str | None = None,
        mlp_chunk_size: int | None = None,
        runtime_paradigm: str | None = None,
        sage_fp8_attention: bool = False,
        step_cache_thresh: float = 0.0,
        step_cache_warmup: int = 4,
        step_cache_tail: int = 3,
        step_cache_max_skips: int = 2,
        step_cache_mode: str = "residual_k0",
        step_cache_video_damping: float = 0.0,
        step_cache_audio_damping: float = 0.25,
        step_cache_offload_to_cpu: bool | None = None,
        parallel_workers: int = 8,
    ) -> dict[str, Any]:
        """Stage-isolated or resident MiniMax-H3-Image / P-H3-Image inference producing a PNG image."""
        if is_ph3:
            if not clip_path and not clip_name:
                raise ValueError(
                    "generate_image(is_ph3=True) requires a P-H3 Qwen3-VL-4B text encoder via clip_path or clip_name."
                )
            if not image_vae_path and not image_vae_name:
                raise ValueError(
                    "generate_image(is_ph3=True) requires a P-H3 image VAE via image_vae_path or image_vae_name."
                )
        eff_clip_name = str(clip_name or ("" if is_ph3 else "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"))
        eff_image_vae_name = str(image_vae_name or ("" if is_ph3 else "minimax_h3_image_vae_fp16.safetensors"))
        self._bootstrap()

        import folder_paths
        import nodes
        from comfy_extras.nodes_custom_sampler import BasicGuider, BasicScheduler, KSamplerSelect, RandomNoise, SamplerCustomAdvanced
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning
        from ..uma import resolve_runtime_policy
        from .fast_attention import install_dense_sage_fp8
        from .step_cache import install_dense_step_cache
        from .streaming import install_sequence_chunked_mlp

        is_acc = self.runtime.is_available() and self.runtime.backend_name in ("cuda", "rocm")
        if runtime_paradigm is not None or is_acc:
            policy = resolve_runtime_policy(self.device_index, override_paradigm=runtime_paradigm)
        else:
            policy = resolve_runtime_policy(0, override_paradigm="discrete_offload")
        eff_chunk_size = 0 if (policy.paradigm == "uma_resident" or self.vram_budget_gb >= 32.0) and mlp_chunk_size is None else (16384 if mlp_chunk_size is None else int(mlp_chunk_size))
        self.runtime.reset_peak_memory_stats(self.device)
        t_all0 = time.perf_counter()

        clip_file = Path(clip_path).resolve() if clip_path else None
        vae_file = Path(image_vae_path).resolve() if image_vae_path else None
        ref_imgs = {f"image_{i + 1}": _load_image_tensor_raw(p) for i, p in enumerate(ref_images or ()) if p}

        # Stage 1: Text + optional reference image encode
        t1 = time.perf_counter()
        if not self.resident:
            self._clear_vram(discard_models=True, owned_model_ids=set(self._owned_model_ids), runtime=self.runtime)
            _apply_comfy_reserve_vram_gb(resolve_stage_reserve_vram_gb(self._total_vram_gb, self.vram_budget_gb, stage=1, stage1_vram_budget_gb=self.stage1_vram_budget_gb, runtime_paradigm=policy.paradigm))
        try:
            clip = self._get_clip(eff_clip_name, clip_path=clip_path)
            vae = self._get_std_video_vae(eff_image_vae_name, video_vae_path=image_vae_path)
            if is_ph3:
                from comfy_extras.nodes_minimax_h3 import PH3ImageConditioning

                cond_node = PH3ImageConditioning
            else:
                cond_node = MiniMaxH3ImageConditioning
            positive, latent = cond_node.execute(clip, prompt, int(width), int(height), vae=vae, images=ref_imgs or None)
        finally:
            if not self.resident:
                _apply_comfy_reserve_vram_gb(resolve_stage_reserve_vram_gb(self._total_vram_gb, self.vram_budget_gb, stage=2, runtime_paradigm=policy.paradigm))
        if not self.resident:
            del clip, vae, ref_imgs
            drop = [p for p in (clip_file, vae_file) if p is not None]
            self._clear_vram(
                discard_models=True,
                drop_cache_paths=drop,
                owned_model_ids=set(self._owned_model_ids),
                runtime=self.runtime,
            )
        s1_time = time.perf_counter() - t1

        # Stage 2: Image DiT denoise
        t2 = time.perf_counter()
        unet_p = Path(unet_path)
        if not unet_p.is_absolute():
            unet_p = Path(folder_paths.get_full_path_or_raise("diffusion_models", str(unet_path)))
        from .loader import detect_storage_kind

        eff_parallel_workers = 1 if detect_storage_kind(unet_p) != "non_rotational" else int(parallel_workers)
        model_patcher = self._get_unet(unet_p, pruned_loader=pruned_loader, parallel_workers=eff_parallel_workers, disable_dynamic=policy.offload)
        dm = model_patcher.model.diffusion_model
        from .streaming import _find_block_container

        _, blocks_raw = _find_block_container(dm)
        blocks = blocks_raw if blocks_raw is not None else []
        if blocks and (eff_chunk_size > 0 or any(hasattr(getattr(blocks[0], a, None), "chunk_size") for a in ("mlp", "ffn", "ff", "audio_ff", "img_mlp", "txt_mlp"))):
            install_sequence_chunked_mlp(model_patcher, chunk_size=eff_chunk_size)
        n_blocks = len(blocks)
        unet_size_gib = unet_p.stat().st_size / (1024.0**3) if unet_p.exists() else None
        eff_budget_gb = self.vram_budget_gb
        if not self.resident and self.runtime.backend_name in ("cuda", "rocm") and self.runtime.is_available():
            try:
                free_b, _ = self.runtime.mem_get_info(self.device)
                eff_budget_gb = min(eff_budget_gb, float(free_b) / (1024.0**3) + 0.5)
            except Exception:
                pass
        resolved_keep = resolve_keep_gpu_blocks(
            eff_budget_gb,
            n_blocks,
            keep_gpu_blocks,
            runtime_paradigm=policy.paradigm,
            unet_size_gib=unet_size_gib,
            width=width,
            height=height,
            length=1,
            chunked_mlp=(eff_chunk_size > 0),
        )
        sampling_mp = model_patcher
        if is_ph3:
            from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift

            sampling_mp = self._track_owned(MiniMaxH3SigmaShift.execute(model_patcher, 1.0, 1.0)[0])
        streamer = None
        sage_handle = None
        cache_handle = None
        leases = ExitStack()
        try:
            if policy.offload and resolved_keep < n_blocks:
                streamer = leases.enter_context(_sampling_streamer(sampling_mp, dm, resolved_keep, self.device))
            if sage_fp8_attention:
                sage_handle = install_dense_sage_fp8(sampling_mp)
                leases.callback(sage_handle.uninstall)
            if float(step_cache_thresh) > 0.0:
                eff_offload = (streamer is not None) if step_cache_offload_to_cpu is None else bool(step_cache_offload_to_cpu)
                cache_handle = install_dense_step_cache(
                    sampling_mp,
                    thresh=float(step_cache_thresh),
                    warmup_steps=int(step_cache_warmup),
                    tail_steps=int(step_cache_tail),
                    max_consecutive_skips=int(step_cache_max_skips),
                    total_steps=int(steps),
                    mode=str(step_cache_mode),
                    video_damping=float(step_cache_video_damping),
                    audio_damping=float(step_cache_audio_damping),
                    offload_cache_to_cpu=eff_offload,
                    auto_distilled_guard=True,
                )
                leases.callback(cache_handle.uninstall)
            sigmas = BasicScheduler.execute(sampling_mp, scheduler_name, int(steps), 1.0)[0]
            sampler = KSamplerSelect.execute(sampler_name)[0]
            noise = RandomNoise.execute(int(seed))[0]
            guider = BasicGuider.execute(sampling_mp, positive)[0]
            out_latent, _ = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent)
        finally:
            leases.close()
        if not self.resident:
            del guider, noise, sampler, sigmas, positive, latent, blocks, blocks_raw, leases, streamer, sage_handle, cache_handle, dm, sampling_mp, model_patcher
            self._clear_vram(
                discard_models=True,
                drop_cache_paths=[unet_p],
                owned_model_ids=set(self._owned_model_ids),
                runtime=self.runtime,
            )
        s2_time = time.perf_counter() - t2

        # Stage 3: Image VAE decode (no audio) -> PNG
        t3 = time.perf_counter()
        dec_vae = self._get_std_video_vae(eff_image_vae_name, video_vae_path=image_vae_path)
        images = nodes.VAEDecode().decode(dec_vae, out_latent)[0]
        arr_u8 = (torch.clamp(images[0], 0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
        out_p = Path(output_png)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr_u8).save(out_p)
        if not self.resident:
            del dec_vae, images, out_latent
            self._clear_vram(
                discard_models=True,
                drop_cache_paths=[vae_file] if vae_file else (),
                owned_model_ids=set(self._owned_model_ids),
                runtime=self.runtime,
            )
        s3_time = time.perf_counter() - t3
        return {
            "output_png": str(out_p),
            "width": int(arr_u8.shape[1]),
            "height": int(arr_u8.shape[0]),
            "steps": int(steps),
            "seed": int(seed),
            "stage1_encode_s": round(s1_time, 2),
            "stage2_denoise_s": round(s2_time, 2),
            "stage3_decode_s": round(s3_time, 2),
            "total_seconds": round(time.perf_counter() - t_all0, 2),
        }
