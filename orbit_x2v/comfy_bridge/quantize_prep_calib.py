"""ComfyUI-bridge one-command calibration pack builder for OrbitX2V quantize.

Lives strictly under ``orbit_x2v.comfy_bridge`` so ``orbit_x2v.quantize`` remains
100% ComfyUI-free. Performs zero top-level ``torch`` or ComfyUI imports so
``orbit-x2v quantize prep-calib --dry-run`` runs instantaneously on pure CPU.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any

from ..core.discovery import discover_comfyui_dir, discover_models_dir
from ..quantize.profiles import detect_dit_family
from ..quantize.streaming import read_safetensors_header_cpu

_SUPPORTED_FAMILIES = ("minimax_h3", "ltx25", "wan22", "hunyuan15")
_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
_LTX25_DISTILLED_8_SIGMAS = (1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0)

DEFAULT_DIMS_BY_FAMILY: dict[str, tuple[int, int, int]] = {
    "minimax_h3": (832, 480, 124),
    "ltx25": (768, 448, 65),
    "wan22": (832, 480, 33),
    "hunyuan15": (832, 480, 33),
}

DEFAULT_CLIP_PATTERNS: dict[str, tuple[str, ...]] = {
    "minimax_h3": ("qwen3vl_32b_minimax_h3", "qwen3vl", "minimax_h3"),
    "ltx25": ("gemma4", "gemma", "ltx-2.5", "ltx2.5", "ltx"),
    "wan22": ("umt5", "t5xxl", "wan"),
    "hunyuan15": ("qwen", "llava", "clip_l", "t5xxl", "hunyuan"),
}

DEFAULT_VIDEO_VAE_PATTERNS: dict[str, tuple[str, ...]] = {
    "minimax_h3": ("minimax_h3_video_vae", "h3_video_vae", "h3_vae"),
}

DEFAULT_AUDIO_VAE_PATTERNS: dict[str, tuple[str, ...]] = {
    "ltx25": ("ltx-2.5-audio-vae", "ltx2.5_audio_vae", "ltx_audio_vae", "audio-vae"),
}

DEFAULT_STARTER_SCENES: tuple[dict[str, Any], ...] = (
    {
        "id": "01",
        "name": "pottery_wheel",
        "seed": 4101,
        "prompt": (
            "Warm morning sunlight pours into a quiet pottery workshop as an artisan shapes "
            "wet clay on a spinning ceramic wheel, soft wheel hum, gentle hand-brushing sounds "
            "and calm room ambiance."
        ),
    },
    {
        "id": "02",
        "name": "coffee_steam",
        "seed": 4102,
        "prompt": (
            "Inside a cozy wooden coffee shop, steam rises from a freshly pulled espresso cup "
            "while the espresso machine hisses softly and warm background cafe chatter fills the air."
        ),
    },
    {
        "id": "03",
        "name": "coastal_train",
        "seed": 4103,
        "prompt": (
            "A sleek commuter train glides across a sunlit coastal steel viaduct high above "
            "turquoise waves breaking on dark cliffs, clear ocean wind and rolling rail rumble."
        ),
    },
    {
        "id": "04",
        "name": "glass_terminal",
        "seed": 4104,
        "prompt": (
            "Golden sunrise streams through the glass canopy of a busy rail terminal as commuters "
            "walk beside a parked train, crisp footsteps, soft breeze and a gentle station chime."
        ),
    },
    {
        "id": "05",
        "name": "waiting_room",
        "seed": 4105,
        "prompt": (
            "Camera glides slowly across a calm sunlit station waiting room with wooden benches, "
            "long shadows and drifting dust motes, quiet room reverb and steady clock ticking."
        ),
    },
    {
        "id": "06",
        "name": "vintage_carriage",
        "seed": 4106,
        "prompt": (
            "From inside a moving vintage train carriage looking past softly swaying linen curtains "
            "toward green hills rushing outside the window, rhythmic track clatter and soft hum."
        ),
    },
)


def _slug(text: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(text).strip()).strip("_").lower()
    return cleaned[:48] or fallback


def _tight_cleanup() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _to_cpu_nested(obj: Any) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().contiguous()
    if isinstance(obj, dict):
        return {k: _to_cpu_nested(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_nested(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_nested(v) for v in obj)
    return obj


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _check_excluded(label: str, value: str, exclude_patterns: list[str] | tuple[str, ...]) -> None:
    low = str(value).strip().lower()
    for pat in exclude_patterns:
        p_low = str(pat).strip().lower()
        if p_low and p_low in low:
            raise ValueError(f"Excluded pattern {pat!r} matched {label}: {value!r}")


def resolve_calib_scenes(
    *,
    prompts_file: Path | str | None = None,
    refs_dir: Path | str | None = None,
    num_scenes: int = 4,
    prompt_override: str | None = None,
    exclude_patterns: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Build normalized scene descriptors from a prompts file, refs directory, or starter corpus."""
    excl = [str(x).strip() for x in (exclude_patterns or []) if str(x).strip()]
    scenes: list[dict[str, Any]] = []

    if prompts_file is not None:
        pf = Path(prompts_file)
        if not pf.is_file():
            raise FileNotFoundError(f"Prompts file not found: {pf}")
        raw_text = pf.read_text(encoding="utf-8")
        if pf.suffix.lower() == ".json":
            parsed = json.loads(raw_text)
            if not isinstance(parsed, list) or not parsed:
                raise ValueError(f"JSON prompts file {pf} must contain a non-empty list")
            for idx, entry in enumerate(parsed, start=1):
                if isinstance(entry, str):
                    p_txt = entry.strip()
                    if not p_txt:
                        continue
                    scenes.append(
                        {
                            "id": f"{idx:02d}",
                            "name": f"scene_{idx:02d}",
                            "prompt": p_txt,
                            "negative": "",
                            "seed": 4100 + idx,
                            "ref_image": None,
                        }
                    )
                elif isinstance(entry, dict):
                    p_txt = str(entry.get("prompt", "")).strip()
                    if not p_txt:
                        raise ValueError(f"Entry #{idx} in {pf} is missing a non-empty 'prompt'")
                    sid = _slug(str(entry.get("id", f"{idx:02d}")), f"{idx:02d}")
                    sname = _slug(str(entry.get("name", f"scene_{sid}")), f"scene_{idx:02d}")
                    ref_raw = entry.get("ref_image")
                    ref_p = None
                    if ref_raw:
                        rp = Path(str(ref_raw))
                        if not rp.is_absolute():
                            base_dir = Path(refs_dir) if refs_dir is not None else pf.parent
                            rp = base_dir / rp
                        ref_p = str(rp)
                    scenes.append(
                        {
                            "id": sid,
                            "name": sname,
                            "prompt": p_txt,
                            "negative": str(entry.get("negative", "")).strip(),
                            "seed": int(entry.get("seed", 4100 + idx)),
                            "ref_image": ref_p,
                        }
                    )
                else:
                    raise ValueError(f"Unsupported entry type in {pf} at index {idx}: {type(entry).__name__}")
        else:
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
            if not lines:
                raise ValueError(f"Prompts text file {pf} contains no non-empty prompts")
            for idx, ln in enumerate(lines, start=1):
                scenes.append(
                    {
                        "id": f"{idx:02d}",
                        "name": f"scene_{idx:02d}",
                        "prompt": ln,
                        "negative": "",
                        "seed": 4100 + idx,
                        "ref_image": None,
                    }
                )
    elif refs_dir is not None:
        rd = Path(refs_dir)
        if not rd.is_dir():
            raise FileNotFoundError(f"References directory not found: {rd}")
        imgs = sorted(p for p in rd.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES)
        if not imgs:
            raise FileNotFoundError(f"No reference images ({', '.join(_IMAGE_SUFFIXES)}) found in {rd}")
        limit = max(1, int(num_scenes)) if num_scenes and num_scenes > 0 else len(imgs)
        for idx, img_p in enumerate(imgs[:limit], start=1):
            starter = DEFAULT_STARTER_SCENES[(idx - 1) % len(DEFAULT_STARTER_SCENES)]
            p_txt = str(prompt_override).strip() if prompt_override else str(starter["prompt"])
            scenes.append(
                {
                    "id": f"{idx:02d}",
                    "name": _slug(img_p.stem, f"scene_{idx:02d}"),
                    "prompt": p_txt,
                    "negative": "",
                    "seed": 4100 + idx,
                    "ref_image": str(img_p),
                }
            )
    else:
        limit = max(1, int(num_scenes))
        for idx in range(limit):
            base = DEFAULT_STARTER_SCENES[idx % len(DEFAULT_STARTER_SCENES)]
            p_txt = str(prompt_override).strip() if prompt_override else str(base["prompt"])
            sid = f"{idx + 1:02d}"
            scenes.append(
                {
                    "id": sid,
                    "name": str(base["name"]) if idx < len(DEFAULT_STARTER_SCENES) else f"{base['name']}_{sid}",
                    "prompt": p_txt,
                    "negative": "",
                    "seed": 4101 + idx,
                    "ref_image": None,
                }
            )

    if not scenes:
        raise ValueError("Resolved calibration scene list is empty")
    for sc in scenes:
        _check_excluded("scene id", sc["id"], excl)
        _check_excluded("scene name", sc["name"], excl)
        if sc.get("ref_image"):
            _check_excluded("ref_image", Path(sc["ref_image"]).name, excl)
    return scenes


def _infer_family_and_task(
    src_path: Path | str | None,
    family: str,
    task: str,
    scenes: list[dict[str, Any]],
) -> tuple[str, str]:
    fam = str(family or "auto").strip().lower()
    if fam == "auto":
        if src_path is None:
            raise ValueError("Provide a source checkpoint path or specify --family explicitly")
        hdr, _meta = read_safetensors_header_cpu(src_path)
        fam = detect_dit_family(hdr)
        if fam not in _SUPPORTED_FAMILIES:
            raise ValueError(
                f"Could not auto-detect supported DiT family from {src_path} (got {fam!r}); "
                f"expected one of {_SUPPORTED_FAMILIES}"
            )
    elif fam not in _SUPPORTED_FAMILIES:
        raise ValueError(f"Unsupported family {fam!r}; expected one of {_SUPPORTED_FAMILIES}")

    tsk = str(task or "auto").strip().lower()
    has_refs = any(bool(s.get("ref_image")) for s in scenes)
    if tsk == "auto":
        if fam == "minimax_h3":
            tsk = "ref2va" if has_refs else "t2va"
        elif fam == "ltx25":
            tsk = "t2va"
        else:
            tsk = "t2v"

    if fam == "minimax_h3" and tsk not in ("t2va", "fl2va", "ref2va"):
        raise ValueError(f"MiniMax-H3 prep-calib supports task in (t2va, fl2va, ref2va), got {tsk!r}")
    if fam == "minimax_h3" and tsk in ("fl2va", "ref2va") and not all(bool(s.get("ref_image")) for s in scenes):
        raise ValueError(f"MiniMax-H3 task={tsk!r} requires a reference image for every scene (pass --refs-dir or JSON ref_image)")
    return fam, tsk


def _expected_pack_filename(family: str, task: str, idx: int, scene: dict[str, Any]) -> str:
    if family == "minimax_h3":
        return f"{task}_scene_{scene['id']}_cond.pt"
    return f"calib_{idx:02d}_{scene['name']}.pt"


def _build_next_command(src_path: Path | str | None, out_dir: Path, family: str, task: str) -> str:
    src_disp = str(src_path) if src_path is not None else "model.safetensors"
    parts = [
        "orbit-x2v",
        "quantize",
        "run",
        src_disp,
        "-o",
        "out_w4a8_ldlq.safetensors",
        "--solver",
        "convrot_ldlq",
        "--format",
        "hybrid_w6",
        "--calib-dir",
        str(out_dir),
    ]
    if family == "minimax_h3":
        parts.extend(["--task", task])
    parts.append("--resume")
    return " ".join(shlex.quote(p) for p in parts)


def _parse_sigmas_arg(sigmas_arg: str | None, family: str) -> list[float] | None:
    raw = str(sigmas_arg or "auto").strip().lower()
    if raw in ("", "none"):
        return None
    if raw == "auto":
        return list(_LTX25_DISTILLED_8_SIGMAS) if family == "ltx25" else None
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if len(vals) < 2:
        raise ValueError(f"--sigmas must contain at least 2 comma-separated floats, got {sigmas_arg!r}")
    return vals


def plan_calib_prep(
    src_path: Path | str | None,
    out_dir: Path | str,
    *,
    family: str = "auto",
    task: str = "auto",
    prompts_file: Path | str | None = None,
    refs_dir: Path | str | None = None,
    num_scenes: int = 4,
    prompt_override: str | None = None,
    exclude_patterns: list[str] | tuple[str, ...] | None = None,
    width: int | None = None,
    height: int | None = None,
    frames: int | None = None,
    fps: float = 24.0,
    cfg: float = 1.0,
    sigmas: str | None = "auto",
) -> dict[str, Any]:
    """Pure-CPU plan for ``orbit-x2v quantize prep-calib`` (zero ``torch`` / ComfyUI import)."""
    out_p = Path(out_dir)
    scenes = resolve_calib_scenes(
        prompts_file=prompts_file,
        refs_dir=refs_dir,
        num_scenes=num_scenes,
        prompt_override=prompt_override,
        exclude_patterns=exclude_patterns,
    )
    fam, tsk = _infer_family_and_task(src_path, family, task, scenes)
    def_w, def_h, def_f = DEFAULT_DIMS_BY_FAMILY[fam]
    eff_w = int(width) if width is not None else def_w
    eff_h = int(height) if height is not None else def_h
    eff_f = int(frames) if frames is not None else def_f
    eff_sigmas = _parse_sigmas_arg(sigmas, fam)
    planned_files = [
        str(out_p / _expected_pack_filename(fam, tsk, i, sc))
        for i, sc in enumerate(scenes, start=1)
    ]
    return {
        "ok": True,
        "dry_run": True,
        "src": str(src_path) if src_path is not None else None,
        "out_dir": str(out_p),
        "family": fam,
        "task": tsk,
        "width": eff_w,
        "height": eff_h,
        "frames": eff_f,
        "fps": float(fps),
        "cfg": float(cfg),
        "sigmas": eff_sigmas,
        "num_scenes": len(scenes),
        "planned_files": planned_files,
        "scenes": scenes,
        "next_command": _build_next_command(src_path, out_p, fam, tsk),
    }


def bootstrap_comfy_environment(
    comfyui_dir: Path | str | None = None,
    models_dir: Path | str | None = None,
) -> tuple[Path, Path | None]:
    """Discover and bootstrap ComfyUI + ``folder_paths`` for calibration commands."""
    c_str = discover_comfyui_dir(comfyui_dir)
    if not c_str:
        raise FileNotFoundError(
            "ComfyUI directory not found. Set ORBIT_COMFYUI_DIR or pass --comfyui-dir /path/to/ComfyUI "
            "(note: zero-calibration `--solver rtn` / `--solver nvfp4_rtn` does not require ComfyUI)."
        )
    c_path = Path(c_str).resolve()
    c_root = str(c_path)
    if c_root not in sys.path:
        sys.path.insert(0, c_root)

    m_str = discover_models_dir(models_dir)
    m_path = Path(m_str).resolve() if m_str else None
    if m_path is not None:
        import folder_paths

        cat_map = {
            "diffusion_models": [m_path / "diffusion_models"],
            "text_encoders": [m_path / "text_encoders", m_path / "clip"],
            "clip": [m_path / "clip", m_path / "text_encoders"],
            "vae": [m_path / "vae"],
            "checkpoints": [m_path / "checkpoints", m_path / "vae"],
        }
        for cat, dirs in cat_map.items():
            for d in dirs:
                if d.is_dir():
                    folder_paths.add_model_folder_path(cat, str(d))
    return c_path, m_path


def auto_select_model_file(
    category: str,
    explicit: str | None,
    patterns: tuple[str, ...],
) -> str:
    """Resolve an explicit filename/path or auto-match the first candidate in ComfyUI ``folder_paths``."""
    import folder_paths

    if explicit:
        ep = Path(explicit).expanduser()
        if ep.is_file():
            folder_paths.add_model_folder_path(category, str(ep.parent.resolve()))
            return ep.name
        return str(explicit)

    candidates = sorted(folder_paths.get_filename_list(category))
    for pat in patterns:
        p_low = pat.lower()
        for name in candidates:
            if p_low in name.lower():
                return name
    raise FileNotFoundError(
        f"No matching file for category {category!r} (patterns={list(patterns)}). "
        f"Discovered candidates: {candidates[:20]}. Pass an explicit filename/path or --models-dir."
    )


def _load_image_tensor(path: Path) -> Any:
    import numpy as np
    import torch
    from PIL import Image

    im = Image.open(path).convert("RGB")
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).unsqueeze(0)


def _encode_minimax_h3(
    scenes: list[dict[str, Any]],
    out_p: Path,
    *,
    task: str,
    width: int,
    height: int,
    frames: int,
    clip_name: str | None,
    video_vae: str | None,
    skip_existing: bool,
) -> tuple[list[str], list[str]]:
    import torch
    import comfy.model_management as mm
    import nodes as comfy_nodes
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3ReferenceToVideo

    eff_clip = auto_select_model_file("text_encoders", clip_name, DEFAULT_CLIP_PATTERNS["minimax_h3"])
    eff_vvae = auto_select_model_file("vae", video_vae, DEFAULT_VIDEO_VAE_PATTERNS["minimax_h3"])
    written: list[str] = []
    skipped: list[str] = []

    pending: list[tuple[int, dict[str, Any], Path]] = []
    for idx, sc in enumerate(scenes, start=1):
        out_pt = out_p / _expected_pack_filename("minimax_h3", task, idx, sc)
        if skip_existing and out_pt.is_file():
            skipped.append(str(out_pt))
            continue
        pending.append((idx, sc, out_pt))
    if not pending:
        return written, skipped

    clip_obj = None
    vvae = None
    try:
        with torch.inference_mode():
            clip_obj = comfy_nodes.CLIPLoader().load_clip(eff_clip, type="minimax_h3")[0]
            vvae = comfy_nodes.VAELoader().load_vae(eff_vvae)[0]
            for _idx, sc, out_pt in pending:
                prompt = str(sc["prompt"])
                if task == "ref2va":
                    img_t = _load_image_tensor(Path(str(sc["ref_image"])))
                    cond, lat = MiniMaxH3ReferenceToVideo.execute(
                        clip=clip_obj,
                        vae=vvae,
                        prompt=prompt,
                        width=width,
                        height=height,
                        length=frames,
                        ref_image_size="match",
                        ref_images={"ref_image_1": img_t},
                    )
                elif task == "fl2va":
                    img_t = _load_image_tensor(Path(str(sc["ref_image"])))
                    cond, lat = MiniMaxH3ImageToVideo.execute(
                        clip=clip_obj,
                        vae=vvae,
                        prompt=prompt,
                        width=width,
                        height=height,
                        length=frames,
                        first_frame=img_t,
                    )
                else:
                    cond, lat = MiniMaxH3ImageToVideo.execute(
                        clip=clip_obj,
                        vae=vvae,
                        prompt=prompt,
                        width=width,
                        height=height,
                        length=frames,
                    )
                _atomic_torch_save(
                    out_pt,
                    {
                        "cond": _to_cpu_nested(cond),
                        "latent": _to_cpu_nested(lat),
                        "task": task,
                        "scene_id": sc["id"],
                        "ref": Path(str(sc["ref_image"])).name if sc.get("ref_image") else None,
                    },
                )
                written.append(str(out_pt))
    finally:
        del clip_obj, vvae
        mm.unload_all_models()
        mm.soft_empty_cache()
        _tight_cleanup()
    return written, skipped


def _encode_ltx25(
    scenes: list[dict[str, Any]],
    out_p: Path,
    *,
    width: int,
    height: int,
    frames: int,
    fps: float,
    cfg: float,
    sigmas: list[float] | None,
    clip_name: str | None,
    audio_vae: str | None,
    skip_existing: bool,
) -> tuple[list[str], list[str]]:
    import torch
    import comfy.model_management as mm
    import nodes as comfy_nodes
    from comfy_extras.nodes_lt import EmptyLTXVLatentVideo, LTXVConditioning
    from comfy_extras.nodes_lt_audio import LTXVAudioVAELoader, LTXVEmptyLatentAudio

    eff_clip = auto_select_model_file("text_encoders", clip_name, DEFAULT_CLIP_PATTERNS["ltx25"])
    eff_avae = auto_select_model_file("checkpoints", audio_vae, DEFAULT_AUDIO_VAE_PATTERNS["ltx25"])
    written: list[str] = []
    skipped: list[str] = []

    pending: list[tuple[int, dict[str, Any], Path]] = []
    for idx, sc in enumerate(scenes, start=1):
        out_pt = out_p / _expected_pack_filename("ltx25", "t2va", idx, sc)
        if skip_existing and out_pt.is_file():
            skipped.append(str(out_pt))
            continue
        pending.append((idx, sc, out_pt))
    if not pending:
        return written, skipped

    encoded_pos: dict[str, Any] = {}
    encoded_neg: dict[str, Any] = {}
    clip_obj = None
    try:
        with torch.inference_mode():
            clip_obj = comfy_nodes.CLIPLoader().load_clip(eff_clip, type="ltxv")[0]
            for _idx, sc, _out_pt in pending:
                pos_raw = clip_obj.encode_from_tokens_scheduled(clip_obj.tokenize(sc["prompt"]))
                neg_txt = str(sc.get("negative") or "")
                neg_raw = clip_obj.encode_from_tokens_scheduled(clip_obj.tokenize(neg_txt)) if cfg != 1.0 else pos_raw
                pos, neg = LTXVConditioning.execute(pos_raw, neg_raw, frame_rate=float(fps))
                encoded_pos[sc["id"]] = _to_cpu_nested(pos)
                if cfg != 1.0:
                    encoded_neg[sc["id"]] = _to_cpu_nested(neg)
    finally:
        del clip_obj
        mm.unload_all_models()
        mm.soft_empty_cache()
        _tight_cleanup()

    sigmas_t = torch.tensor(sigmas, dtype=torch.float32) if sigmas else None
    avae = None
    try:
        with torch.inference_mode():
            avae = LTXVAudioVAELoader.execute(eff_avae)[0]
            for _idx, sc, out_pt in pending:
                vid_lat = EmptyLTXVLatentVideo.execute(
                    width=int(width),
                    height=int(height),
                    length=int(frames),
                    batch_size=1,
                )[0]
                aud_lat = LTXVEmptyLatentAudio.execute(
                    frames_number=int(frames),
                    frame_rate=int(round(fps)),
                    batch_size=1,
                    audio_vae=avae,
                )[0]
                payload: dict[str, Any] = {
                    "positive": encoded_pos[sc["id"]],
                    "video_latent": _to_cpu_nested(vid_lat),
                    "audio_latent": _to_cpu_nested(aud_lat),
                    "av_concat": "ltxv",
                    "cfg": float(cfg),
                    "seed": int(sc["seed"]),
                }
                if cfg != 1.0:
                    payload["negative"] = encoded_neg[sc["id"]]
                if sigmas_t is not None:
                    payload["sigmas"] = sigmas_t.clone()
                _atomic_torch_save(out_pt, payload)
                _ = torch.load(out_pt, map_location="cpu", weights_only=True)
                written.append(str(out_pt))
    finally:
        del avae
        mm.unload_all_models()
        mm.soft_empty_cache()
        _tight_cleanup()
    return written, skipped


def _encode_video_only(
    family: str,
    scenes: list[dict[str, Any]],
    out_p: Path,
    *,
    width: int,
    height: int,
    frames: int,
    cfg: float,
    sigmas: list[float] | None,
    clip_name: str | None,
    clip_type: str | None,
    skip_existing: bool,
) -> tuple[list[str], list[str]]:
    import torch
    import comfy.model_management as mm
    import nodes as comfy_nodes
    from comfy_extras.nodes_hunyuan import EmptyHunyuanLatentVideo

    eff_clip = auto_select_model_file("text_encoders", clip_name, DEFAULT_CLIP_PATTERNS[family])
    eff_type = clip_type or ("wan" if family == "wan22" else "hunyuan_video")
    written: list[str] = []
    skipped: list[str] = []

    pending: list[tuple[int, dict[str, Any], Path]] = []
    for idx, sc in enumerate(scenes, start=1):
        out_pt = out_p / _expected_pack_filename(family, "t2v", idx, sc)
        if skip_existing and out_pt.is_file():
            skipped.append(str(out_pt))
            continue
        pending.append((idx, sc, out_pt))
    if not pending:
        return written, skipped

    encoded_pos: dict[str, Any] = {}
    encoded_neg: dict[str, Any] = {}
    clip_obj = None
    try:
        with torch.inference_mode():
            clip_obj = comfy_nodes.CLIPLoader().load_clip(eff_clip, type=eff_type)[0]
            for _idx, sc, _out_pt in pending:
                pos_raw = clip_obj.encode_from_tokens_scheduled(clip_obj.tokenize(sc["prompt"]))
                encoded_pos[sc["id"]] = _to_cpu_nested(pos_raw)
                if cfg != 1.0:
                    neg_raw = clip_obj.encode_from_tokens_scheduled(clip_obj.tokenize(str(sc.get("negative") or "")))
                    encoded_neg[sc["id"]] = _to_cpu_nested(neg_raw)
    finally:
        del clip_obj
        mm.unload_all_models()
        mm.soft_empty_cache()
        _tight_cleanup()

    sigmas_t = torch.tensor(sigmas, dtype=torch.float32) if sigmas else None
    with torch.inference_mode():
        for _idx, sc, out_pt in pending:
            lat = EmptyHunyuanLatentVideo.execute(
                width=int(width),
                height=int(height),
                length=int(frames),
                batch_size=1,
            )[0]
            payload: dict[str, Any] = {
                "positive": encoded_pos[sc["id"]],
                "latent": _to_cpu_nested(lat),
                "cfg": float(cfg),
                "seed": int(sc["seed"]),
            }
            if cfg != 1.0:
                payload["negative"] = encoded_neg[sc["id"]]
            if sigmas_t is not None:
                payload["sigmas"] = sigmas_t.clone()
            _atomic_torch_save(out_pt, payload)
            _ = torch.load(out_pt, map_location="cpu", weights_only=True)
            written.append(str(out_pt))
    return written, skipped


def prepare_calib_corpus(
    src_path: Path | str | None,
    out_dir: Path | str,
    *,
    family: str = "auto",
    task: str = "auto",
    prompts_file: Path | str | None = None,
    refs_dir: Path | str | None = None,
    num_scenes: int = 4,
    prompt_override: str | None = None,
    exclude_patterns: list[str] | tuple[str, ...] | None = None,
    width: int | None = None,
    height: int | None = None,
    frames: int | None = None,
    fps: float = 24.0,
    cfg: float = 1.0,
    sigmas: str | None = "auto",
    comfyui_dir: Path | str | None = None,
    models_dir: Path | str | None = None,
    clip_name: str | None = None,
    clip_type: str | None = None,
    video_vae: str | None = None,
    audio_vae: str | None = None,
    skip_existing: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Plan or encode calibration ``.pt`` packs ready for ``orbit-x2v quantize run --calib-dir``."""
    plan = plan_calib_prep(
        src_path,
        out_dir,
        family=family,
        task=task,
        prompts_file=prompts_file,
        refs_dir=refs_dir,
        num_scenes=num_scenes,
        prompt_override=prompt_override,
        exclude_patterns=exclude_patterns,
        width=width,
        height=height,
        frames=frames,
        fps=fps,
        cfg=cfg,
        sigmas=sigmas,
    )
    if dry_run:
        return plan

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    c_path, m_path = bootstrap_comfy_environment(comfyui_dir, models_dir)

    fam = str(plan["family"])
    tsk = str(plan["task"])
    if fam == "minimax_h3":
        written, skipped = _encode_minimax_h3(
            plan["scenes"],
            out_p,
            task=tsk,
            width=int(plan["width"]),
            height=int(plan["height"]),
            frames=int(plan["frames"]),
            clip_name=clip_name,
            video_vae=video_vae,
            skip_existing=skip_existing,
        )
    elif fam == "ltx25":
        written, skipped = _encode_ltx25(
            plan["scenes"],
            out_p,
            width=int(plan["width"]),
            height=int(plan["height"]),
            frames=int(plan["frames"]),
            fps=float(plan["fps"]),
            cfg=float(plan["cfg"]),
            sigmas=plan["sigmas"],
            clip_name=clip_name,
            audio_vae=audio_vae,
            skip_existing=skip_existing,
        )
    else:
        written, skipped = _encode_video_only(
            fam,
            plan["scenes"],
            out_p,
            width=int(plan["width"]),
            height=int(plan["height"]),
            frames=int(plan["frames"]),
            cfg=float(plan["cfg"]),
            sigmas=plan["sigmas"],
            clip_name=clip_name,
            clip_type=clip_type,
            skip_existing=skip_existing,
        )

    manifest = {
        **plan,
        "dry_run": False,
        "comfyui_dir": str(c_path),
        "models_dir": str(m_path) if m_path is not None else None,
        "written": written,
        "skipped": skipped,
        "written_count": len(written),
        "skipped_count": len(skipped),
    }
    _atomic_write_json(out_p / "calib_manifest.json", manifest)
    return manifest
