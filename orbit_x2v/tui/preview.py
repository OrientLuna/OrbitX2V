"""Pure NumPy/Pillow latent-to-RGB preview projection and ANSI half-block renderer.

Strictly zero ``torch`` and zero ``comfy`` imports so parent CLI/TUI processes stay lightweight.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np
from PIL import Image


def detect_graphics_protocol(override: str = "auto") -> str:
    """Resolve terminal image protocol: ``'kitty'`` or ``'halfblock'``."""
    mode = str(override or "auto").strip().lower()
    if mode in ("kitty", "halfblock"):
        return mode
    env_override = os.environ.get("ORBIT_TUI_GRAPHICS", "").strip().lower()
    if env_override in ("kitty", "halfblock"):
        return env_override
    if os.environ.get("KITTY_WINDOW_ID"):
        return "kitty"
    term = os.environ.get("TERM", "").lower()
    if any(k in term for k in ("kitty", "ghostty", "wezterm")):
        return "kitty"
    term_prog = os.environ.get("TERM_PROGRAM", "").lower()
    if any(k in term_prog for k in ("kitty", "ghostty", "wezterm", "konsole")):
        return "kitty"
    return "halfblock"


def fit_image_cells(
    img_w: int,
    img_h: int,
    box_cols: int,
    box_rows: int,
    *,
    cell_aspect: float = 2.0,
) -> tuple[int, int, int, int]:
    """Fit an image inside a character box preserving pixel aspect ratio.

    Returns ``(offset_col, offset_row, fit_cols, fit_rows)`` (0-based offsets inside box).
    ``cell_aspect`` is ``cell_height_px / cell_width_px`` (typically ~2.0).
    """
    bc = max(1, int(box_cols))
    br = max(1, int(box_rows))
    if img_w <= 0 or img_h <= 0:
        return 0, 0, bc, br
    ca = max(1.0, float(cell_aspect))
    box_px_w = float(bc)
    box_px_h = float(br) * ca
    scale = min(box_px_w / float(img_w), box_px_h / float(img_h))
    fit_c = max(1, min(bc, int(round(img_w * scale))))
    fit_r = max(1, min(br, int(round((img_h * scale) / ca))))
    off_c = max(0, (bc - fit_c) // 2)
    off_r = max(0, (br - fit_r) // 2)
    return off_c, off_r, fit_c, fit_r


def kitty_clear_sequence(image_id: int | None = None) -> str:
    """Return Kitty Graphics delete APC sequence (silent, ``q=2``)."""
    if image_id is not None:
        return f"\x1b_Ga=d,d=i,i={int(image_id)},q=2\x1b\\"
    return "\x1b_Ga=d,d=A,q=2\x1b\\"


def encode_kitty_png(
    img: Image.Image,
    *,
    cols: int,
    rows: int,
    image_id: int = 1,
    max_width: int = 832,
) -> str:
    """Encode a PIL image as a chunked Kitty Graphics Protocol PNG transmission."""
    rgb = img.convert("RGB")
    if rgb.width > max_width and max_width > 0:
        new_h = max(1, int(round(rgb.height * (max_width / float(rgb.width)))))
        rgb = rgb.resize((int(max_width), new_h), Image.Resampling.LANCZOS)
    bio = io.BytesIO()
    rgb.save(bio, format="PNG", compress_level=3)
    b64 = base64.standard_b64encode(bio.getvalue()).decode("ascii")
    chunk_sz = 4096
    chunks = [b64[i : i + chunk_sz] for i in range(0, len(b64), chunk_sz)] or [""]
    out: list[str] = []
    c = max(1, int(cols))
    r = max(1, int(rows))
    iid = int(image_id)
    for idx, ch in enumerate(chunks):
        more = 1 if idx < (len(chunks) - 1) else 0
        if idx == 0:
            out.append(f"\x1b_Ga=T,f=100,i={iid},q=2,c={c},r={r},C=1,m={more};{ch}\x1b\\")
        else:
            out.append(f"\x1b_Gm={more};{ch}\x1b\\")
    return "".join(out)

# Exact linear preview projections aligned with ComfyUI comfy/latent_formats.py.
# MiniMaxH3Video (24-ch video stream)
_H3_FACTORS = np.array(
    [
        [-0.018555, 0.024344, -0.017536],
        [0.150164, 0.137244, 0.129221],
        [0.027367, -0.050369, -0.208606],
        [-0.000793, -0.164622, -0.323161],
        [-0.048556, 0.013970, -0.074286],
        [0.011740, 0.014172, -0.006906],
        [0.061517, 0.061212, 0.110025],
        [0.035321, 0.086879, 0.110059],
        [-0.017426, 0.002997, 0.035356],
        [0.531539, 0.548819, 0.624404],
        [-0.024968, -0.040234, -0.034302],
        [-0.032549, -0.029096, -0.017221],
        [0.022609, 0.020286, 0.050661],
        [-0.084001, -0.038131, -0.020805],
        [-0.018830, 0.010412, 0.061120],
        [0.020777, 0.011196, -0.030994],
        [-0.008390, -0.012201, -0.025687],
        [-0.013281, -0.002924, 0.006331],
        [0.000260, 0.001833, -0.011038],
        [0.105471, 0.100482, 0.132106],
        [0.016529, 0.015213, 0.009999],
        [-0.014015, -0.017438, -0.019134],
        [-0.033787, -0.009984, -0.019725],
        [0.004224, 0.017284, 0.027196],
    ],
    dtype=np.float32,
)
_H3_BIAS = np.array([0.057426, -0.022078, -0.071449], dtype=np.float32)

# Wan21 / Wan22 (16-ch)
_WAN_FACTORS = np.array(
    [
        [-0.1299, -0.1692, 0.2932],
        [0.0671, 0.0406, 0.0442],
        [0.3568, 0.2548, 0.1747],
        [0.0372, 0.2344, 0.1420],
        [0.0313, 0.0189, -0.0328],
        [0.0296, -0.0956, -0.0665],
        [-0.3477, -0.4059, -0.2925],
        [0.0166, 0.1902, 0.1975],
        [-0.0412, 0.0267, -0.1364],
        [-0.1293, 0.0740, 0.1636],
        [0.0680, 0.3019, 0.1128],
        [0.0032, 0.0581, 0.0639],
        [-0.1251, 0.0927, 0.1699],
        [0.0060, -0.0633, 0.0005],
        [0.3477, 0.2275, 0.2950],
        [0.1984, 0.0913, 0.1861],
    ],
    dtype=np.float32,
)
_WAN_BIAS = np.array([-0.1835, -0.0868, -0.3360], dtype=np.float32)

# HunyuanVideo15 (32-ch)
_HY15_FACTORS = np.array(
    [
        [0.0568, -0.0521, -0.0131],
        [0.0014, 0.0735, 0.0326],
        [0.0186, 0.0531, -0.0138],
        [-0.0031, 0.0051, 0.0288],
        [0.0110, 0.0556, 0.0432],
        [-0.0041, -0.0023, -0.0485],
        [0.0530, 0.0413, 0.0253],
        [0.0283, 0.0251, 0.0339],
        [0.0277, -0.0372, -0.0093],
        [0.0393, 0.0944, 0.1131],
        [0.0020, 0.0251, 0.0037],
        [-0.0017, 0.0012, 0.0234],
        [0.0468, 0.0436, 0.0203],
        [0.0354, 0.0439, -0.0233],
        [0.0090, 0.0123, 0.0346],
        [0.0382, 0.0029, 0.0217],
        [0.0261, -0.0300, 0.0030],
        [-0.0088, -0.0220, -0.0283],
        [-0.0272, -0.0121, -0.0363],
        [-0.0664, -0.0622, 0.0144],
        [0.0414, 0.0479, 0.0529],
        [0.0355, 0.0612, -0.0247],
        [0.0147, 0.0264, 0.0174],
        [0.0438, 0.0038, 0.0542],
        [0.0431, -0.0573, -0.0033],
        [-0.0162, -0.0211, -0.0406],
        [-0.0487, -0.0295, -0.0393],
        [0.0005, -0.0109, 0.0253],
        [0.0296, 0.0591, 0.0353],
        [0.0119, 0.0181, -0.0306],
        [-0.0085, -0.0362, 0.0229],
        [0.0005, -0.0106, 0.0242],
    ],
    dtype=np.float32,
)
_HY15_BIAS = np.array([0.0456, -0.0202, -0.0644], dtype=np.float32)

LATENT_RGB_TABLE: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "minimini-h3": (_H3_FACTORS, _H3_BIAS),
    "minimax-h3": (_H3_FACTORS, _H3_BIAS),
    "h3": (_H3_FACTORS, _H3_BIAS),
    "wan22": (_WAN_FACTORS, _WAN_BIAS),
    "wan21": (_WAN_FACTORS, _WAN_BIAS),
    "wan": (_WAN_FACTORS, _WAN_BIAS),
    "hunyuan15": (_HY15_FACTORS, _HY15_BIAS),
    "hy15": (_HY15_FACTORS, _HY15_BIAS),
}


def _to_numpy_float32(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x.astype(np.float32, copy=False)
    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        t = x.detach()
        if hasattr(t, "float"):
            t = t.float()
        return np.asarray(t.cpu().numpy(), dtype=np.float32)
    return np.asarray(x, dtype=np.float32)


def extract_video_latent_numpy(x0: Any) -> np.ndarray:
    """Extract video latent array ``[C, T, H, W]`` or ``[C, H, W]`` without importing torch.

    Handles MiniMax-H3 AV ``NestedTensor`` (via ``.unbind()[0]``) and tuple/list pairs.
    """
    obj = x0
    if isinstance(obj, dict) and "samples" in obj:
        obj = obj["samples"]
    if getattr(obj, "is_nested", False) and hasattr(obj, "unbind"):
        parts = obj.unbind()
        obj = parts[0]
    elif isinstance(obj, (tuple, list)) and len(obj) > 0:
        obj = obj[0]

    arr = _to_numpy_float32(obj)
    if arr.ndim == 5:
        arr = arr[0]  # [C, T, H, W]
    elif arr.ndim == 4:
        # Distinguish [B, C, H, W] vs [C, T, H, W]: batch=1 with C>=3 means image batch.
        if arr.shape[0] == 1 and arr.shape[1] >= 3:
            arr = arr[0]
    elif arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim not in (3, 4):
        raise ValueError(f"Unsupported latent shape for preview: {arr.shape}")
    return arr


def _lookup_factors(family: str, channels: int) -> tuple[np.ndarray, np.ndarray] | None:
    fam = str(family or "").strip().lower()
    if fam in LATENT_RGB_TABLE:
        fac, bias = LATENT_RGB_TABLE[fam]
        if fac.shape[0] == channels:
            return fac, bias
    for fac, bias in LATENT_RGB_TABLE.values():
        if fac.shape[0] == channels:
            return fac, bias
    return None


def _project_slice_to_image(
    chw: np.ndarray,
    *,
    family: str,
    target_width: int,
) -> Image.Image:
    c, h, w = chw.shape
    match = _lookup_factors(family, c)
    if match is not None:
        fac, bias = match
        rgb = np.einsum("chw,cr->hwr", chw, fac) + bias[None, None, :]
        rgb_u8 = np.clip((rgb + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
    else:
        # Deterministic 3-band channel projection fallback (e.g., LTX-2.5 128-ch or synthetic 8-ch).
        if c >= 3:
            edges = np.linspace(0, c, 4, dtype=int)
            chans = [chw[edges[i] : max(edges[i] + 1, edges[i + 1])].mean(axis=0) for i in range(3)]
            rgb = np.stack(chans, axis=-1)
        else:
            gray = chw.mean(axis=0)
            rgb = np.stack([gray, gray, gray], axis=-1)
        # Robust per-frame normalization so early noise and late structure both stay visible.
        lo = float(np.percentile(rgb, 2.0))
        hi = float(np.percentile(rgb, 98.0))
        span = max(hi - lo, 1e-4)
        rgb_u8 = np.clip((rgb - lo) / span * 255.0, 0.0, 255.0).astype(np.uint8)

    img = Image.fromarray(rgb_u8, mode="RGB")
    tw = max(16, int(target_width))
    th = max(8, int(round(tw * (h / max(w, 1)))))
    if th % 2 == 1:
        th += 1
    return img.resize((tw, th), Image.Resampling.BILINEAR)


def project_latent_to_rgb(
    x0: Any,
    *,
    family: str = "minimini-h3",
    mode: str = "single",
    target_width: int = 96,
) -> Image.Image:
    """Project a denoised latent ``x0`` to a compact RGB preview image (single or 3-frame strip)."""
    arr = extract_video_latent_numpy(x0)
    eff_mode = str(mode or "single").strip().lower()
    if arr.ndim == 3 or arr.shape[1] == 1:
        chw = arr if arr.ndim == 3 else arr[:, 0]
        return _project_slice_to_image(chw, family=family, target_width=target_width)

    t_len = arr.shape[1]
    if eff_mode == "strip" and t_len >= 2:
        idxs = [0, t_len // 2, t_len - 1]
        gap = 2
        per_w = max(24, (max(76, int(target_width)) - 2 * gap) // 3)
        frames = [_project_slice_to_image(arr[:, idx], family=family, target_width=per_w) for idx in idxs]
        fh = max(f.height for f in frames)
        total_w = sum(f.width for f in frames) + gap * (len(frames) - 1)
        canvas = Image.new("RGB", (total_w, fh), (20, 24, 30))
        x_off = 0
        for f in frames:
            canvas.paste(f, (x_off, (fh - f.height) // 2))
            x_off += f.width + gap
        return canvas

    mid_idx = t_len // 2
    return _project_slice_to_image(arr[:, mid_idx], family=family, target_width=target_width)


def save_preview_png_atomic(img: Image.Image, dst_path: str | Path) -> Path:
    """Atomically write preview PNG rejecting symlink targets."""
    dst = Path(dst_path)
    if dst.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink preview: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            img.save(fh, format="PNG")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst


def extract_final_video_preview(
    mp4_path: str | Path,
    dst_path: str | Path,
    *,
    mode: str = "single",
    target_width: int = 640,
) -> bool:
    """Best-effort extract final MP4 mid-frame (or 3-frame strip) via ffmpeg."""
    mp4 = Path(mp4_path)
    if not mp4.is_file() or shutil.which("ffmpeg") is None:
        return False
    dur = 1.0
    if shutil.which("ffprobe") is not None:
        try:
            out = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(mp4),
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            ).strip()
            if out:
                dur = max(0.05, float(out))
        except Exception:
            dur = 1.0

    eff_mode = str(mode or "single").strip().lower()
    stamps = [0.05 * dur, 0.5 * dur, max(0.0, 0.92 * dur)] if eff_mode == "strip" else [0.5 * dur]
    with tempfile.TemporaryDirectory(prefix="orbit_prev_") as td:
        imgs: list[Image.Image] = []
        for idx, ts in enumerate(stamps):
            fp = Path(td) / f"f{idx}.png"
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-ss",
                        f"{ts:.3f}",
                        "-i",
                        str(mp4),
                        "-frames:v",
                        "1",
                        "-q:v",
                        "3",
                        str(fp),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10.0,
                    check=True,
                )
                if fp.is_file():
                    with Image.open(fp) as im:
                        imgs.append(im.convert("RGB").copy())
            except Exception:
                continue
        if not imgs:
            return False
        if len(imgs) == 1:
            im0 = imgs[0]
            tw = max(32, int(target_width))
            th = max(16, int(round(tw * (im0.height / max(im0.width, 1)))))
            if th % 2 == 1:
                th += 1
            final_img = im0.resize((tw, th), Image.Resampling.LANCZOS)
        else:
            gap = 4
            per_w = max(24, (max(76, int(target_width)) - gap * (len(imgs) - 1)) // len(imgs))
            resized = []
            for im in imgs:
                th = max(12, int(round(per_w * (im.height / max(im.width, 1)))))
                if th % 2 == 1:
                    th += 1
                resized.append(im.resize((per_w, th), Image.Resampling.LANCZOS))
            fh = max(r.height for r in resized)
            cw = sum(r.width for r in resized) + gap * (len(resized) - 1)
            final_img = Image.new("RGB", (cw, fh), (20, 24, 30))
            x_off = 0
            for r in resized:
                final_img.paste(r, (x_off, (fh - r.height) // 2))
                x_off += r.width + gap
        save_preview_png_atomic(final_img, dst_path)
        return True


def render_rgb_halfblocks(
    img: Image.Image,
    cols: int,
    rows: int,
    *,
    pixelated: bool = True,
    preserve_aspect: bool = True,
    bg_rgb: tuple[int, int, int] = (16, 20, 28),
) -> list[str]:
    """Render PIL RGB image into ``rows`` ANSI 24-bit TrueColor half-block (``▀``) lines."""
    c = max(4, int(cols))
    r = max(2, int(rows))
    target_h = r * 2
    resamp = Image.Resampling.NEAREST if pixelated else Image.Resampling.LANCZOS
    rgb_img = img.convert("RGB")
    if preserve_aspect and rgb_img.width > 0 and rgb_img.height > 0:
        scale = min(c / float(rgb_img.width), target_h / float(rgb_img.height))
        fit_w = max(2, min(c, int(round(rgb_img.width * scale))))
        fit_h = max(2, min(target_h, int(round(rgb_img.height * scale))))
        fitted = rgb_img.resize((fit_w, fit_h), resamp)
        canvas = Image.new("RGB", (c, target_h), bg_rgb)
        canvas.paste(fitted, ((c - fit_w) // 2, (target_h - fit_h) // 2))
        arr = np.asarray(canvas, dtype=np.uint8)
    else:
        arr = np.asarray(rgb_img.resize((c, target_h), resamp), dtype=np.uint8)
    lines: list[str] = []
    for y in range(r):
        top = arr[y * 2]
        bot = arr[y * 2 + 1]
        parts: list[str] = []
        last_fg: tuple[int, int, int] | None = None
        last_bg: tuple[int, int, int] | None = None
        for x in range(c):
            fg = (int(top[x, 0]), int(top[x, 1]), int(top[x, 2]))
            bg = (int(bot[x, 0]), int(bot[x, 1]), int(bot[x, 2]))
            if fg != last_fg and bg != last_bg:
                parts.append(f"\x1b[38;2;{fg[0]};{fg[1]};{fg[2]};48;2;{bg[0]};{bg[1]};{bg[2]}m▀")
                last_fg, last_bg = fg, bg
            elif fg != last_fg:
                parts.append(f"\x1b[38;2;{fg[0]};{fg[1]};{fg[2]}m▀")
                last_fg = fg
            elif bg != last_bg:
                parts.append(f"\x1b[48;2;{bg[0]};{bg[1]};{bg[2]}m▀")
                last_bg = bg
            else:
                parts.append("▀")
        parts.append("\x1b[0m")
        lines.append("".join(parts))
    return lines
