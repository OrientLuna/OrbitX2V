"""ComfyUI-bridge MiniMax-H3 streaming Hessian calibration adapter for OrbitX2V quantize.

Lives strictly under ``orbit_x2v.comfy_bridge`` so ``orbit_x2v.quantize`` remains
100% ComfyUI-free. Implements tightened memory cleanup (``malloc_trim(0)``) after
unloading the 32B VL text encoder and per-block streaming Hessian accumulation feeding
``StreamingBlockQuantizer`` with atomic resume.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from ..quantize.contracts import HessianStats, LayerDescriptor, MemoryBudget, get_solver
from ..quantize.streaming import HessianAccumulator, StreamingBlockQuantizer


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


def _to_cuda_nested(seg: Any) -> Any:
    import torch

    if isinstance(seg, torch.Tensor):
        return seg.cuda(non_blocking=True)
    if isinstance(seg, list):
        return [_to_cuda_nested(x) for x in seg]
    if isinstance(seg, tuple):
        return tuple(_to_cuda_nested(x) for x in seg)
    if isinstance(seg, dict):
        return {k: _to_cuda_nested(v) for k, v in seg.items()}
    return seg


def _check_not_holdout(label: str, value: str) -> None:
    low = str(value).strip().lower()
    if "scene_d" in low or low == "d":
        raise ValueError(f"Holdout leak detected in {label}: {value!r} is strictly excluded from calibration")


def _load_block_weights(sf: Any, keys: set[str], blk_idx: int, blk_mod: Any, key_prefix: str = "") -> None:
    import torch
    from ..quantize.math_convrot import dequantize_int8_convrot

    with torch.no_grad():
        for pname, param in blk_mod.named_parameters():
            wk = f"{key_prefix}blocks.{blk_idx}.{pname}"
            if wk not in keys:
                raise KeyError(f"Missing required parameter {wk!r} while loading H3 block {blk_idx}")
            w = sf.get_tensor(wk)
            base = wk[: -len(".weight")] if wk.endswith(".weight") else wk
            sk = f"{base}.weight_scale"
            swk = f"{base}.scale_weight"
            cqk = f"{base}.comfy_quant"
            target_dt = (
                w.dtype
                if "rope" in pname
                else (param.dtype if pname == "adaln_proj.linear.weight" else torch.bfloat16)
            )
            if cqk in keys:
                cq_raw = bytes(sf.get_tensor(cqk).tolist()).decode("utf-8", errors="strict")
                cq_obj = json.loads(cq_raw)
                cq_fmt = str(cq_obj.get("format", "")).strip().lower()
                if cq_fmt in ("int8_convrot", "int8_tensorwise"):
                    if sk not in keys:
                        raise ValueError(f"Quantized parameter {wk!r} ({cq_fmt}) missing .weight_scale")
                    sc = sf.get_tensor(sk)
                    if bool(cq_obj.get("convrot", cq_fmt == "int8_convrot")):
                        gs = int(cq_obj.get("convrot_groupsize", 256))
                        w = dequantize_int8_convrot(w, sc, group_size=gs, dtype=target_dt, device="cuda")
                    else:
                        w = (w.to(device="cuda", dtype=torch.float32) * sc.to(device="cuda", dtype=torch.float32)).to(
                            dtype=target_dt
                        )
                    param.data.copy_(w.to(device=param.device, dtype=param.dtype))
                    continue
                raise ValueError(f"Unsupported pre-quantized H3 source format {cq_fmt!r} at {wk!r}")

            f8_types = tuple(x for x in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)) if x is not None)
            if w.dtype in f8_types:
                w_f = w.to(device="cuda", dtype=torch.float32)
                if swk in keys:
                    w_f = w_f * sf.get_tensor(swk).to(device="cuda", dtype=torch.float32)
                elif sk in keys:
                    w_f = w_f * sf.get_tensor(sk).to(device="cuda", dtype=torch.float32)
                param.data.copy_(w_f.to(dtype=target_dt).to(device=param.device, dtype=param.dtype))
                continue

            if w.dtype == torch.int8:
                if sk not in keys:
                    raise ValueError(f"INT8 parameter {wk!r} missing .weight_scale")
                w_f = w.to(device="cuda", dtype=torch.float32) * sf.get_tensor(sk).to(device="cuda", dtype=torch.float32)
                param.data.copy_(w_f.to(dtype=target_dt).to(device=param.device, dtype=param.dtype))
                continue

            param.data.copy_(w.to(device=param.device, dtype=target_dt).to(dtype=param.dtype))


def load_w6_layer_names(path: Path | str | None) -> set[str] | None:
    """Load promoted W6 layer names from a JSON list or ``{"promoted_layers": [...]}`` file."""
    if path is None:
        return None
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        if not all(isinstance(x, str) for x in raw):
            raise ValueError(f"Expected list of layer-name strings in {path}")
        return set(raw)
    if isinstance(raw, dict) and isinstance(raw.get("promoted_layers"), list):
        items = raw["promoted_layers"]
        if not all(isinstance(x, str) for x in items):
            raise ValueError(f"Expected 'promoted_layers' to be a list of strings in {path}")
        return set(items)
    raise ValueError(
        f"Unsupported W6 layer JSON format in {path}; expected list[str] or {{'promoted_layers': list[str]}} "
        "(unallocated sensitivity profiles are not accepted directly)"
    )


def encode_h3_calib_corpus(
    scenes: list[tuple[str, str, str]],
    refs_dir: Path | str,
    calib_dir: Path | str,
    *,
    task: str = "fl2va",
    clip_name: str = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    video_vae_name: str = "minimax_h3_video_vae_fp16.safetensors",
    width: int = 832,
    height: int = 480,
    length: int = 124,
) -> list[Path]:
    """Encode MiniMax-H3 calibration scenes with strict holdout guard and ``malloc_trim(0)``."""
    import numpy as np
    import torch
    from PIL import Image
    import comfy.model_management as mm
    import nodes as comfy_nodes
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3ReferenceToVideo

    refs_p = Path(refs_dir)
    calib_p = Path(calib_dir)
    calib_p.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for sid, fname, base_prompt in scenes:
        _check_not_holdout("ref filename", fname)
        _check_not_holdout("scene id", sid)
        ref_path = refs_p / fname
        if not ref_path.is_file():
            raise FileNotFoundError(f"Missing calibration reference image: {ref_path}")
        out_pt = calib_p / f"{task}_scene_{sid}_cond.pt"

        clip_obj = None
        vvae = None
        cond = None
        lat = None
        try:
            with torch.inference_mode():
                clip_obj = comfy_nodes.CLIPLoader().load_clip(clip_name, type="minimax_h3")[0]
                vvae = comfy_nodes.VAELoader().load_vae(video_vae_name)[0]
                im = Image.open(ref_path).convert("RGB")
                img_t = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).unsqueeze(0)
                if task == "ref2va":
                    prompt = f"In this anime scene based on <Picture 1>, {base_prompt}"
                    cond, lat = MiniMaxH3ReferenceToVideo.execute(
                        clip=clip_obj,
                        vae=vvae,
                        prompt=prompt,
                        width=width,
                        height=height,
                        length=length,
                        ref_image_size="match",
                        ref_images={"ref_image_1": img_t},
                    )
                elif task == "t2va":
                    cond, lat = MiniMaxH3ImageToVideo.execute(
                        clip=clip_obj,
                        vae=vvae,
                        prompt=base_prompt,
                        width=width,
                        height=height,
                        length=length,
                    )
                else:
                    cond, lat = MiniMaxH3ImageToVideo.execute(
                        clip=clip_obj,
                        vae=vvae,
                        prompt=base_prompt,
                        width=width,
                        height=height,
                        length=length,
                        first_frame=img_t,
                    )
                _atomic_save_state(out_pt, {"cond": cond, "latent": lat, "task": task, "scene_id": sid, "ref": fname})
                written.append(out_pt)
        finally:
            del clip_obj, vvae, cond, lat
            mm.unload_all_models()
            mm.soft_empty_cache()
            _tight_cleanup()

    return written


def _atomic_save_state(path: Path, state: dict[str, Any]) -> None:
    import torch

    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _capture_block0_states(
    src_path: Path,
    cond_paths: list[Path],
    tmp_states_dir: Path,
    steps_per_scene: int,
    *,
    calibration_loading: str = "comfy",
    calibration_prefetch: int = 1,
    max_ram_gib: float = 30.0,
    max_vram_gib: float = 16.0,
    state_store: Any = None,
) -> tuple[dict[str, Any], list[Any]]:
    import torch
    import comfy.model_management as mm
    import comfy.samplers as cs
    import comfy.sd
    from comfy_extras.nodes_custom_sampler import BasicGuider, KSamplerSelect, RandomNoise, SamplerCustomAdvanced

    load_mode = str(calibration_loading).strip().lower()
    if load_mode not in ("comfy", "nvme"):
        raise ValueError(f"Unsupported calibration_loading={calibration_loading!r}; expected 'comfy' or 'nvme'")

    if state_store is None:
        if tmp_states_dir.exists():
            shutil.rmtree(tmp_states_dir)
        tmp_states_dir.mkdir(parents=True, exist_ok=True)
    sample_paths: list[Any] = []
    spec: dict[str, Any] = {}

    mp = None
    nvme_reader = None
    nvme_streamer = None
    try:
        with torch.inference_mode():
            if load_mode == "nvme":
                from .nvme_calibration import (
                    NVMeBlockStreamer,
                    build_nvme_calibration_model,
                    calibration_patcher_context,
                    plan_tier3_calibration_budget,
                )

                exec_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                prefetch_n = max(0, min(1, int(calibration_prefetch)))
                mp, nvme_reader, nvme_index = build_nvme_calibration_model(
                    src_path,
                    device=exec_dev,
                    max_ram_gib=max_ram_gib,
                    max_vram_gib=max_vram_gib,
                    prefetch=prefetch_n,
                )
                pin_bytes = 0
                pin_ram_bytes = 0
                if exec_dev.type == "cuda" and torch.cuda.is_available() and hasattr(nvme_index, "max_block_bytes"):
                    free_vram, _ = torch.cuda.mem_get_info(exec_dev)
                    seq_plan = plan_tier3_calibration_budget(
                        {},
                        [],
                        max_ram_gib=max_ram_gib,
                        max_vram_gib=max_vram_gib,
                        free_vram_bytes=int(free_vram),
                        resident_bytes=int(nvme_index.resident_bytes),
                        max_block_bytes=int(nvme_index.max_block_bytes),
                        prefetch=prefetch_n,
                        requested=0,
                        estimate_block_hess_bytes_fn=lambda _ls: 0,
                        sequential_capture=True,
                    )
                    pin_bytes = int(seq_plan["pinned_vram_bytes"])
                    pin_ram_bytes = int(seq_plan["pinned_ram_bytes"])
                nvme_streamer = NVMeBlockStreamer(
                    mp.model.diffusion_model,
                    nvme_index,
                    device=exec_dev,
                    prefetch=prefetch_n,
                    pinned_vram_bytes=pin_bytes,
                    pinned_ram_bytes=pin_ram_bytes,
                )
            else:
                mp = comfy.sd.load_diffusion_model(str(src_path))
            dm = mp.model.diffusion_model
            b0 = dm.blocks[0]
            spec = {
                "n_blocks": len(dm.blocks),
                "hidden": int(b0.attn.qkv_proj.weight.shape[1]),
                "heads": int(b0.attn.heads),
                "head_dim": int(b0.attn.head_dim),
                "ffn": int(b0.mlp.fc1.weight.shape[0] // 2),
                "t_dim": int(b0.adaln_proj.linear.weight.shape[1]),
                "eps": float(getattr(b0.norm1, "eps", 1e-6)),
                "qk_eps": float(getattr(b0.attn.q_norm, "eps", 1e-6)),
                "apply_silu": bool(getattr(b0.adaln_proj, "apply_silu", True)),
                "adaln_dtype": b0.adaln_proj.linear.weight.dtype,
            }

            def _clone_seg(seg: Any) -> Any:
                if seg is None:
                    return None
                if isinstance(seg, torch.Tensor):
                    return seg.detach().cpu().clone()
                if isinstance(seg, (list, tuple)):
                    return type(seg)(_clone_seg(x) for x in seg)
                if isinstance(seg, dict):
                    return {k: _clone_seg(v) for k, v in seg.items()}
                return seg

            cur_scene_count = 0

            def _pre(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                nonlocal cur_scene_count
                if cur_scene_count >= steps_per_scene:
                    return
                x = args[0] if len(args) > 0 else kwargs["x"]
                t_emb = args[1] if len(args) > 1 else kwargs["t_emb"]
                mod_seg = args[2] if len(args) > 2 else kwargs["mod_segments"]
                rope = args[3] if len(args) > 3 else kwargs["rope_freqs"]
                payload = {
                    "x": x.detach().to(device="cpu", dtype=torch.bfloat16).clone(),
                    "t_emb": t_emb.detach().to(device="cpu").clone(),
                    "mod_segments": _clone_seg(mod_seg),
                    "rope_freqs": rope.detach().to(device="cpu").clone() if isinstance(rope, torch.Tensor) else rope,
                }
                if state_store is not None:
                    sk = f"sample_{len(sample_paths):02d}"
                    state_store.put(sk, payload)
                    sample_paths.append(sk)
                else:
                    sp = tmp_states_dir / f"sample_{len(sample_paths):02d}.pt"
                    _atomic_save_state(sp, payload)
                    sample_paths.append(sp)
                cur_scene_count += 1

            def _run_scenes() -> None:
                nonlocal cur_scene_count
                hook = b0.register_forward_pre_hook(_pre, with_kwargs=True)
                try:
                    sigmas = cs.calculate_sigmas(mp.get_model_object("model_sampling"), "simple", steps_per_scene)
                    for s_idx, cp in enumerate(cond_paths):
                        cur_scene_count = 0
                        pack = torch.load(cp, map_location="cpu", weights_only=False)
                        _ = SamplerCustomAdvanced.execute(
                            RandomNoise.execute(4207 + s_idx)[0],
                            BasicGuider.execute(mp, pack["cond"])[0],
                            KSamplerSelect.execute("euler")[0],
                            sigmas,
                            pack["latent"],
                        )
                        del pack
                finally:
                    hook.remove()

            if load_mode == "nvme" and nvme_streamer is not None:
                with calibration_patcher_context(mp, nvme_streamer, device=nvme_streamer.device):
                    _run_scenes()
            else:
                _run_scenes()
    finally:
        if nvme_streamer is not None:
            nvme_streamer.close()
        if mp is not None and load_mode != "nvme":
            try:
                mp.detach(unpatch_all=True)
            except Exception:
                pass
        del mp
        if nvme_reader is not None:
            nvme_reader.close()
        if load_mode != "nvme":
            try:
                mm.unload_all_models()
                mm.soft_empty_cache()
            except Exception:
                pass
        _tight_cleanup()

    if not sample_paths:
        raise RuntimeError("No block[0] samples captured for MiniMax-H3 Hessian calibration")
    return spec, sample_paths


def run_h3_streaming_ldlq(
    src_path: Path | str,
    out_path: Path | str,
    calib_dir: Path | str | None = None,
    *,
    task: str = "fl2va",
    solver_name: str = "convrot_ldlq",
    target_format: str = "w4a8",
    scale_rule: str = "four_over_six",
    group_act_order: bool = False,
    zero_dead_channels: bool = True,
    steps_per_scene: int = 4,
    calibration_loading: str = "comfy",
    calibration_prefetch: int = 1,
    w6_edge: int = 2,
    w6_tail: int = 10,
    w6_layer_names: set[str] | None = None,
    damp: float = 0.01,
    panel_size: int = 128,
    max_vram_gib: float = 16.0,
    max_ram_gib: float = 30.0,
    source_dtype: str = "auto",
    work_dir: Path | str | None = None,
    resume: bool = False,
    hessian_cache_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run full-rank streaming calibration + quantization on MiniMax-H3 checkpoints."""
    import torch
    from ..quantize.profiles import discover_model_layers
    from ..quantize.streaming import read_safetensors_header_cpu
    from ..quantize.writer import SafetensorsStreamReader, compute_source_content_id

    src_p = Path(src_path)
    out_p = Path(out_path)
    src_cid = compute_source_content_id(src_p)
    hess_dir = Path(hessian_cache_dir) if hessian_cache_dir is not None else None
    manifest_path = (hess_dir / "manifest.json") if hess_dir is not None else None
    if hess_dir is not None:
        hess_dir.mkdir(parents=True, exist_ok=True)
        expected_manifest = {
            "source_content_id": src_cid,
            "task": str(task),
            "steps_per_scene": int(steps_per_scene),
            "normalization": "mean_token_outer_v1",
        }
        if manifest_path is not None and manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("source_content_id") != src_cid or existing.get("task") != str(task) or int(existing.get("steps_per_scene", -1)) != int(steps_per_scene):
                raise ValueError(
                    f"Hessian cache manifest mismatch in {hess_dir}: expected {expected_manifest}, found {existing}"
                )
        elif manifest_path is not None and any(hess_dir.glob("block_*_hess.pt")):
            raise ValueError(
                f"Hessian cache directory {hess_dir} contains unverified block_*_hess.pt files without manifest.json"
            )
        elif manifest_path is not None:
            tmp_m = manifest_path.with_suffix(".json.tmp")
            tmp_m.write_text(json.dumps(expected_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp_m, manifest_path)

    header, _meta = read_safetensors_header_cpu(src_p)
    _family, key_prefix, layers = discover_model_layers(header)
    block_ids = sorted({int(l.block_idx or 0) for l in layers})
    all_hess_cached = hess_dir is not None and bool(block_ids) and all(
        (hess_dir / f"block_{b:02d}_hess.pt").is_file() for b in block_ids
    )

    cond_paths: list[Path] = []
    if not all_hess_cached:
        if calib_dir is None:
            raise ValueError("calib_dir is required unless all per-block Hessians exist in hessian_cache_dir")
        calib_p = Path(calib_dir)
        cond_paths = sorted(calib_p.glob(f"{task}_scene_*_cond.pt"))
        if len(cond_paths) < 1:
            raise FileNotFoundError(f"No calibration cond files matching {task}_scene_*_cond.pt in {calib_p}")
        for cp in cond_paths:
            _check_not_holdout("calibration cond file", cp.name)

    from .nvme_calibration import BoundedStateStore

    state_store = BoundedStateStore(
        spill_parent=(hess_dir if hess_dir is not None else out_p.parent),
        max_ram_gib=max_ram_gib,
        weights_only=False,
        prefix="orbit_h3_calib_",
    )
    tmp_states_dir = out_p.parent / ".unused_orbit_h3_calib"
    t0 = time.perf_counter()
    capture_s = 0.0
    hess_hits = 0
    hess_misses = 0
    try:
        blk = None
        sample_paths: list[Any] = []
        sf_handle = None
        all_keys: set[str] = set()

        if not all_hess_cached:
            import comfy.ldm.minimax.model as mm_h3
            import comfy.ops

            tc0 = time.perf_counter()
            spec, sample_paths = _capture_block0_states(
                src_p,
                cond_paths,
                tmp_states_dir,
                steps_per_scene,
                calibration_loading=calibration_loading,
                calibration_prefetch=calibration_prefetch,
                max_ram_gib=max_ram_gib,
                max_vram_gib=max_vram_gib,
                state_store=state_store,
            )
            capture_s = time.perf_counter() - tc0
            blk = mm_h3.DiTBlock(
                hidden=spec["hidden"],
                heads=spec["heads"],
                head_dim=spec["head_dim"],
                ffn=spec["ffn"],
                t_dim=spec["t_dim"],
                eps=spec["eps"],
                qk_eps=spec["qk_eps"],
                apply_silu=spec["apply_silu"],
                adaln_dtype=spec["adaln_dtype"],
                dtype=torch.bfloat16,
                device="cuda",
                operations=comfy.ops.disable_weight_init,
            ).eval()
            blk.requires_grad_(False)
            sf_handle = SafetensorsStreamReader(src_p)
            all_keys = set(sf_handle.keys())

        def _advance_states_through_block(b_idx: int) -> None:
            if all_hess_cached or blk is None or sf_handle is None:
                return
            _load_block_weights(sf_handle, all_keys, b_idx, blk, key_prefix=key_prefix)
            with torch.inference_mode():
                for sp in sample_paths:
                    st = state_store.get(sp)
                    x = st["x"].cuda()
                    t_emb = st["t_emb"].to(device="cuda", dtype=blk.adaln_proj.linear.weight.dtype)
                    mod_seg = _to_cuda_nested(st["mod_segments"])
                    rope = st["rope_freqs"].cuda() if isinstance(st["rope_freqs"], torch.Tensor) else st["rope_freqs"]
                    out = blk(x, t_emb, mod_seg, rope, transformer_options={})
                    st["x"] = out.detach().to(device="cpu", dtype=torch.bfloat16)
                    state_store.put(sp, st)
                    del st, x, t_emb, mod_seg, rope, out
            _tight_cleanup()

        def _stats_provider(b_idx: int, b_layers: list[LayerDescriptor]) -> dict[str, HessianStats]:
            nonlocal hess_hits, hess_misses
            cache_file = (hess_dir / f"block_{b_idx:02d}_hess.pt") if hess_dir is not None else None
            if cache_file is not None and cache_file.is_file():
                from .quantize_calibrate import load_block_hessians

                loaded = load_block_hessians(cache_file, required_layers=[ld.name for ld in b_layers])
                hess_hits += 1
                _advance_states_through_block(b_idx)
                return loaded

            assert blk is not None and sf_handle is not None
            hess_misses += 1
            _load_block_weights(sf_handle, all_keys, b_idx, blk, key_prefix=key_prefix)
            accums: dict[str, HessianAccumulator] = {}
            hooks = []
            # Budget-check simultaneous Hessian accumulator footprint against live GPU VRAM and host RAM.
            total_acc_bytes = sum(4 * int(ld.in_features) * int(ld.in_features) for ld in b_layers)
            acc_dev = "cpu"
            if torch.cuda.is_available():
                free_vram, _ = torch.cuda.mem_get_info()
                eff_vram_cap = min(int(max_vram_gib * (1024**3)), int(free_vram))
                if total_acc_bytes + (1536 << 20) <= eff_vram_cap:
                    acc_dev = "cuda"
            if acc_dev == "cpu":
                import psutil as _psutil

                avail_ram = int(_psutil.virtual_memory().available)
                eff_ram_cap = min(avail_ram, int(max_ram_gib * (1024**3)))
                need_ram = total_acc_bytes + (1024 << 20)
                if eff_ram_cap < need_ram:
                    raise MemoryError(
                        f"Insufficient memory for block {b_idx} Hessian accumulators: need "
                        f"{need_ram / (1024**3):.2f} GiB, effective host RAM budget {eff_ram_cap / (1024**3):.2f} GiB "
                        f"(live_avail={avail_ram / (1024**3):.2f} GiB, max_ram_gib={max_ram_gib:.2f})"
                    )
            for ld in b_layers:
                sub_path = ld.name.split(f"blocks.{b_idx}.", 1)[-1]
                mod = blk
                for part in sub_path.split("."):
                    mod = getattr(mod, part)
                acc = HessianAccumulator(ld.in_features, device=acc_dev, chunk_size=4096)
                accums[ld.name] = acc

                def _make_hook(a: HessianAccumulator):
                    def _pre(_m: Any, inp: tuple[Any, ...]) -> None:
                        if inp and isinstance(inp[0], torch.Tensor):
                            a.update(inp[0])

                    return _pre

                hooks.append(mod.register_forward_pre_hook(_make_hook(acc)))

            with torch.inference_mode():
                for sp in sample_paths:
                    st = state_store.get(sp)
                    x = st["x"].cuda()
                    t_emb = st["t_emb"].to(device="cuda", dtype=blk.adaln_proj.linear.weight.dtype)
                    mod_seg = _to_cuda_nested(st["mod_segments"])
                    rope = st["rope_freqs"].cuda() if isinstance(st["rope_freqs"], torch.Tensor) else st["rope_freqs"]
                    out = blk(x, t_emb, mod_seg, rope, transformer_options={})
                    st["x"] = out.detach().to(device="cpu", dtype=torch.bfloat16)
                    state_store.put(sp, st)
                    del st, x, t_emb, mod_seg, rope, out

            for h in hooks:
                h.remove()
            out_stats = {k: acc.finalize(to_cpu=True, basis="original") for k, acc in accums.items()}
            accums.clear()
            if cache_file is not None:
                _atomic_save_state(
                    cache_file,
                    {k: {"matrix": v.matrix, "n_tokens": int(v.n_tokens)} for k, v in out_stats.items()},
                )
            _tight_cleanup()
            return out_stats

        s_key = str(solver_name).strip().lower()
        if s_key == "nvfp4_ldlq":
            solver_kwargs: dict[str, Any] = {
                "scale_rule": scale_rule,
                "group_act_order": group_act_order,
                "zero_dead_channels": zero_dead_channels,
            }
        elif s_key == "nvfp4_rtn":
            solver_kwargs = {"scale_rule": scale_rule}
        elif s_key == "convrot_ldlq":
            solver_kwargs = {"zero_dead_channels": zero_dead_channels}
        else:
            solver_kwargs = {}
        solver = get_solver(s_key, **solver_kwargs)
        w6_solver = (
            get_solver("convrot_ldlq", zero_dead_channels=zero_dead_channels)
            if target_format == "hybrid_nvfp4_w6"
            else None
        )
        budget = MemoryBudget(max_vram_gib=max_vram_gib, max_ram_gib=max_ram_gib)
        quantizer = StreamingBlockQuantizer(
            solver,
            budget,
            target_format=target_format,
            w6_edge=w6_edge,
            w6_tail=w6_tail,
            w6_layer_names=w6_layer_names,
            w6_solver=w6_solver,
            scale_rule=scale_rule,
            group_act_order=group_act_order,
            zero_dead_channels=zero_dead_channels,
            source_dtype=source_dtype,
            damp=damp,
            panel_size=panel_size,
        )
        calib_sig: dict[str, Any] = {
            "task": str(task),
            "steps_per_scene": int(steps_per_scene),
            "normalization": "mean_token_outer_v1",
            "n_blocks": len(block_ids),
            "source_content_id": src_cid,
        }
        rep = quantizer.quantize(
            src_p,
            out_p,
            stats_provider=_stats_provider,
            calib_signature=calib_sig,
            work_dir=work_dir,
            resume=resume,
            on_resumed_block=(lambda b_idx, _bl: _advance_states_through_block(b_idx)) if not all_hess_cached else None,
        )
        rep["capture_s"] = round(capture_s, 3)
        rep["hessian_cache_hits"] = hess_hits
        rep["hessian_cache_misses"] = hess_misses
        rep["all_hessian_cached"] = all_hess_cached
        rep["state_store"] = state_store.stats()
        rep["elapsed_total_s"] = round(time.perf_counter() - t0, 3)
        return rep
    finally:
        if "sf_handle" in locals() and sf_handle is not None and hasattr(sf_handle, "close"):
            sf_handle.close()
        state_store.close()
        _tight_cleanup()


def profile_h3_w6_sensitivity(
    src_path: Path | str,
    hessian_cache_dir: Path | str,
    out_json: Path | str,
    *,
    damp: float = 0.01,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    panel_size: int = 128,
    max_vram_gib: float = 16.0,
    max_ram_gib: float = 30.0,
) -> dict[str, Any]:
    """Compute per-layer exact H-weighted W4 vs W6 proxy error from cached H3 Hessians."""
    import torch
    from ..quantize.math_convrot import convrot_reverse_cholesky
    from ..quantize.profiles import discover_model_layers
    from ..quantize.streaming import (
        _load_source_weight_float,
        compute_layer_w4_w6_sensitivity,
        read_safetensors_header_cpu,
    )
    from ..quantize.writer import SafetensorsStreamReader

    src_p = Path(src_path)
    hess_dir = Path(hessian_cache_dir)
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    header, _meta = read_safetensors_header_cpu(src_p)
    family, key_prefix, layers = discover_model_layers(header)
    by_block: dict[int, list[LayerDescriptor]] = {}
    for ld in layers:
        by_block.setdefault(int(ld.block_idx or 0), []).append(ld)

    budget = MemoryBudget(max_vram_gib=max_vram_gib, max_ram_gib=max_ram_gib)
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    with SafetensorsStreamReader(src_p) as sf:
        all_keys = set(sf.keys())
        for b_idx in sorted(by_block):
            cf = hess_dir / f"block_{b_idx:02d}_hess.pt"
            if not cf.is_file():
                raise FileNotFoundError(f"Missing cached Hessian for block {b_idx}: {cf}")
            from .quantize_calibrate import load_block_hessians

            loaded_h = load_block_hessians(cf, required_layers=[ld.name for ld in by_block[b_idx]])
            u_cache: dict[str, tuple[Any, Any]] = {}
            for ld in by_block[b_idx]:
                h_cpu = loaded_h[ld.name].matrix
                u_cached = None
                if ld.shared_input_group:
                    if ld.shared_input_group not in u_cache:
                        fdev = (
                            torch.device("cuda", torch.cuda.current_device())
                            if (torch.cuda.is_available() and (4 * ld.in_features * ld.in_features * 4 + (128 << 20)) <= budget.usable_vram_bytes)
                            else torch.device("cpu")
                        )
                        u_cache[ld.shared_input_group] = convrot_reverse_cholesky(
                            h_cpu,
                            damp=damp,
                            group_size=convrot_groupsize,
                            out_dtype=torch.float64,
                            keep_on_gpu=False,
                            device=fdev,
                        )
                    u_cached = u_cache[ld.shared_input_group]
                w_cpu = _load_source_weight_float(sf, all_keys, f"{key_prefix}{ld.name}", convrot_groupsize)
                rec = compute_layer_w4_w6_sensitivity(
                    w_cpu,
                    h_cpu,
                    ld,
                    damp=damp,
                    group_size=group_size,
                    convrot_groupsize=convrot_groupsize,
                    panel_size=panel_size,
                    budget=budget,
                    u_cached=u_cached,
                )
                records.append(rec)
                del w_cpu
            u_cache.clear()
            del cached
            _tight_cleanup()

    payload = {
        "family": family,
        "source": str(src_p),
        "hessian_cache_dir": str(hess_dir),
        "damp": damp,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "layers": records,
    }
    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, out_p)
    return payload
