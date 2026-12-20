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


def _load_block_weights(sf: Any, keys: set[str], blk_idx: int, blk_mod: Any, key_prefix: str = "") -> None:
    import torch
    from ..quantize.math_convrot import dequantize_int8_convrot

    with torch.no_grad():
        for pname, param in blk_mod.named_parameters():
            wk = f"{key_prefix}blocks.{blk_idx}.{pname}"
            if wk not in keys:
                continue
            w = sf.get_tensor(wk)
            base = wk[: -len(".weight")] if wk.endswith(".weight") else wk
            sk = f"{base}.weight_scale"
            cqk = f"{base}.comfy_quant"
            if w.dtype == torch.int8 and sk in keys and cqk in keys:
                cq_raw = bytes(sf.get_tensor(cqk).tolist()).decode("utf-8", errors="ignore")
                cq_obj = json.loads(cq_raw)
                if cq_obj.get("format") == "int8_convrot":
                    gs = int(cq_obj.get("convrot_groupsize", 256))
                    w = dequantize_int8_convrot(w, sf.get_tensor(sk), group_size=gs, dtype=torch.bfloat16, device="cuda")
            param.data.copy_(w.to(device=param.device, dtype=param.dtype))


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
) -> tuple[dict[str, Any], list[Path]]:
    import torch
    import comfy.model_management as mm
    import comfy.samplers as cs
    import comfy.sd

    tmp_states_dir.mkdir(parents=True, exist_ok=True)
    sample_paths: list[Path] = []
    spec: dict[str, Any] = {}

    with torch.inference_mode():
        mp = comfy.sd.load_diffusion_model(str(src_path))
        dm = mp.model.diffusion_model
        b0 = dm.blocks[0]
        spec = {
            "n_blocks": len(dm.blocks),
            "hidden": int(b0.norm1.weight.shape[0]),
            "heads": int(b0.attn.heads),
            "head_dim": int(b0.attn.head_dim),
            "ffn": int(b0.mlp.fc1.weight.shape[0]),
            "t_dim": int(b0.adaln_proj.linear.in_features),
            "eps": float(getattr(b0.norm1, "eps", 1e-6)),
            "qk_eps": float(getattr(b0.attn.q_norm, "eps", 1e-6)),
            "apply_silu": bool(getattr(b0.adaln_proj, "apply_silu", True)),
            "adaln_dtype": b0.adaln_proj.linear.weight.dtype,
        }

        def _clone_seg(seg: Any) -> Any:
            if isinstance(seg, torch.Tensor):
                return seg.detach().to(device="cpu")
            if isinstance(seg, list):
                return [_clone_seg(x) for x in seg]
            if isinstance(seg, tuple):
                return tuple(_clone_seg(x) for x in seg)
            if isinstance(seg, dict):
                return {k: _clone_seg(v) for k, v in seg.items()}
            return seg

        captured_holder: list[dict[str, Any]] = []

        def _pre(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            x = args[0] if len(args) > 0 else kwargs.get("x")
            t_emb = args[1] if len(args) > 1 else kwargs.get("t_emb")
            mod_seg = args[2] if len(args) > 2 else kwargs.get("mod_segments")
            rope = args[3] if len(args) > 3 else kwargs.get("rope_freqs")
            captured_holder.append(
                {
                    "x": x.detach().to(device="cpu", dtype=torch.bfloat16),
                    "t_emb": t_emb.detach().to(device="cpu"),
                    "mod_segments": _clone_seg(mod_seg),
                    "rope_freqs": _clone_seg(rope),
                }
            )

        hook = b0.register_forward_pre_hook(_pre, with_kwargs=True)
        try:
            sigmas = cs.calculate_sigmas(mp.get_model_object("model_sampling"), "simple", 20)
            picks = [int(round(i * (len(sigmas) - 2) / max(1, steps_per_scene - 1))) for i in range(steps_per_scene)]
            for s_idx, cp in enumerate(cond_paths):
                pack = torch.load(cp, map_location="cpu", weights_only=False)
                cond = pack["cond"]
                lat = pack["latent"]["samples"]
                for k_i in picks:
                    captured_holder.clear()
                    t_val = sigmas[k_i].unsqueeze(0).cuda()
                    x_in = lat.cuda() if not hasattr(lat, "is_nested") else lat.to("cuda")
                    mp.model.apply_model(x_in, t_val, c_crossattn=cond[0][0].cuda())
                    if captured_holder:
                        sp = tmp_states_dir / f"s{s_idx:02d}_k{k_i:02d}.pt"
                        _atomic_save_state(sp, captured_holder[-1])
                        sample_paths.append(sp)
        finally:
            hook.remove()
            mp.detach(unpatch_all=True)
            del mp, dm
            mm.unload_all_models()
            mm.soft_empty_cache()
            _tight_cleanup()

    return spec, sample_paths


def run_h3_streaming_ldlq(
    src_path: Path | str,
    out_path: Path | str,
    calib_dir: Path | str,
    *,
    task: str = "fl2va",
    solver_name: str = "convrot_ldlq",
    target_format: str = "w4a8",
    steps_per_scene: int = 4,
    w6_edge: int = 2,
    w6_tail: int = 10,
    w6_layer_names: set[str] | None = None,
    damp: float = 0.01,
    panel_size: int = 128,
    max_vram_gib: float = 16.0,
    max_ram_gib: float = 30.0,
    work_dir: Path | str | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run full-rank streaming calibration + quantization on MiniMax-H3 checkpoints."""
    import torch
    from safetensors import safe_open
    import comfy.ldm.minimax.model as mm_h3
    import comfy.ops

    src_p = Path(src_path)
    out_p = Path(out_path)
    calib_p = Path(calib_dir)
    cond_paths = sorted(calib_p.glob(f"{task}_scene_*_cond.pt"))
    if len(cond_paths) < 1:
        raise FileNotFoundError(f"No calibration cond files matching {task}_scene_*_cond.pt in {calib_p}")

    tmp_states_dir = Path(tempfile.mkdtemp(prefix="orbit_h3_calib_"))
    t0 = time.perf_counter()
    try:
        spec, sample_paths = _capture_block0_states(src_p, cond_paths, tmp_states_dir, steps_per_scene)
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

        sf_handle = safe_open(str(src_p), framework="pt", device="cpu")
        all_keys = set(sf_handle.keys())
        key_prefix = "model.diffusion_model." if any(k.startswith("model.diffusion_model.blocks.") for k in all_keys) else ""

        def _stats_provider(b_idx: int, b_layers: list[LayerDescriptor]) -> dict[str, HessianStats]:
            _load_block_weights(sf_handle, all_keys, b_idx, blk, key_prefix=key_prefix)
            accums: dict[str, HessianAccumulator] = {}
            hooks = []
            for ld in b_layers:
                sub_path = ld.name.split(f"blocks.{b_idx}.", 1)[-1]
                mod = blk
                for part in sub_path.split("."):
                    mod = getattr(mod, part)
                acc = HessianAccumulator(ld.in_features, device="cuda", chunk_size=4096)
                accums[ld.name] = acc

                def _make_hook(a: HessianAccumulator):
                    def _pre(_m: Any, inp: tuple[Any, ...]) -> None:
                        if inp and isinstance(inp[0], torch.Tensor):
                            a.update(inp[0])

                    return _pre

                hooks.append(mod.register_forward_pre_hook(_make_hook(acc)))

            with torch.inference_mode():
                for sp in sample_paths:
                    st = torch.load(sp, map_location="cpu", weights_only=False)
                    x = st["x"].cuda()
                    t_emb = st["t_emb"].cuda()
                    mod_seg = _to_cuda_nested(st["mod_segments"])
                    rope = st["rope_freqs"].cuda() if isinstance(st["rope_freqs"], torch.Tensor) else st["rope_freqs"]
                    out = blk(x, t_emb, mod_seg, rope, transformer_options={})
                    st["x"] = out.detach().to(device="cpu", dtype=torch.bfloat16)
                    _atomic_save_state(sp, st)
                    del st, x, t_emb, mod_seg, rope, out

            for h in hooks:
                h.remove()
            out_stats = {k: acc.finalize(to_cpu=True, basis="original") for k, acc in accums.items()}
            accums.clear()
            _tight_cleanup()
            return out_stats

        solver = get_solver(solver_name)
        budget = MemoryBudget(max_vram_gib=max_vram_gib, max_ram_gib=max_ram_gib)
        quantizer = StreamingBlockQuantizer(
            solver,
            budget,
            target_format=target_format,
            w6_edge=w6_edge,
            w6_tail=w6_tail,
            w6_layer_names=w6_layer_names,
            damp=damp,
            panel_size=panel_size,
        )
        rep = quantizer.quantize(
            src_p,
            out_p,
            stats_provider=_stats_provider,
            calib_signature={"task": task, "n_scenes": len(cond_paths), "steps_per_scene": steps_per_scene},
            work_dir=work_dir,
            resume=resume,
        )
        rep["elapsed_total_s"] = round(time.perf_counter() - t0, 3)
        return rep
    finally:
        shutil.rmtree(tmp_states_dir, ignore_errors=True)
        _tight_cleanup()
