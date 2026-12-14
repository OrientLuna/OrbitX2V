"""Unified CLI entrypoint for OrbitX2V (Dense MiniMini-H3, LingBot-30B, MAGI-2-114B, and UMA)."""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any


def _find_configs_dir() -> Path | None:
    repo_cfg = Path(__file__).resolve().parent.parent / "configs"
    if repo_cfg.exists():
        return repo_cfg
    share_cfg = Path(sys.prefix) / "share/orbit-x2v/configs"
    if share_cfg.exists():
        return share_cfg
    return None


def _load_preset(preset_path: str | None) -> dict[str, Any]:
    if not preset_path:
        return {}
    p = Path(preset_path)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    cfg_dir = _find_configs_dir()
    if cfg_dir is not None:
        alt = cfg_dir.parent / p if p.parts[:1] == ("configs",) else cfg_dir / p.name
        if alt.exists():
            return json.loads(alt.read_text(encoding="utf-8"))
        # Legacy alias: uma_spark_*.json -> uma_128g_*.json
        if p.name.startswith("uma_spark_"):
            alias_name = p.name.replace("uma_spark_", "uma_128g_", 1)
            alias = cfg_dir / alias_name
            if alias.exists():
                return json.loads(alias.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Preset config not found: {p}")


def _resolve_model_root(model_ref: str) -> Path:
    p = Path(model_ref)
    if p.exists():
        return p.resolve()
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(model_ref)).resolve()
    except Exception as exc:
        raise FileNotFoundError(
            f"Local model path '{model_ref}' not found and snapshot_download failed: {exc}"
        ) from exc


def _resolve_preset_route(cfg: dict[str, Any], preset_stem: str) -> str:
    """Resolve canonical CLI/API route with explicit `route` taking strict precedence over name heuristics."""
    route = str(cfg.get("route", "")).strip().lower()
    if route:
        return route
    name = str(cfg.get("name", preset_stem)).strip().lower()
    model_str = str(cfg.get("model", "")).strip().lower()
    if cfg.get("adapter") == "wan22" or name.startswith("wan22_") or preset_stem.startswith("wan22_"):
        return "wan22"
    if (
        name.startswith("magi2_")
        or preset_stem.startswith("magi2_")
        or "magi-2" in model_str
        or cfg.get("paradigm") in ("single", "dual_pp")
    ):
        return "magi2"
    if (
        name.startswith(("dense_", "minimini_", "uma_128g_h3", "uma_spark_h3"))
        or "unet_path" in cfg
        or bool(cfg.get("is_ph3"))
        or str(cfg.get("task", "")).strip().lower() in ("fl2va", "ref2va", "image")
    ):
        return "dense"
    if name.startswith(("lingbot_", "uma_128g_moe", "uma_spark_moe")) or "model_root" in cfg:
        return "moe"
    return ""


def _preset_entry_point(cfg: dict[str, Any], preset_stem: str) -> str:
    route = _resolve_preset_route(cfg, preset_stem)
    if route == "wan22":
        return "orbit_x2v.adapters.Wan22DualExpertAdapter"
    if route == "rpc_hub":
        return "orbit_x2v.parallel.disaggregated_rpc.StageRPCServer"
    if route == "magi2":
        return "orbit-x2v magi2-plan / orbit_x2v.adapters.Magi2MoEAdapter"
    if route == "dense":
        return "orbit-x2v dense"
    if route in ("moe", ""):
        return "orbit-x2v run"
    return f"unknown ({route})"


def _cmd_info(_args: argparse.Namespace) -> None:
    from . import __version__
    from .runtime_primitives import BACKEND_SUPPORT_STATUS

    cfg_dir = _find_configs_dir()
    all_presets = sorted(p.name for p in cfg_dir.glob("*.json")) if cfg_dir is not None else []
    experimental: list[str] = []
    presets: list[str] = []
    preset_routes: dict[str, str] = {}
    for name in all_presets:
        if cfg_dir is not None:
            try:
                cfg_obj = json.loads((cfg_dir / name).read_text(encoding="utf-8"))
                preset_routes[name] = _preset_entry_point(cfg_obj, Path(name).stem)
            except Exception:
                preset_routes[name] = "unknown"
        if name.startswith("wan22_"):
            experimental.append(name)
        else:
            presets.append(name)

    payload: dict[str, Any] = {
        "package": "orbit-x2v",
        "version": __version__,
        "backend_support_status": dict(BACKEND_SUPPORT_STATUS),
        "non_cuda_notice": "Non-CUDA accelerator backends (ROCm/NPU/MPS/XPU) are currently unavailable (abstraction layer only; planned on long-term roadmap).",
        "moe_scope_notice": "MoE support covers validated model adapters with manual verification rather than universal zero-code MoE execution.",
        "presets": presets,
        "experimental_presets": experimental,
        "preset_routes": preset_routes,
    }
    try:
        from .uma import detect_unified_memory, resolve_runtime_policy

        _, uma_info = detect_unified_memory(0)
        payload["uma_detection"] = uma_info
        payload["resolved_policy"] = resolve_runtime_policy(0).to_dict()
        if uma_info.get("cuda_available"):
            from .hardware import detect_hardware

            payload["gpu_hardware"] = detect_hardware(0, measure_pcie=False).to_dict()
        else:
            payload["gpu_hardware"] = uma_info.get("reason", "CUDA unavailable")
    except Exception as exc:
        payload["gpu_hardware"] = f"unavailable: {exc}"
    try:
        from .plugins import (
            list_accelerator_probes,
            list_lora_mappers,
            list_model_families,
            list_policy_strategies,
            probe_hardware,
        )

        payload["hardware_snapshot"] = probe_hardware(measure_bandwidth=False).to_dict()
        payload["registered_plugins"] = {
            "accelerator_probes": list_accelerator_probes(),
            "policy_strategies": list_policy_strategies(),
            "model_families": list_model_families(),
            "lora_mappers": list_lora_mappers(),
        }
    except Exception as exc:
        payload["hardware_snapshot"] = f"unavailable: {exc}"
    print(json.dumps(payload, indent=2))


def _default_dims_for_family(family: Any) -> tuple[int, int, int]:
    fid = str(getattr(family, "family_id", ""))
    if fid == "minimax_h3_image":
        return 1024, 1024, 1
    if fid == "lingbot_moe":
        return 832, 480, 25
    if fid == "magi2_moe":
        return 960, 540, 49
    if fid == "wan22_dense":
        return 1280, 720, 81
    return 1024, 576, 124


def _scan_safetensors_dir(
    root_dir: Path,
    *,
    hw: Any,
    width: int | None,
    height: int | None,
    frames: int | None,
    te_profile: str | None = None,
    max_depth: int = 3,
) -> list[dict[str, Any]]:
    from .plugins import detect_model_family, inspect_safetensors_signature, recommend_execution_plan

    base = root_dir.resolve()
    if not base.exists() or not base.is_dir():
        raise FileNotFoundError(f"Scan directory not found: {root_dir}")

    found: list[Path] = []
    sharded_dirs: set[Path] = set()
    for cur_root, dirnames, filenames in os.walk(base):
        cur_path = Path(cur_root)
        rel_parts = cur_path.relative_to(base).parts
        if len(rel_parts) >= max_depth:
            dirnames[:] = []
        else:
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        indexes = sorted(f for f in filenames if not f.startswith(".") and f.endswith(".safetensors.index.json"))
        if indexes:
            found.append(cur_path / indexes[0])
            sharded_dirs.add(cur_path)
            continue
        for fname in sorted(filenames):
            if fname.startswith(".") or not fname.endswith(".safetensors"):
                continue
            found.append(cur_path / fname)

    scanned: list[dict[str, Any]] = []
    for ckpt_p in found:
        try:
            sig = inspect_safetensors_signature(ckpt_p)
            family, confidence = detect_model_family(sig)
            if float(confidence) <= 0.0:
                scanned.append(
                    {
                        "path": str(ckpt_p),
                        "rel_path": str(ckpt_p.relative_to(base)),
                        "detected_family": family.family_id,
                        "detected_variant": "unknown",
                        "asset_role": "non_dit_auxiliary",
                        "confidence": round(float(confidence), 3),
                        "size_gib": round(float(sig.total_bytes) / (1024.0**3), 3),
                        "num_blocks": int(sig.num_blocks),
                        "quant_formats": list(sig.quant_formats),
                        "best_plan": None,
                    }
                )
                continue
            dw, dh, df = _default_dims_for_family(family)
            spec_kw: dict[str, Any] = {
                "width": int(width) if width is not None else dw,
                "height": int(height) if height is not None else dh,
                "num_frames": int(frames) if frames is not None else df,
            }
            if family.family_id == "minimax_h3_image" and te_profile:
                spec_kw["te_profile"] = str(te_profile)
            spec = family.build_workload_spec(sig, **spec_kw)
            ranked = recommend_execution_plan(hw, spec)
            scanned.append(
                {
                    "path": str(ckpt_p),
                    "rel_path": str(ckpt_p.relative_to(base)),
                    "detected_family": family.family_id,
                    "detected_variant": spec.variant,
                    "confidence": round(float(confidence), 3),
                    "size_gib": round(float(sig.total_bytes) / (1024.0**3), 3),
                    "num_blocks": int(sig.num_blocks),
                    "quant_formats": list(sig.quant_formats),
                    "best_plan": ranked[0].to_dict() if ranked else None,
                }
            )
        except Exception as exc:
            scanned.append({"path": str(ckpt_p), "rel_path": str(ckpt_p.relative_to(base)), "error": str(exc)})
    return scanned


def _run_probe_self_tests() -> dict[str, Any]:
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    tests_dir = repo_root / "tests"
    if (repo_root / "pyproject.toml").is_file() and (repo_root / "orbit_x2v").is_dir() and tests_dir.is_dir():
        existing_pp = os.environ.get("PYTHONPATH", "")
        merged_pp = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)
        env = {**os.environ, "PYTHONPATH": merged_pp, "CUDA_VISIBLE_DEVICES": ""}
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            str(tests_dir),
            "--ignore",
            str(tests_dir / "test_orbit_x2v.py"),
        ]
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            if proc.returncode == 0 or "No module named pytest" not in (proc.stdout + proc.stderr):
                lines = [ln.strip() for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()]
                summary = lines[-1] if lines else f"returncode={proc.returncode}"
                return {
                    "passed": proc.returncode == 0,
                    "returncode": int(proc.returncode),
                    "summary": summary,
                }
        except Exception:
            pass

    from ._selftest import run_selftest

    return run_selftest()


def _cmd_probe(args: argparse.Namespace) -> None:
    from .plugins import (
        detect_model_family,
        get_builtin_workload_spec,
        inspect_safetensors_signature,
        list_accelerator_probes,
        list_lora_mappers,
        list_model_families,
        list_policy_strategies,
        probe_hardware,
        recommend_execution_plan,
    )

    hw = probe_hardware(
        preferred_backend=args.backend,
        measure_bandwidth=bool(args.measure_bandwidth),
    )

    checkpoint_info: dict[str, Any] | None = None
    workloads = []
    model_ref = str(args.model or "all").strip()
    model_p = Path(model_ref)
    if model_ref.lower() != "all" and model_p.exists() and (model_p.is_file() or model_p.is_dir()):
        sig = inspect_safetensors_signature(model_p)
        family, confidence = detect_model_family(sig)
        if float(confidence) <= 0.0:
            checkpoint_info = {
                "path": str(model_p.resolve()),
                "detected_family": family.family_id,
                "display_name": family.display_name,
                "confidence": round(float(confidence), 3),
                "detected_variant": "unknown",
                "asset_role": "non_dit_auxiliary",
                "signature": sig.to_summary_dict(),
            }
            workloads = []
        else:
            dw, dh, df = _default_dims_for_family(family)
            spec_kw: dict[str, Any] = {
                "width": int(args.width) if args.width is not None else dw,
                "height": int(args.height) if args.height is not None else dh,
                "num_frames": int(args.frames) if args.frames is not None else df,
            }
            te_prof = getattr(args, "te_profile", None)
            if family.family_id == "minimax_h3_image" and te_prof:
                spec_kw["te_profile"] = str(te_prof)
            spec = family.build_workload_spec(sig, **spec_kw)
            checkpoint_info = {
                "path": str(model_p.resolve()),
                "detected_family": family.family_id,
                "display_name": family.display_name,
                "confidence": round(float(confidence), 3),
                "detected_variant": spec.variant,
                "signature": sig.to_summary_dict(),
            }
            workloads = [(f"{spec.family_id}:{spec.variant}", spec)]
    elif model_ref.lower() == "all":
        for key in ("minimax_h3_svdq_576p", "minimax_h3_svdq_1080p", "lingbot_moe_30b", "magi2_moe_114b"):
            workloads.append(
                (key, get_builtin_workload_spec(key, width=args.width, height=args.height, num_frames=args.frames))
            )
    elif "/" in model_ref or model_ref.endswith((".safetensors", ".pt", ".bin", ".pth")):
        raise FileNotFoundError(f"Checkpoint file not found: {model_ref}")
    else:
        workloads = [
            (model_ref, get_builtin_workload_spec(model_ref, width=args.width, height=args.height, num_frames=args.frames))
        ]

    recommendations: dict[str, Any] = {}
    for label, spec in workloads:
        ranked = recommend_execution_plan(hw, spec)
        recommendations[label] = {
            "workload": spec.to_dict(),
            "best_plan": ranked[0].to_dict() if ranked else None,
            "candidates": [r.to_dict() for r in ranked],
        }

    from .dense.text_encoder import recommend_stage1_encoder
    from .runtime_primitives import BACKEND_SUPPORT_STATUS

    stage1_rec = recommend_stage1_encoder(hw)
    out: dict[str, Any] = {
        "hardware": hw.to_dict(),
        "backend_support_status": dict(BACKEND_SUPPORT_STATUS),
        "non_cuda_notice": "Non-CUDA accelerator backends (ROCm/NPU/MPS/XPU) are currently unavailable (abstraction layer only; planned on long-term roadmap).",
        "moe_scope_notice": "MoE support covers validated model adapters with manual verification rather than universal zero-code MoE execution.",
        "plugins": {
            "accelerator_probes": list_accelerator_probes(),
            "policy_strategies": list_policy_strategies(),
            "model_families": list_model_families(),
            "lora_mappers": list_lora_mappers(),
        },
        "recommended_stage1_encoder": stage1_rec,
        "recommendations": recommendations,
    }
    if checkpoint_info is not None:
        out["checkpoint_inspection"] = checkpoint_info

    scan_dir_arg = getattr(args, "scan_dir", None)
    scanned: list[dict[str, Any]] | None = None
    if scan_dir_arg:
        scanned = _scan_safetensors_dir(
            Path(scan_dir_arg),
            hw=hw,
            width=args.width,
            height=args.height,
            frames=args.frames,
            te_profile=getattr(args, "te_profile", None),
        )
        out["scanned_checkpoints"] = scanned

    self_test_res: dict[str, Any] | None = None
    if getattr(args, "run_tests", False):
        self_test_res = _run_probe_self_tests()
        out["self_test"] = self_test_res

    if getattr(args, "human", False):
        print(f"[OrbitX2V Probe] backend={hw.backend} vendor={hw.vendor} topology={hw.topology_kind}")
        if hw.backend != "cuda":
            print("  notice: Non-CUDA accelerator backends (ROCm/NPU/MPS/XPU) are currently unavailable (roadmap abstraction only).")
        print("  scope: MoE adapters are manually verified per model family; CUDA runtime is primary.")
        if hw.heterogeneity_reason:
            print(f"  topology_note: {hw.heterogeneity_reason}")
        print(
            f"  host_ram: {hw.host.effective_available_gib:.2f}/{hw.host.ram_total_gib:.2f} GiB effective free, {hw.host.cpu_count_logical} CPUs"
        )
        for dev in hw.devices:
            print(
                f"  dev[{dev.index}]: {dev.name} | {dev.vram_total_gib:.2f} GiB | uma={dev.is_unified_memory} | "
                f"arch={dev.arch_version} | fp8={dev.fp8_supported} | perf={dev.relative_perf_score}"
            )
        if checkpoint_info is not None:
            print(
                f"  checkpoint: {checkpoint_info['detected_family']} ({checkpoint_info['detected_variant']}, "
                f"conf={checkpoint_info['confidence']}, {checkpoint_info['signature']['total_gib']} GiB, {checkpoint_info['signature']['num_blocks']} blocks)"
            )
        for label, item in recommendations.items():
            best = item["best_plan"]
            if best:
                print(
                    f"  -> {label}: paradigm={best['paradigm']} feasible={best['feasible']} "
                    f"oom_risk={best['oom_risk']} peak_vram={best['estimated_peak_vram_gib']} GiB"
                )
        print(
            f"  stage1_encoder: mode={stage1_rec['recommended_mode']} -> {stage1_rec['recommended_encoder']} "
            f"(workflow={stage1_rec['comfyui_workflow']})"
        )
        if scanned is not None:
            print(f"  scanned_checkpoints ({len(scanned)} found under {scan_dir_arg}):")
            for entry in scanned:
                if "error" in entry:
                    print(f"    * {entry['rel_path']}: ERROR {entry['error']}")
                else:
                    best = entry["best_plan"]
                    plan_str = (
                        f"-> {best.get('paradigm')} (peak={best.get('estimated_peak_vram_gib')} GiB, risk={best.get('oom_risk')})"
                        if best
                        else f"-> skipped ({entry.get('asset_role', 'non_dit_auxiliary')})"
                    )
                    print(
                        f"    * {entry['rel_path']}: family={entry['detected_family']} ({entry['detected_variant']}, "
                        f"conf={entry['confidence']}, {entry['size_gib']} GiB, {entry['num_blocks']} blocks) {plan_str}"
                    )
        if self_test_res is not None:
            print(f"  self_test: passed={self_test_res['passed']} ({self_test_res['summary']})")
    else:
        print(json.dumps(out, indent=2, ensure_ascii=False))

    if self_test_res is not None and not self_test_res["passed"]:
        raise SystemExit(int(self_test_res["returncode"]))


def _cmd_topology(args: argparse.Namespace) -> None:
    from .backends import recommend_topology
    from .parallel import estimate_sp_comm_overhead_ms

    topo = recommend_topology(args.profile, workload=args.workload)
    bw_gbps = 900.0 if "nvlink" in topo.interconnect.lower() and "c2c" not in topo.interconnect.lower() else (
        273.0 if "273" in topo.interconnect else 64.0
    )
    sp_est = estimate_sp_comm_overhead_ms(
        seq_len=int(args.sp_seq_len),
        hidden_dim=int(args.hidden_dim),
        sp_degree=topo.sp_degree,
        num_blocks=int(args.num_blocks),
        interconnect_gbps=bw_gbps,
    )
    print(json.dumps({"topology": asdict(topo), "sp_comm_estimate": sp_est}, indent=2))


def _resolve_single_asset_source(
    cli_path: str | None,
    cli_name: str | None,
    preset_path: str | None,
    preset_name: str | None,
    *,
    default_name: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve a single winning asset source: CLI path > CLI name > preset path > preset name > default."""
    if cli_path:
        return str(cli_path), None
    if cli_name:
        return None, str(cli_name)
    if preset_path:
        return str(preset_path), None
    if preset_name:
        return None, str(preset_name)
    return None, default_name


def _resolve_dense_vae_and_resident_opts(
    cfg: dict[str, Any],
    *,
    video_vae_arg: str | None,
    fast_vae_arg: str | None,
    resident_arg: bool,
) -> tuple[str, str | None, bool]:
    """Resolve Stage-1 encode video VAE, optional decode-only fast VAE, and resident flag from CLI + preset."""
    encode_vae_cfg = cfg.get("encode_video_vae_name")
    raw_video_vae = video_vae_arg or encode_vae_cfg or cfg.get("video_vae_name") or "minimax_h3_video_vae_fp16.safetensors"
    fast_vae = fast_vae_arg if fast_vae_arg is not None else cfg.get("fast_video_vae_path")
    if (
        fast_vae is None
        and video_vae_arg is None
        and encode_vae_cfg
        and cfg.get("video_vae_name")
        and str(cfg["video_vae_name"]) != str(encode_vae_cfg)
        and "fast" in str(cfg["video_vae_name"]).lower()
    ):
        fast_vae = str(cfg["video_vae_name"])

    if resident_arg:
        resident_mode = True
    elif cfg.get("resident") is not None:
        resident_mode = bool(cfg.get("resident"))
    else:
        resident_mode = bool(cfg.get("runtime_paradigm") == "uma_resident" and cfg.get("offload") is False)
    return str(raw_video_vae), (str(fast_vae) if fast_vae is not None else None), resident_mode


def _resolve_model_subpath(
    raw_path: str | Path | None,
    models_dir: str | Path,
    subdirs: tuple[str, ...],
) -> str | None:
    if raw_path is None:
        return None
    cand = Path(raw_path)
    if cand.is_absolute():
        return str(cand)
    if cand.exists():
        return str(cand.resolve())
    root = Path(models_dir)
    for rel_cand in (root / cand, *(root / sub / cand.name for sub in subdirs)):
        if rel_cand.exists():
            return str(rel_cand.resolve())
    return str(raw_path)


def _cmd_dense(args: argparse.Namespace) -> None:
    from .dense.runner import DEFAULT_COMFYUI_ROOT, DEFAULT_MODELS_DIR, MiniMaxH3Runner

    cfg = _load_preset(args.preset)
    preset_stem = Path(args.preset).stem.lower() if args.preset else ""
    if args.preset:
        resolved_route = _resolve_preset_route(cfg, preset_stem)
        if resolved_route == "wan22":
            raise ValueError("Wan2.2 presets use `orbit_x2v.adapters.Wan22DualExpertAdapter`, not `orbit-x2v dense`.")
        if resolved_route == "rpc_hub":
            raise ValueError("Disaggregated RPC hub presets use `orbit_x2v.parallel.disaggregated_rpc.StageRPCServer`, not `orbit-x2v dense`.")
        if resolved_route == "magi2":
            raise ValueError("MAGI-2 presets use `orbit-x2v magi2-plan` or `orbit_x2v.adapters.Magi2MoEAdapter`, not `orbit-x2v dense`.")
        if resolved_route == "moe":
            raise ValueError("MoE presets must be launched with `orbit-x2v run --preset ...`, not `orbit-x2v dense`.")
        if resolved_route and resolved_route != "dense":
            raise ValueError(f"Unsupported preset route {resolved_route!r} for `orbit-x2v dense`.")
    prompt_val = args.prompt
    if args.prompt_file:
        raw = json.loads(Path(args.prompt_file).read_text(encoding="utf-8"))
        prompt_val = str(raw.get("caption", raw.get("prompt", raw)))
    if not prompt_val:
        raise ValueError("Pass --prompt or --prompt-file for dense generation.")

    models_dir = str(args.models_dir or os.environ.get("ORBIT_X2V_H3_MODELS_DIR") or cfg.get("models_dir") or DEFAULT_MODELS_DIR)
    comfyui_root = str(args.comfyui_root or os.environ.get("ORBIT_X2V_COMFYUI_ROOT") or cfg.get("comfyui_root") or DEFAULT_COMFYUI_ROOT)
    unet_path = _resolve_model_subpath(
        args.unet or cfg.get("unet_path"),
        models_dir,
        ("diffusion_models", "diffusion_models_pruned"),
    )
    if not unet_path:
        raise ValueError("Missing --unet or preset unet_path.")
    regen_unet_path = _resolve_model_subpath(
        getattr(args, "regen_unet", None) or cfg.get("regen_unet_path"),
        models_dir,
        ("diffusion_models_pruned", "diffusion_models"),
    )
    latent_upscaler_path = _resolve_model_subpath(
        getattr(args, "latent_upscaler", None) or cfg.get("latent_upscaler_path"),
        models_dir,
        ("regen_2k/latent_upsampler", "latent_upscale_models"),
    )

    raw_keep = args.keep_gpu_blocks if args.keep_gpu_blocks is not None else cfg.get("keep_gpu_blocks")
    if isinstance(raw_keep, str) and raw_keep.strip().lstrip("+-").isdigit():
        keep_gpu_blocks: int | str | None = int(raw_keep.strip())
    else:
        keep_gpu_blocks = raw_keep

    resolved_video_vae_name, fast_vae_path, resident_mode = _resolve_dense_vae_and_resident_opts(
        cfg,
        video_vae_arg=args.video_vae,
        fast_vae_arg=args.fast_vae,
        resident_arg=bool(args.resident),
    )
    if fast_vae_path and not Path(fast_vae_path).is_absolute():
        cand = Path(fast_vae_path)
        if cand.exists():
            fast_vae_path = str(cand.resolve())
        else:
            for rel_vae in (
                Path(models_dir) / cand,
                Path(models_dir) / "vae" / cand.name,
                Path(models_dir) / "regen_2k/vae_fast" / cand.name,
            ):
                if rel_vae.exists():
                    fast_vae_path = str(rel_vae.resolve())
                    break

    stage1_budget = (
        float(args.stage1_vram_budget_gb)
        if args.stage1_vram_budget_gb is not None
        else (float(cfg["stage1_vram_budget_gb"]) if cfg.get("stage1_vram_budget_gb") is not None else None)
    )
    fast_disk_opt = True if args.fast_disk else cfg.get("fast_disk")
    ref_images = args.ref_image if args.ref_image else cfg.get("ref_images")
    ref_videos = args.ref_video if getattr(args, "ref_video", None) else cfg.get("ref_videos")
    include_ref_video_audio = not bool(getattr(args, "no_ref_video_audio", False) or cfg.get("no_ref_video_audio", False))
    ref_audios = args.ref_audio if args.ref_audio else cfg.get("ref_audios")
    cfg_task = str(cfg.get("task", "")).strip().lower()
    is_ph3_flag = bool(getattr(args, "is_ph3", False) or cfg.get("is_ph3", False))
    if is_ph3_flag and args.task in ("fl2va", "ref2va"):
        raise ValueError("--is-ph3 / preset is_ph3=true is only valid for image mode (--task image or --task auto), not video tasks.")
    if args.task and args.task != "auto":
        eff_task = str(args.task)
    elif is_ph3_flag or cfg_task == "image":
        eff_task = "image"
    elif ref_images or ref_videos or ref_audios:
        eff_task = "ref2va"
    else:
        eff_task = cfg_task or "fl2va"
    ref_image_size = str(args.ref_image_size or cfg.get("ref_image_size", "match"))

    builtin_regen_profiles: dict[str, list[float]] = {
        "balanced": [0.5, 0.3, 0.12, 0.0],
        "text_preserve": [0.3, 0.18, 0.08, 0.0],
        "creative": [0.909375, 0.8571428571428571, 0.6666666666666666, 0.0],
    }
    raw_regen = getattr(args, "regen_profile", None)
    _IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    eff_image_vae_path, eff_image_vae_name = _resolve_single_asset_source(
        getattr(args, "video_vae_path", None),
        args.video_vae,
        cfg.get("image_vae_path") or cfg.get("video_vae_path"),
        cfg.get("image_vae_name") or cfg.get("video_vae_name"),
    )
    encode_vae_cfg = cfg.get("encode_video_vae_name")
    preset_video_vae_name = encode_vae_cfg or cfg.get("video_vae_name")
    eff_video_vae_path, eff_video_vae_name = _resolve_single_asset_source(
        getattr(args, "video_vae_path", None),
        args.video_vae,
        cfg.get("video_vae_path"),
        preset_video_vae_name,
    )
    eff_clip_path, eff_clip_name = _resolve_single_asset_source(
        getattr(args, "clip_path", None),
        getattr(args, "clip_name", None),
        cfg.get("clip_path"),
        cfg.get("clip_name"),
    )

    pi_h3_adapter = getattr(args, "pi_h3_adapter", None) or cfg.get("pi_h3_adapter")
    pi_h3_strength = float(
        args.pi_h3_strength if getattr(args, "pi_h3_strength", None) is not None else cfg.get("pi_h3_strength", 1.0)
    )
    pi_h3_dwd = not bool(getattr(args, "no_pi_h3_dwd", False) or cfg.get("no_pi_h3_dwd", False))
    pi_h3_final_step_scale = float(
        args.pi_h3_final_step_scale
        if getattr(args, "pi_h3_final_step_scale", None) is not None
        else cfg.get("pi_h3_final_step_scale", 0.5)
    )
    pi_h3_skip_mismatched_lora = bool(
        getattr(args, "pi_h3_skip_mismatched_lora", False) or cfg.get("pi_h3_skip_mismatched_lora", False)
    )

    if eff_task == "image":
        if ref_videos:
            raise ValueError("Image mode (--task image / --is-ph3) does not accept --ref-video.")
        if ref_audios:
            raise ValueError("Image mode (--task image / --is-ph3) does not accept --ref-audio.")
        if pi_h3_adapter:
            raise ValueError("Image mode (--task image / --is-ph3) does not accept --pi-h3-adapter.")
        if raw_regen is not None and str(raw_regen).strip().lower() != "none":
            raise ValueError("Image mode (--task image / --is-ph3) does not accept --regen-profile.")
        if Path(args.output).suffix.lower() not in _IMAGE_SUFFIXES:
            raise ValueError(
                f"Image mode writes an image file, got unsupported suffix {Path(args.output).suffix!r} for --output {args.output!r}; pass one of {sorted(_IMAGE_SUFFIXES)} (e.g. output.png)."
            )
        if is_ph3_flag and not eff_clip_path and not eff_clip_name:
            raise ValueError(
                "P-H3 image mode (--is-ph3) requires the P-H3 Qwen3-VL-4B text encoder via --clip-path or --clip-name (cannot default to qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors)."
            )
        if is_ph3_flag and not eff_image_vae_path and not eff_image_vae_name:
            raise ValueError(
                "P-H3 image mode (--is-ph3) requires a P-H3 image VAE via --video-vae-path or --video-vae (cannot default to minimax_h3_image_vae_fp16.safetensors)."
            )
    if eff_task == "image" or (raw_regen is not None and str(raw_regen).strip().lower() == "none"):
        regen_profile = None
    else:
        regen_profile = raw_regen or cfg.get("regen_profile")
    custom_sigmas = None
    if regen_profile:
        profiles = dict(builtin_regen_profiles)
        if isinstance(cfg.get("regen_profiles"), dict):
            profiles.update(cfg["regen_profiles"])
        custom_sigmas = profiles.get(str(regen_profile))
        if custom_sigmas is None:
            raise ValueError(
                f"Unknown regen_profile {regen_profile!r}; available: {sorted(profiles.keys())} (or 'none')"
            )

    runner = MiniMaxH3Runner(
        comfyui_root=comfyui_root,
        models_dir=models_dir,
        vram_budget_gb=float(args.vram_budget_gb if args.vram_budget_gb is not None else cfg.get("vram_budget_gb", 16.0)),
        resident=resident_mode,
        stage1_vram_budget_gb=stage1_budget,
        fast_disk=fast_disk_opt,
    )
    try:
        if eff_task == "image":
            res_dict = runner.generate_image(
                unet_path=unet_path,
                prompt=prompt_val,
                output_png=args.output,
                ref_images=ref_images,
                width=int(args.width if args.width is not None else cfg.get("width", 1024)),
                height=int(args.height if args.height is not None else cfg.get("height", 1024)),
                steps=int(args.steps if args.steps is not None else cfg.get("steps", 20)),
                sampler_name=str(args.sampler or cfg.get("sampler", "euler")),
                scheduler_name=str(args.scheduler or cfg.get("scheduler", "simple")),
                seed=int(args.seed if args.seed is not None else cfg.get("seed", 9202)),
                clip_name=eff_clip_name if is_ph3_flag else str(eff_clip_name or "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
                clip_path=eff_clip_path,
                image_vae_name=eff_image_vae_name if is_ph3_flag else str(eff_image_vae_name or "minimax_h3_image_vae_fp16.safetensors"),
                image_vae_path=eff_image_vae_path,
                is_ph3=is_ph3_flag,
                pruned_loader=bool(not args.no_pruned_loader and cfg.get("pruned_loader", True)),
                keep_gpu_blocks=keep_gpu_blocks,
                mlp_chunk_size=(
                    int(args.mlp_chunk_size)
                    if args.mlp_chunk_size is not None
                    else (int(cfg["mlp_chunk_size"]) if cfg.get("mlp_chunk_size") is not None else None)
                ),
                runtime_paradigm=cfg.get("runtime_paradigm"),
                sage_fp8_attention=bool(args.sage_fp8 or cfg.get("sage_fp8_attention", False)),
                step_cache_thresh=float(
                    args.step_cache_thresh if args.step_cache_thresh is not None else cfg.get("step_cache_thresh", 0.0)
                ),
            )
            print(json.dumps(res_dict, indent=2))
            return
        res = runner.generate(
            unet_path=unet_path,
            prompt=prompt_val,
            output_mp4=args.output,
            first_frame=args.first_frame,
            last_frame=args.last_frame,
            task=eff_task,
            ref_images=ref_images,
            ref_videos=ref_videos,
            include_ref_video_audio=include_ref_video_audio,
            ref_audios=ref_audios,
            ref_image_size=ref_image_size,
            width=int(args.width if args.width is not None else cfg.get("width", 1024)),
            height=int(args.height if args.height is not None else cfg.get("height", 576)),
            length=int(args.length if args.length is not None else cfg.get("length", 124)),
            steps=int(args.steps if args.steps is not None else cfg.get("steps", 20)),
            sampler_name=str(args.sampler or cfg.get("sampler", "euler")),
            scheduler_name=str(args.scheduler or cfg.get("scheduler", "simple")),
            seed=int(args.seed if args.seed is not None else cfg.get("seed", 9202)),
            clip_name=str(eff_clip_name or "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
            clip_path=eff_clip_path,
            video_vae_name=str(eff_video_vae_name or resolved_video_vae_name),
            video_vae_path=eff_video_vae_path,
            audio_vae_name=str(args.audio_vae or cfg.get("audio_vae_name", "minimax_h3_audio_vae_fp32.safetensors")),
            fast_video_vae_path=fast_vae_path,
            pruned_loader=bool(not args.no_pruned_loader and cfg.get("pruned_loader", True)),
            keep_gpu_blocks=keep_gpu_blocks,
            mlp_chunk_size=(
                int(args.mlp_chunk_size)
                if args.mlp_chunk_size is not None
                else (int(cfg["mlp_chunk_size"]) if cfg.get("mlp_chunk_size") is not None else None)
            ),
            runtime_paradigm=cfg.get("runtime_paradigm"),
            sage_fp8_attention=bool(args.sage_fp8 or cfg.get("sage_fp8_attention", False)),
            step_cache_thresh=float(
                args.step_cache_thresh if args.step_cache_thresh is not None else cfg.get("step_cache_thresh", 0.0)
            ),
            ffmpeg_preset=str(args.ffmpeg_preset or cfg.get("ffmpeg_preset", "slow")),
            custom_sigmas=None if regen_unet_path is not None else custom_sigmas,
            regen_unet_path=regen_unet_path,
            latent_upscaler_path=latent_upscaler_path,
            regen_width=int(
                args.regen_width if getattr(args, "regen_width", None) is not None else cfg.get("regen_width", 1920)
            ),
            regen_height=int(
                args.regen_height if getattr(args, "regen_height", None) is not None else cfg.get("regen_height", 1080)
            ),
            regen_seed=(
                int(args.regen_seed)
                if getattr(args, "regen_seed", None) is not None
                else (int(cfg["regen_seed"]) if cfg.get("regen_seed") is not None else None)
            ),
            regen_sigmas=custom_sigmas if regen_unet_path is not None else None,
            pi_h3_adapter=pi_h3_adapter,
            pi_h3_strength=pi_h3_strength,
            pi_h3_dwd=pi_h3_dwd,
            pi_h3_final_step_scale=pi_h3_final_step_scale,
            pi_h3_skip_mismatched_lora=pi_h3_skip_mismatched_lora,
        )
    finally:
        runner.close()
    print(json.dumps(asdict(res), indent=2))


def _cmd_run(args: argparse.Namespace) -> None:
    cfg = _load_preset(args.preset)
    preset_stem = Path(args.preset).stem.lower() if args.preset else ""
    if args.preset:
        resolved_route = _resolve_preset_route(cfg, preset_stem)
        if resolved_route == "wan22":
            raise NotImplementedError(
                "Wan2.2-A14B dual-expert handoff is currently exposed via the Python API "
                "(orbit_x2v.adapters.Wan22DualExpertAdapter) and is not yet wired to `orbit-x2v run`."
            )
        if resolved_route == "rpc_hub":
            raise ValueError(
                "Disaggregated RPC hub presets must be launched with `orbit_x2v.parallel.disaggregated_rpc.StageRPCServer`, not `orbit-x2v run`."
            )
        if resolved_route == "dense":
            raise ValueError("Dense MiniMax-H3 presets must be launched with `orbit-x2v dense --preset ...`.")
        if resolved_route == "magi2":
            raise ValueError(
                "MAGI-2-114B presets use `orbit-x2v magi2-plan --paradigm single|dual_pp` or the Python `orbit_x2v.adapters.Magi2MoEAdapter` API, not `orbit-x2v run`."
            )
        if resolved_route and resolved_route != "moe":
            raise ValueError(f"Unsupported preset route {resolved_route!r} for `orbit-x2v run`.")

    import gc

    import numpy as np
    import torch

    os.environ.setdefault("LINGBOT_MOE_REORDER_BACKEND", "triton_pack")
    os.environ.setdefault("LINGBOT_MOE_RESTORE_BACKEND", "triton")

    model_ref = args.model_root or cfg.get("model_root") or "WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static"
    model_root = _resolve_model_root(str(model_ref))
    if str(model_root) not in sys.path:
        sys.path.insert(0, str(model_root))

    import lingbot_sdnq_runtime
    from diffusers import AutoencoderKLWan
    from diffusers.utils import export_to_video
    from lingbot_video.pipeline_lingbot_video import DEFAULT_NEGATIVE_PROMPT, LingBotVideoPipeline

    from .adapters.lingbot import LingBotMoEAdapter
    from .dense.loader import _should_drop_page_cache
    from .pinned_memory import fadvise_dontneed, malloc_trim
    from .scheduler import MoEDenoiseRunner, StageIsolatedPipeline

    prompt = args.prompt
    if not prompt and args.prompt_file:
        pf = Path(args.prompt_file)
        if pf.suffix == ".json":
            raw_p = json.loads(pf.read_text(encoding="utf-8"))
            prompt = raw_p["prompt"] if "prompt" in raw_p else json.dumps(raw_p.get("caption", raw_p), ensure_ascii=False)
        else:
            prompt = pf.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("Provide --prompt or --prompt-file.")

    vram_gb = float(args.vram_budget_gb if args.vram_budget_gb is not None else cfg.get("vram_budget_gb", 16.0))
    width = int(args.width if args.width is not None else cfg.get("width", 832))
    height = int(args.height if args.height is not None else cfg.get("height", 480))
    num_frames = int(args.num_frames if args.num_frames is not None else cfg.get("num_frames", 25))
    steps = int(args.steps if args.steps is not None else cfg.get("steps", 20))
    guidance_scale = float(args.guidance_scale if args.guidance_scale is not None else cfg.get("guidance_scale", 3.0))
    shift = float(args.shift if args.shift is not None else cfg.get("shift", 3.0))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 4201))
    step_cache_thresh = float(
        args.step_cache_thresh if args.step_cache_thresh is not None else cfg.get("step_cache_thresh", 0.0)
    )
    moe_top_k = int(args.moe_top_k if args.moe_top_k is not None else cfg.get("moe_top_k", 0))
    pin_layer0_full = bool(not args.no_pin_layer0 and cfg.get("pin_layer0_full", True))
    vae_tiling = bool(not args.no_vae_tiling and cfg.get("vae_tiling", True))
    kernel_mode = str(args.kernel_mode if args.kernel_mode is not None else cfg.get("kernel_mode", "fused_w4a16"))
    precision_mode = str(
        args.precision_mode if args.precision_mode is not None else cfg.get("precision_mode", "fast")
    )
    attn_backend = str(args.attn_backend if args.attn_backend is not None else cfg.get("attn_backend", "auto"))
    fuse_adaln = bool(not args.no_fuse_adaln and cfg.get("fuse_adaln", True))
    fuse_qk_rope = bool(not args.no_fuse_qk_rope and cfg.get("fuse_qk_rope", True))

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with lingbot_sdnq_runtime._patch_qwen_loader():
        pipe = LingBotVideoPipeline.from_pretrained(
            str(model_root),
            transformer=None,
            vae=None,
            trust_remote_code=True,
            torch_dtype={"default": torch.bfloat16, "text_encoder": torch.bfloat16},
        )
    stage_pipe = StageIsolatedPipeline(
        pipe,
        device="cuda",
        enable_vae_tiling=vae_tiling,
        enable_vae_slicing=vae_tiling,
    )
    pipe_load_s = time.perf_counter() - t0

    # Stage 1: Encode prompts and free text_encoder + OS page cache before loading 18G Transformer
    t_enc0 = time.perf_counter()
    p_emb, p_mask, n_emb, n_mask = stage_pipe.encode_prompts(
        prompt, DEFAULT_NEGATIVE_PROMPT, keep_text_encoder_on_cpu=False, free_text_encoder=True
    )
    te_dir = model_root / "text_encoder"
    if te_dir.is_dir():
        for sf in sorted(te_dir.glob("*.safetensors")):
            if _should_drop_page_cache(sf):
                fadvise_dontneed(sf)
    gc.collect()
    malloc_trim(0)
    enc_s = time.perf_counter() - t_enc0

    latent_t = (num_frames - 1) // 4 + 1
    expected_tokens = latent_t * (height // 16) * (width // 16) * (2 if args.batch_cfg else 1) + 256

    # Stage 2: Load Transformer (placing Tier-1 directly on GPU), denoise, then release before Stage-3 VAE
    t_adp0 = time.perf_counter()
    adapter = LingBotMoEAdapter.from_pretrained(
        model_root,
        vram_budget_gb=vram_gb,
        dequant_chunk_experts=int(cfg.get("dequant_chunk", 64)),
        ring_layers=int(cfg.get("ring_layers", 2)),
        expected_num_tokens=expected_tokens,
        measure_pcie=True,
        defer_gpu_alloc=False,
        step_cache_thresh=step_cache_thresh,
        step_cache_warmup=int(cfg.get("step_cache_warmup", 4)),
        step_cache_tail=int(cfg.get("step_cache_tail", 3)),
        step_cache_max_skips=int(cfg.get("step_cache_max_skips", 2)),
        moe_top_k=moe_top_k,
        pin_layer0_full=pin_layer0_full,
        kernel_mode=kernel_mode,
        fuse_adaln=fuse_adaln,
        fuse_qk_rope=fuse_qk_rope,
        attn_backend=attn_backend,
        precision_mode=precision_mode,
        device="cuda",
    )
    adapter_load_s = time.perf_counter() - t_adp0

    adapter_closed = False
    try:
        t_den0 = time.perf_counter()
        gen = torch.Generator(device="cuda").manual_seed(seed)
        latents = torch.randn((1, 16, latent_t, height // 8, width // 8), generator=gen, device="cuda", dtype=torch.float32)

        runner = MoEDenoiseRunner(pipe.scheduler)
        latents, step_counts = runner.run(
            moe_adapter=adapter,
            latents=latents,
            prompt_embeds=p_emb,
            prompt_mask=p_mask,
            neg_embeds=n_emb,
            neg_mask=n_mask,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            shift=shift,
            generator=gen,
            batch_cfg=args.batch_cfg,
            device=torch.device("cuda"),
        )
        hw_dict = adapter.hw.to_dict()
        plan_dict = adapter.plan.to_dict()
        engine_stats = dict(adapter.engine.stats) if adapter.engine is not None else {}
        step_cache_stats = dict(adapter.step_cache.stats)
        adapter.close()
        adapter_closed = True
        del adapter
        gc.collect()
        malloc_trim(0)
        den_s = time.perf_counter() - t_den0
    finally:
        if not adapter_closed:
            adapter.close()

    # Stage 3: Deferred VAE load -> decode -> release
    t_vae0 = time.perf_counter()
    vae = AutoencoderKLWan.from_pretrained(str(model_root), subfolder="vae", torch_dtype=torch.float32)
    pipe.vae = vae
    frames = stage_pipe.decode_latents(latents, offload_vae_after=True)
    torch.cuda.synchronize()
    pipe.vae = None
    del vae
    gc.collect()
    malloc_trim(0)
    vae_s = time.perf_counter() - t_vae0

    load_s = pipe_load_s + adapter_load_s
    gen_s = enc_s + den_s + vae_s

    arr = np.asarray(frames)
    if arr.ndim == 5 and arr.shape[0] == 1:
        arr = arr[0]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(list(arr), str(out_path), fps=24)

    report = {
        "hardware": hw_dict,
        "tier_plan": plan_dict,
        "engine_stats": engine_stats,
        "step_cache_stats": step_cache_stats,
        "step_counts": step_counts,
        "load_seconds": round(load_s, 3),
        "generation_seconds": round(gen_s, 3),
        "torch_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024.0**2), 2),
        "torch_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024.0**2), 2),
        "output": str(out_path),
    }
    print(json.dumps(report, indent=2))


def _cmd_magi2_plan(args: argparse.Namespace) -> None:
    from .adapters.magi2 import compute_magi2_tier1_slots_per_layer

    if args.paradigm == "single":
        k, summary = compute_magi2_tier1_slots_per_layer(
            vram_budget_gb=args.vram_budget_gb,
            num_moe_layers=36,
            backbone_gb=9.941,
            activation_reserve_gb=args.activation_reserve_gb,
        )
        out = {"paradigm": "single", "tier1_experts_per_layer": k, "plan": summary}
    else:
        split_layer = int(args.split_layer)
        # MAGI-2 MoE layers are 2..37 across 40 transformer blocks (0,1 and 38,39 are dense).
        exp0 = max(1, min(36, split_layer - 2))
        exp1 = max(1, 36 - exp0)
        b0 = round(9.941 * (split_layer / 40.0), 3)
        b1 = round(9.941 - b0, 3)
        budget1 = args.vram_budget_gb_gpu1 if args.vram_budget_gb_gpu1 is not None else args.vram_budget_gb
        k0, p0 = compute_magi2_tier1_slots_per_layer(
            vram_budget_gb=args.vram_budget_gb,
            num_moe_layers=exp0,
            backbone_gb=b0,
            activation_reserve_gb=args.activation_reserve_gb,
        )
        k1, p1 = compute_magi2_tier1_slots_per_layer(
            vram_budget_gb=budget1,
            num_moe_layers=exp1,
            backbone_gb=b1,
            activation_reserve_gb=args.activation_reserve_gb,
        )
        out = {
            "paradigm": "dual_pp",
            "split_layer": split_layer,
            "stage0": {"moe_layers": exp0, "tier1_experts_per_layer": k0, "plan": p0},
            "stage1": {"moe_layers": exp1, "tier1_experts_per_layer": k1, "plan": p1},
        }
    print(json.dumps(out, indent=2))


def main() -> None:
    from . import __version__
    from .runtime_primitives import BACKEND_SUPPORT_STATUS

    parser = argparse.ArgumentParser(
        prog="orbit-x2v",
        description="OrbitX2V Unified Engine CLI (Dense MiniMini-H3, LingBot-30B, MAGI-2-114B, and UMA)",
    )
    parser.add_argument("-V", "--version", action="version", version=f"orbit-x2v {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show presets, UMA detection, and local GPU telemetry")
    p_info.set_defaults(func=_cmd_info)

    p_dense = sub.add_parser("dense", help="Run Pruned+SVDQuant Dense MiniMax-H3 / MiniMini-H3 inference (<16G or UMA)")
    p_dense.add_argument("--preset", default=None)
    p_dense.add_argument("--unet", default=None)
    p_dense.add_argument("--comfyui-root", default=None)
    p_dense.add_argument("--models-dir", default=None)
    p_dense.add_argument("--vram-budget-gb", type=float, default=None)
    p_dense.add_argument("--prompt", default=None)
    p_dense.add_argument("--prompt-file", default=None)
    p_dense.add_argument("--first-frame", default=None)
    p_dense.add_argument("--last-frame", default=None)
    p_dense.add_argument("--task", choices=["auto", "fl2va", "ref2va", "image"], default=None)
    p_dense.add_argument("--is-ph3", action="store_true", help="Enable P-H3 image conditioning for P-H3 image checkpoints")
    p_dense.add_argument("--regen-profile", default=None, help="Select custom sigma profile (balanced, text_preserve, creative, or none)")
    p_dense.add_argument("--regen-unet", default=None, help="Stage-2 Regen2K UNET safetensors for 2-stage latent upscale + refine")
    p_dense.add_argument("--latent-upscaler", default=None, help="MiniMax-H3 latent upscaler safetensors for 2-stage Regen2K")
    p_dense.add_argument("--regen-width", type=int, default=None, help="Target width after Stage-2 Regen2K (default 1920)")
    p_dense.add_argument("--regen-height", type=int, default=None, help="Target height after Stage-2 Regen2K (default 1080)")
    p_dense.add_argument("--regen-seed", type=int, default=None, help="Optional noise seed for Stage-2 Regen2K refiner")
    p_dense.add_argument("--ref-image", action="append", default=None, help="Repeatable reference image (<Picture 1..N>)")
    p_dense.add_argument("--ref-video", action="append", default=None, help="Repeatable reference video (<Video 1..3>, 24 fps, 2-15s)")
    p_dense.add_argument("--no-ref-video-audio", action="store_true", help="Do not extract embedded audio track from --ref-video inputs")
    p_dense.add_argument("--ref-audio", action="append", default=None, help="Repeatable reference audio (<Audio 1..N>)")
    p_dense.add_argument("--ref-image-size", choices=["match", "max"], default=None)
    p_dense.add_argument("--stage1-vram-budget-gb", type=float, default=None)
    p_dense.add_argument("--fast-disk", action="store_true")
    p_dense.add_argument("--width", type=int, default=None)
    p_dense.add_argument("--height", type=int, default=None)
    p_dense.add_argument("--length", type=int, default=None)
    p_dense.add_argument("--steps", type=int, default=None)
    p_dense.add_argument("--sampler", default=None)
    p_dense.add_argument("--scheduler", default=None)
    p_dense.add_argument("--seed", type=int, default=None)
    p_dense.add_argument("--clip-name", default=None)
    p_dense.add_argument("--clip-path", default=None, help="Explicit path to text encoder safetensors (e.g. Qwen3.5-9B TE-PK)")
    p_dense.add_argument("--video-vae", default=None)
    p_dense.add_argument("--video-vae-path", default=None, help="Explicit path to Video VAE (e.g. H3-VAE-MT)")
    p_dense.add_argument("--audio-vae", default=None)
    p_dense.add_argument("--no-pruned-loader", action="store_true")
    p_dense.add_argument("--keep-gpu-blocks", type=str, default=None)
    p_dense.add_argument("--mlp-chunk-size", type=int, default=None)
    p_dense.add_argument("--resident", action="store_true")
    p_dense.add_argument("--sage-fp8", action="store_true")
    p_dense.add_argument("--step-cache-thresh", type=float, default=None)
    p_dense.add_argument("--fast-vae", default=None)
    p_dense.add_argument("--ffmpeg-preset", default=None)
    p_dense.add_argument("--pi-h3-adapter", default=None, help="Path to a pi-H3 2/4-step adapter safetensors")
    p_dense.add_argument("--pi-h3-strength", type=float, default=None, help="pi-H3 LoRA adapter strength (default 1.0)")
    p_dense.add_argument("--no-pi-h3-dwd", action="store_true", help="Decode pi-H3 latents with Video VAE instead of DWD pixel head")
    p_dense.add_argument("--pi-h3-final-step-scale", type=float, default=None, help="pi-H3 scheduler final_step_size_scale (default 0.5 for pi-H3 1.5)")
    p_dense.add_argument(
        "--pi-h3-skip-mismatched-lora",
        action="store_true",
        help="Experimental: skip pi-H3 LoRA keys whose width mismatches pruned MLP blocks instead of failing fast",
    )
    p_dense.add_argument("--output", required=True)
    p_dense.set_defaults(func=_cmd_dense)

    p_run = sub.add_parser("run", help="Run OrbitX2V Tiered-Streaming MoE inference (<12G / <16G)")
    p_run.add_argument("--preset", default=None)
    p_run.add_argument("--model-root", default=None)
    p_run.add_argument("--prompt", default=None)
    p_run.add_argument("--prompt-file", default=None)
    p_run.add_argument("--vram-budget-gb", type=float, default=None)
    p_run.add_argument("--width", type=int, default=None)
    p_run.add_argument("--height", type=int, default=None)
    p_run.add_argument("--num-frames", type=int, default=None)
    p_run.add_argument("--steps", type=int, default=None)
    p_run.add_argument("--guidance-scale", type=float, default=None)
    p_run.add_argument("--shift", type=float, default=None)
    p_run.add_argument("--seed", type=int, default=None)
    p_run.add_argument("--step-cache-thresh", type=float, default=None)
    p_run.add_argument("--moe-top-k", type=int, default=None)
    p_run.add_argument("--kernel-mode", choices=["fused_w4a16", "cublas_exact"], default=None)
    p_run.add_argument("--precision-mode", choices=["fast", "exact"], default=None)
    p_run.add_argument("--attn-backend", choices=["auto", "native", "flash", "cudnn", "sage_fp8"], default=None)
    p_run.add_argument("--no-fuse-adaln", action="store_true")
    p_run.add_argument("--no-fuse-qk-rope", action="store_true")
    p_run.add_argument("--batch-cfg", action="store_true")
    p_run.add_argument("--no-pin-layer0", action="store_true")
    p_run.add_argument("--no-vae-tiling", action="store_true")
    p_run.add_argument("--output", required=True)
    p_run.set_defaults(func=_cmd_run)

    p_m2 = sub.add_parser("magi2-plan", help="Pure-CPU capacity planning for MAGI-2-preview 114B NVFP4")
    p_m2.add_argument("--paradigm", choices=["single", "dual_pp"], default="single")
    p_m2.add_argument("--vram-budget-gb", type=float, default=44.0)
    p_m2.add_argument("--vram-budget-gb-gpu1", type=float, default=None)
    p_m2.add_argument("--split-layer", type=int, default=22)
    p_m2.add_argument("--activation-reserve-gb", type=float, default=12.0)
    p_m2.set_defaults(func=_cmd_magi2_plan)

    p_topo = sub.add_parser("topology", help="Recommend cluster/GPU parallel & concurrency topology")
    p_topo.add_argument(
        "--profile",
        required=True,
        help="Hardware profile tier (e.g. discrete_32g_pcie, discrete_48g_pcie, discrete_96g_pcie, datacenter_80g_nvlink, unified_128g_uma, heterogeneous_dual_pcie)",
    )
    p_topo.add_argument("--workload", default="h3_576p", choices=("h3_576p", "h3_1080p", "h3_2k"))
    p_topo.add_argument("--sp-seq-len", type=int, default=133000)
    p_topo.add_argument("--hidden-dim", type=int, default=5376)
    p_topo.add_argument("--num-blocks", type=int, default=50)
    p_topo.set_defaults(func=_cmd_topology)

    p_probe = sub.add_parser(
        "probe",
        help="Probe local hardware via plugins, inspect checkpoints/directories, run self-tests, and recommend OOM-safe plans",
    )
    p_probe.add_argument("--model", default="all", help="Safetensors checkpoint path, builtin workload key, or 'all'")
    p_probe.add_argument("--scan-dir", default=None, help="Directory to scan .safetensors headers and recommend plans per checkpoint")
    p_probe.add_argument("--run-tests", action="store_true", help="Run CPU unit test suite via pytest (preserving PYTHONPATH)")
    p_probe.add_argument("--width", type=int, default=None)
    p_probe.add_argument("--height", type=int, default=None)
    p_probe.add_argument("--frames", type=int, default=None)
    p_probe.add_argument("--backend", default="auto", help="Preferred hardware backend plugin (auto, cuda, rocm, mps, cpu, or custom)")
    p_probe.add_argument("--te-profile", default=None, help="Optional text encoder profile (e.g. qwen35_9b_te_pk for H3-Image)")
    p_probe.add_argument("--measure-bandwidth", action="store_true")
    p_probe.add_argument("--human", action="store_true", help="Print concise human-readable summary instead of JSON")
    p_probe.set_defaults(func=_cmd_probe)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
