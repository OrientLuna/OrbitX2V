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
                        "rel_path": ckpt_p.relative_to(base).as_posix(),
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
                    "rel_path": ckpt_p.relative_to(base).as_posix(),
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
            scanned.append({"path": str(ckpt_p), "rel_path": ckpt_p.relative_to(base).as_posix(), "error": str(exc)})
    return scanned


def _run_probe_self_tests() -> dict[str, Any]:
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    tests_dir = repo_root / "tests"
    if (repo_root / "pyproject.toml").is_file() and (repo_root / "orbit_x2v").is_dir() and tests_dir.is_dir():
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"}
        cmd = [
            sys.executable, "-X", "utf8", "-c",
            "import sys; sys.path.insert(0, sys.argv.pop(1)); import pytest; sys.exit(pytest.main())",
            str(repo_root),
            "-q",
            str(tests_dir),
            "--ignore",
            str(tests_dir / "test_orbit_x2v.py"),
        ]
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, encoding="utf-8", errors="replace", check=False)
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
    from .magi2_plan import compute_magi2_tier1_slots_per_layer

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


def _cmd_validate(args: argparse.Namespace) -> None:
    from .core.contracts import JobSpec

    raw_files = args.job_file
    files = list(raw_files) if isinstance(raw_files, (list, tuple)) else [str(raw_files)]
    if len(files) == 1:
        spec = JobSpec.load_json(files[0])
        errors = spec.validate()
        payload = {"ok": len(errors) == 0, "job_id": spec.job_id, "operation": spec.operation, "errors": errors}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        if errors:
            sys.exit(2)
        return

    results = []
    all_ok = True
    for fp in files:
        spec = JobSpec.load_json(fp)
        errors = spec.validate()
        ok = len(errors) == 0
        if not ok:
            all_ok = False
        results.append(
            {
                "file": str(fp),
                "ok": ok,
                "job_id": spec.job_id,
                "operation": spec.operation,
                "errors": errors,
            }
        )
    print(json.dumps({"ok": all_ok, "results": results}, indent=2, ensure_ascii=False))
    if not all_ok:
        sys.exit(2)


def _cmd_job_run(args: argparse.Namespace) -> None:
    from .core.contracts import JobResult, JobSpec, JobStatus, MemoryAdmissionError
    from .worker.supervisor import (
        WorkerSupervisor,
        _acquire_file_lock,
        _reject_symlink,
        _release_file_lock,
        _resolve_device_binding,
    )

    spec = JobSpec.load_json(args.job_file)
    if args.isolation:
        spec.execution["isolation"] = args.isolation
    isolation = str(spec.execution.get("isolation", "job")).strip().lower()
    if isolation == "inproc":
        from .backends.torch_runtime import TorchRuntime, malloc_trim_if_supported
        from .core.contracts import Ownership
        from .worker.admission import check_job_admission
        from .worker.entrypoint import _run_generate, _run_probe, _run_synthetic_smoke
        from .worker.protocol import EventLog, atomic_write_json

        errors = spec.validate()
        if errors:
            res = JobResult(job_id=spec.job_id, status=JobStatus.FAILED.value, exit_code=2, error="; ".join(errors))
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            sys.exit(2)

        if spec.execution.get("emergency_host_min_gib") is not None:
            res = JobResult(
                job_id=spec.job_id,
                status=JobStatus.FAILED.value,
                exit_code=2,
                error="inproc isolation cannot enforce emergency_host_min_gib preemptive termination; use --isolation job",
            )
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            sys.exit(2)

        raw_job_dir = Path(spec.output["directory"]).expanduser()
        _reject_symlink(raw_job_dir, "output.directory")
        job_dir = raw_job_dir.resolve()
        job_dir.mkdir(parents=True, exist_ok=True)
        cancel_path = job_dir / "cancel.request"
        _reject_symlink(cancel_path, "cancel.request")
        events = EventLog(job_dir / "events.jsonl")

        device_str = str(spec.execution.get("device", "cuda:0"))
        lock_key, dev_idx, _ = _resolve_device_binding(device_str, None)
        use_lock = bool(spec.execution.get("use_device_lock", True)) and device_str != "cpu"
        sup_helper = WorkerSupervisor()
        lock_fh = None
        prev_cancel = os.environ.get("ORBIT_CANCEL_FILE")
        prev_iso = os.environ.get("ORBIT_ISOLATED_WORKER")
        try:
            if use_lock:
                sup_helper.lock_dir.mkdir(parents=True, exist_ok=True)
                lock_path = sup_helper._device_lock_path(lock_key)
                _reject_symlink(lock_path, lock_path.name)
                lock_fd = os.open(
                    lock_path,
                    os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                )
                lock_fh = os.fdopen(lock_fd, "a+")
                _acquire_file_lock(lock_fh, nonblocking=False)
                events.emit("lock_acquired", lock_path=str(lock_path), device_key=lock_key)

            import torch  # noqa: F401

            if spec.execution.get("skip_admission") is not True and spec.operation != "probe":
                adm = check_job_admission(spec, device_index=dev_idx, require_cuda_snapshot=True)
                events.emit("admission", phase="inproc_post_lock", **adm.to_dict())
                if not adm.ok:
                    res = JobResult(job_id=spec.job_id, status=JobStatus.OOM.value, exit_code=2, error=adm.reason)
                    atomic_write_json(job_dir / "result.json", res.to_dict())
                    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
                    sys.exit(2)

            os.environ["ORBIT_CANCEL_FILE"] = str(cancel_path)
            os.environ.pop("ORBIT_ISOLATED_WORKER", None)
            runtime = TorchRuntime(ownership=Ownership.STANDALONE_OWNED, malloc_trim_on_release=bool(args.malloc_trim))
            if spec.operation == "probe":
                outputs = _run_probe(spec, events, runtime)
            elif spec.operation == "synthetic_smoke":
                outputs = _run_synthetic_smoke(spec, job_dir, events, runtime)
            else:
                if args.comfyui_dir:
                    os.environ["ORBIT_COMFYUI_DIR"] = str(args.comfyui_dir)
                outputs = _run_generate(spec, job_dir, events, runtime)
            if args.malloc_trim:
                malloc_trim_if_supported()
            res = JobResult(job_id=spec.job_id, status=JobStatus.SUCCEEDED.value, exit_code=0, outputs=outputs)
        except InterruptedError as exc:
            res = JobResult(job_id=spec.job_id, status=JobStatus.CANCELLED.value, exit_code=130, error=str(exc))
        except Exception as exc:
            is_oom = (
                isinstance(exc, MemoryError)
                or type(exc).__name__ == "OutOfMemoryError"
                or "out of memory" in str(exc).lower()
            )
            status = JobStatus.OOM.value if is_oom else JobStatus.FAILED.value
            res = JobResult(
                job_id=spec.job_id,
                status=status,
                exit_code=1,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            if prev_cancel is None:
                os.environ.pop("ORBIT_CANCEL_FILE", None)
            else:
                os.environ["ORBIT_CANCEL_FILE"] = prev_cancel
            if prev_iso is None:
                os.environ.pop("ORBIT_ISOLATED_WORKER", None)
            else:
                os.environ["ORBIT_ISOLATED_WORKER"] = prev_iso
            if lock_fh is not None:
                try:
                    _release_file_lock(lock_fh)
                finally:
                    lock_fh.close()
                try:
                    events.emit("lock_released")
                except Exception:
                    pass
        atomic_write_json(job_dir / "result.json", res.to_dict())
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        if res.status != JobStatus.SUCCEEDED.value or res.exit_code != 0:
            sys.exit(res.exit_code if res.exit_code != 0 else 1)
        return

    preview_arg = str(getattr(args, "preview", "auto") or "auto").lower()
    preview_mode = str(getattr(args, "preview_mode", "single") or "single").lower()
    is_tty = sys.stdin.isatty() and sys.stdout.isatty()
    use_hud = (preview_arg == "on" and sys.stdout.isatty()) or (preview_arg == "auto" and is_tty)
    stay_arg = getattr(args, "stay", None)
    stay_resident = bool(stay_arg) if stay_arg is not None else (use_hud and is_tty)
    if preview_arg == "on" or use_hud:
        spec.execution["preview"] = "on"
        spec.execution["preview_mode"] = preview_mode
    elif preview_arg == "off":
        spec.execution["preview"] = "off"

    from .core.discovery import discover_comfyui_dir, discover_models_dir

    auto_comfy_dir = discover_comfyui_dir(args.comfyui_dir or spec.execution.get("comfyui_dir"))
    if auto_comfy_dir and not spec.execution.get("comfyui_dir"):
        spec.execution["comfyui_dir"] = auto_comfy_dir
    auto_models_dir = discover_models_dir(spec.model.get("models_dir"))
    if auto_models_dir and not spec.model.get("models_dir"):
        spec.model["models_dir"] = auto_models_dir

    sup = WorkerSupervisor()
    try:
        if use_hud and stay_resident:
            from .tui.app import run_persistent_tui

            res = run_persistent_tui(
                initial_spec=spec,
                auto_start=True,
                comfyui_dir=auto_comfy_dir,
                models_dir=spec.model.get("models_dir"),
                malloc_trim=bool(args.malloc_trim),
                graphics_mode=str(getattr(args, "graphics", "auto") or "auto"),
                lang=str(getattr(args, "lang", "en") or "en"),
            )
            if res is None:
                return
        elif use_hud:
            from .tui.hud import run_job_with_hud

            res = run_job_with_hud(
                sup,
                spec,
                comfyui_dir=auto_comfy_dir,
                malloc_trim=bool(args.malloc_trim),
                graphics_mode=str(getattr(args, "graphics", "auto") or "auto"),
                lang=str(getattr(args, "lang", "en") or "en"),
            )
        else:
            res = sup.run_job(
                spec,
                comfyui_dir=auto_comfy_dir,
                malloc_trim=bool(args.malloc_trim),
            )
    except MemoryAdmissionError as exc:
        err_res = JobResult(job_id=spec.job_id, status=JobStatus.OOM.value, exit_code=2, error=str(exc))
        print(json.dumps(err_res.to_dict(), indent=2, ensure_ascii=False))
        sys.exit(2)
    except KeyboardInterrupt:
        err_res = JobResult(
            job_id=spec.job_id,
            status=JobStatus.CANCELLED.value,
            exit_code=130,
            error="cancelled_by_sigint",
        )
        print(json.dumps(err_res.to_dict(), indent=2, ensure_ascii=False))
        sys.exit(130)
    except Exception as exc:
        err_res = JobResult(
            job_id=spec.job_id,
            status=JobStatus.FAILED.value,
            exit_code=2,
            error=f"{type(exc).__name__}: {exc}",
        )
        print(json.dumps(err_res.to_dict(), indent=2, ensure_ascii=False))
        sys.exit(2)
    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    if res.status != JobStatus.SUCCEEDED.value or res.exit_code != 0:
        sys.exit(res.exit_code if res.exit_code != 0 else 1)


def _cmd_job_quick(args: argparse.Namespace) -> None:
    from datetime import datetime
    from .core.contracts import JobSpec
    from .core.discovery import discover_comfyui_dir, discover_models_dir, infer_checkpoint_defaults

    defaults = infer_checkpoint_defaults(args.model)
    family_arg = str(args.family or "auto").strip().lower()
    resolved_family = defaults["family"] if family_arg == "auto" else args.family
    resolved_width = int(args.width) if args.width is not None else int(defaults["width"])
    resolved_height = int(args.height) if args.height is not None else int(defaults["height"])
    resolved_frames = int(args.frames) if args.frames is not None else int(defaults["frames"])
    resolved_steps = int(args.steps) if args.steps is not None else int(defaults["steps"])
    resolved_models_dir = discover_models_dir(args.models_dir)
    resolved_comfyui_dir = discover_comfyui_dir(args.comfyui_dir)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    jid = args.job_id or f"quick-{resolved_family}-{ts}"
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else Path("./outputs/orbit_jobs") / jid
    model_cfg: dict[str, Any] = {
        "family": resolved_family,
        "checkpoint": args.model,
        "task": "fl2va" if args.first_frame else "t2va",
    }
    if resolved_models_dir:
        model_cfg["models_dir"] = str(resolved_models_dir)
    if args.clip_name:
        model_cfg["clip_name"] = args.clip_name
    if args.video_vae:
        model_cfg["video_vae"] = args.video_vae
    if args.audio_vae:
        model_cfg["audio_vae"] = args.audio_vae

    inp_cfg: dict[str, Any] = {"prompt": args.prompt, "seed": int(args.seed)}
    if args.first_frame:
        inp_cfg["first_frame"] = args.first_frame

    exec_cfg: dict[str, Any] = {
        "device": args.device,
        "isolation": args.isolation or "job",
        "vram_budget_gb": float(args.vram_budget),
        "sage_fp8_attention": bool(args.sage_fp8),
        "step_cache_thresh": float(args.step_cache),
        "preview": args.preview,
        "preview_mode": args.preview_mode,
        "save_preview_history": bool(args.save_preview_history),
    }
    if resolved_comfyui_dir:
        exec_cfg["comfyui_dir"] = str(resolved_comfyui_dir)

    spec = JobSpec(
        job_id=jid,
        operation="generate",
        model=model_cfg,
        input=inp_cfg,
        sampling={
            "width": resolved_width,
            "height": resolved_height,
            "frames": resolved_frames,
            "steps": resolved_steps,
        },
        execution=exec_cfg,
        output={"directory": str(out_dir), "filename": args.filename},
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    job_file = out_dir / "job.json"
    job_file.write_text(spec.to_json(), encoding="utf-8")
    ns = argparse.Namespace(
        job_file=str(job_file),
        isolation=args.isolation,
        malloc_trim=args.malloc_trim,
        comfyui_dir=resolved_comfyui_dir,
        preview=args.preview,
        preview_mode=args.preview_mode,
        stay=getattr(args, "stay", None),
        graphics=getattr(args, "graphics", "auto"),
        lang=getattr(args, "lang", "en"),
    )
    _cmd_job_run(ns)


def _cmd_watch(args: argparse.Namespace) -> None:
    from .tui.hud import watch_job_dir

    watch_job_dir(
        args.job_dir,
        follow=not bool(args.once),
        graphics_mode=str(getattr(args, "graphics", "auto") or "auto"),
        lang=str(getattr(args, "lang", "en") or "en"),
    )


def _cmd_quantize_solvers(args: argparse.Namespace) -> None:
    from .quantize import list_solvers

    solvers = list_solvers()
    if args.json:
        print(json.dumps({"solvers": solvers}, indent=2, ensure_ascii=False))
        return
    for s in solvers:
        hess = "hessian" if s["requires_hessian"] else "zero-calib"
        fmts = ", ".join(s["supported_formats"])
        print(f"- {s['name']} v{s['version']} ({hess}) [{fmts}]: {s['description']}")


def _load_w6_layer_names_cli(path: str | None) -> set[str] | None:
    if not path:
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
        f"Unsupported --w6-layers-json payload in {path}; expected list[str] or {{'promoted_layers': list[str]}}"
    )


def _cmd_quantize_plan(args: argparse.Namespace) -> None:
    from .quantize import estimate_quantize_plan

    plan = estimate_quantize_plan(
        args.src,
        target_format=args.format,
        solver_name=args.solver,
        scale_rule=args.scale_rule,
        max_vram_gib=args.max_vram,
        max_ram_gib=args.max_ram,
        w6_edge=args.w6_edge,
        w6_tail=args.w6_tail,
        w6_layer_names=_load_w6_layer_names_cli(args.w6_layers_json),
        damp=args.damp,
        panel_size=args.panel_size,
        output_dir=args.output_dir,
        has_work_dir=args.with_work_dir,
    )
    if args.json:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return
    print(f"[orbit:quantize] source={plan['source']} ({plan['source_gib']:.2f} GiB) family={plan['family']}")
    print(
        f"  blocks={plan['n_blocks']} layers={plan['n_target_layers']} (skipped={plan['n_skipped_incompatible']}) "
        f"shared_groups={plan['n_shared_input_groups']} modalities={plan['modality_counts']}"
    )
    print(
        f"  solver={plan['solver']}@{plan['solver_version']} format={plan['target_format']} "
        f"counts={plan['format_counts']}"
    )
    print(
        f"  est_out={plan['estimated_output_gib']:.2f} GiB | "
        f"peak_vram={plan['peak_solver_vram_gib']:.2f} GiB | "
        f"peak_ram={plan['peak_solver_ram_gib']:.2f} GiB | "
        f"fits_ram={plan['budget']['fits_ram']}"
    )
    print(
        f"  factor_dev={plan['recommended_factor_devices']} | "
        f"run_dev={plan['recommended_run_devices']} | "
        f"requires_hessian={plan['requires_hessian']}"
    )
    if "io_estimate" in plan:
        ioe = plan["io_estimate"]
        print(
            f"  io_est: hessian_cache_write={ioe['hessian_cache_gib']:.2f} GiB | "
            f"output_write={ioe['output_write_gib']:.2f} GiB | "
            f"projected_write={ioe['projected_write_gib']:.2f} GiB "
            f"(states={ioe['states_mode']}; reads do not consume TBW, reuse --hessian-cache-dir)"
        )
    if "disk" in plan:
        dk = plan["disk"]
        print(
            f"  disk={dk['path']} free={dk['free_gib']:.2f} GiB "
            f"required={dk['required_gib']:.2f} GiB ({dk['multiplier']}x+1G) fits_disk={dk['fits_disk']}"
        )


def _cmd_quantize_verify(args: argparse.Namespace) -> None:
    from .quantize import verify_quantized_checkpoint

    rep = verify_quantized_checkpoint(
        args.ckpt,
        sample_layers=args.sample_layers,
        check_dequant=not args.no_dequant,
        compare_source=args.compare_source,
        source_dtype=args.source_dtype,
    )
    if args.emit_card:
        from .quantize.model_card import write_quantize_model_card

        write_quantize_model_card(rep, args.emit_card, mode="verify")
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        status = "PASS" if rep["ok"] else "FAIL"
        print(
            f"[orbit:quantize:verify] {status} | {rep['path']} ({rep.get('gib', 0):.3f} GiB) "
            f"layers={rep.get('n_quantized_layers', 0)} formats={rep.get('format_counts', {})} "
            f"comfy_attn={rep.get('comfy_attention_configs', 0)}"
        )
        for d in rep.get("dequant_checked", []):
            sq = f" sqnr={d['sqnr_db']:.2f}dB cos={d['cosine']:.5f}" if "sqnr_db" in d else ""
            print(f"  - {d['layer']} [{d['fmt']}] shape={d['shape']} finite={d['finite']} std={d['std']}{sq} ({d['backend']})")
        if "source_comparison" in rep:
            sc = rep["source_comparison"]
            print(
                f"  SOURCE_CMP: n={sc['n_compared']} mean_sqnr={sc['mean_sqnr_db']} dB "
                f"min_sqnr={sc['min_sqnr_db']} dB worst={sc['worst_layer']} mean_cos={sc['mean_cosine']}"
            )
        for w in rep.get("warnings", []):
            print(f"  WARN: {w}")
        for e in rep.get("errors", []):
            print(f"  ERROR: {e}")
    if not rep["ok"]:
        raise SystemExit(1)


def _check_report_json_conflict(report_json: str | None, src: str, output: str) -> None:
    if not report_json:
        return
    rp = Path(report_json).expanduser().resolve()
    for label, other in (("--src", src), ("--output", output)):
        op = Path(other).expanduser().resolve()
        same = rp == op
        if not same and rp.exists() and op.exists():
            try:
                same = os.path.samefile(rp, op)
            except OSError:
                same = False
        if same:
            raise SystemExit(f"--report-json ({report_json!r}) must not point to the same file as {label} ({other!r}).")


def _cmd_quantize_prep_calib(args: argparse.Namespace) -> None:
    from .comfy_bridge.quantize_prep_calib import prepare_calib_corpus

    rep = prepare_calib_corpus(
        args.src,
        args.output_dir,
        family=args.family,
        task=args.task,
        prompts_file=args.prompts_file,
        refs_dir=args.refs_dir,
        num_scenes=args.num_scenes,
        prompt_override=args.prompt,
        exclude_patterns=args.exclude_pattern,
        width=args.width,
        height=args.height,
        frames=args.frames,
        fps=args.fps,
        cfg=args.cfg,
        sigmas=args.sigmas,
        comfyui_dir=args.comfyui_dir,
        models_dir=args.models_dir,
        clip_name=args.clip_name,
        clip_type=args.clip_type,
        video_vae=args.video_vae,
        audio_vae=args.audio_vae,
        skip_existing=not args.overwrite,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return
    mode_lbl = "DRY-RUN" if rep.get("dry_run") else "DONE"
    print(
        f"[orbit:quantize:prep-calib] {mode_lbl} family={rep['family']} task={rep['task']} "
        f"scenes={rep['num_scenes']} size={rep['width']}x{rep['height']}x{rep['frames']}"
    )
    if not rep.get("dry_run"):
        print(f"  written={rep['written_count']} skipped={rep['skipped_count']} out_dir={rep['out_dir']}")
    else:
        for p_file in rep.get("planned_files", []):
            print(f"  plan: {p_file}")
    print(f"  next: {rep['next_command']}")


def _cmd_quantize_run(args: argparse.Namespace) -> None:
    from .quantize.streaming import quantize_safetensors_standalone

    if args.resume and not args.work_dir:
        raise SystemExit("--resume requires --work-dir pointing to an existing journal directory.")
    _check_report_json_conflict(args.report_json, args.src, args.output)
    solver_name = str(args.solver).strip().lower()
    w6_names = _load_w6_layer_names_cli(args.w6_layers_json)
    if solver_name in ("rtn", "nvfp4_rtn"):
        fmt = args.format
        rep = quantize_safetensors_standalone(
            args.src,
            args.output,
            solver_name=solver_name,
            target_format=fmt,
            scale_rule=args.scale_rule,
            max_vram_gib=args.max_vram,
            max_ram_gib=args.max_ram,
            w6_edge=args.w6_edge,
            w6_tail=args.w6_tail,
            w6_layer_names=w6_names,
            source_dtype=args.source_dtype,
            panel_size=args.panel_size,
            work_dir=args.work_dir,
            resume=args.resume,
        )
        summary = {k: v for k, v in rep.items() if k != "blocks"}
        if args.report_json:
            rp = Path(args.report_json)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.emit_card:
            from .quantize.model_card import write_quantize_model_card

            write_quantize_model_card(rep, args.emit_card, mode="run")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    if not args.calib_dir and not args.hessian_cache_dir:
        raise SystemExit(
            f"Solver {solver_name!r} requires --calib-dir or --hessian-cache-dir with pre-encoded scenes/Hessians. "
            f"Generate calibration packs with: `orbit-x2v quantize prep-calib {args.src} -o ./calib`, "
            "or use `--solver rtn` / `--solver nvfp4_rtn` for zero-calibration standalone runs."
        )
    if args.calib_dir:
        from .comfy_bridge.quantize_prep_calib import bootstrap_comfy_environment
        from .core.discovery import discover_comfyui_dir

        if getattr(args, "comfyui_dir", None) or discover_comfyui_dir(None):
            bootstrap_comfy_environment(getattr(args, "comfyui_dir", None), getattr(args, "models_dir", None))
    from .quantize.profiles import discover_model_layers
    from .quantize.streaming import read_safetensors_header_cpu

    src_hdr, _ = read_safetensors_header_cpu(args.src)
    family, _kp, _layers = discover_model_layers(src_hdr)
    if family == "minimax_h3" and args.calib_dir:
        from .comfy_bridge.quantize_h3 import run_h3_streaming_ldlq

        rep = run_h3_streaming_ldlq(
            args.src,
            args.output,
            args.calib_dir,
            task=args.task,
            solver_name=solver_name,
            target_format=args.format,
            scale_rule=args.scale_rule,
            group_act_order=args.group_act_order,
            zero_dead_channels=not args.no_zero_dead_channels,
            source_dtype=args.source_dtype,
            steps_per_scene=args.steps_per_scene,
            calibration_loading=args.calibration_loading,
            calibration_prefetch=args.calibration_prefetch,
            w6_edge=args.w6_edge,
            w6_tail=args.w6_tail,
            w6_layer_names=w6_names,
            damp=args.damp,
            panel_size=args.panel_size,
            max_vram_gib=args.max_vram,
            max_ram_gib=args.max_ram,
            work_dir=args.work_dir,
            resume=args.resume,
            hessian_cache_dir=args.hessian_cache_dir,
        )
    else:
        from .comfy_bridge.quantize_calibrate import run_generic_streaming_ldlq

        rep = run_generic_streaming_ldlq(
            args.src,
            args.output,
            args.calib_dir,
            solver_name=solver_name,
            target_format=args.format,
            scale_rule=args.scale_rule,
            group_act_order=args.group_act_order,
            zero_dead_channels=not args.no_zero_dead_channels,
            source_dtype=args.source_dtype,
            steps_per_scene=args.steps_per_scene,
            blocks_per_pass=args.blocks_per_pass,
            calibration_loading=args.calibration_loading,
            calibration_prefetch=args.calibration_prefetch,
            calibration_strategy=args.calibration_strategy,
            w6_edge=args.w6_edge,
            w6_tail=args.w6_tail,
            w6_layer_names=w6_names,
            damp=args.damp,
            panel_size=args.panel_size,
            max_vram_gib=args.max_vram,
            max_ram_gib=args.max_ram,
            work_dir=args.work_dir,
            resume=args.resume,
            hessian_cache_dir=args.hessian_cache_dir,
        )
    summary = {k: v for k, v in rep.items() if k != "blocks"}
    if args.report_json:
        rp = Path(args.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.emit_card:
        from .quantize.model_card import write_quantize_model_card

        write_quantize_model_card(rep, args.emit_card, mode="run")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _cmd_tui(args: argparse.Namespace) -> None:
    from .core.discovery import discover_comfyui_dir, discover_models_dir
    from .tui.app import run_pixel_tui

    rc = run_pixel_tui(
        models_dir=discover_models_dir(args.models_dir),
        comfyui_dir=discover_comfyui_dir(args.comfyui_dir),
        out_root=args.out_root,
        graphics_mode=str(getattr(args, "graphics", "auto") or "auto"),
        lang=str(getattr(args, "lang", "en") or "en"),
        dev_mode=bool(getattr(args, "dev", False)),
    )
    if rc:
        sys.exit(rc)


def main() -> None:
    from . import __version__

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

    p_val = sub.add_parser("validate", help="Validate one or more v0.8 JobSpec v1 JSON files without importing torch/CUDA")
    p_val.add_argument("job_file", nargs="+", help="Path(s) to job.json")
    p_val.set_defaults(func=_cmd_validate)

    p_job = sub.add_parser("job", help="Headless v0.8 JobSpec v1 CLI with isolated subprocess worker")
    job_sub = p_job.add_subparsers(dest="job_cmd", required=True)
    p_jval = job_sub.add_parser("validate", help="Validate one or more job.json files without importing torch/CUDA")
    p_jval.add_argument("job_file", nargs="+", help="Path(s) to job.json")
    p_jval.set_defaults(func=_cmd_validate)
    p_jrun = job_sub.add_parser("run", help="Run a job.json via isolated subprocess worker (default) or inproc")
    p_jrun.add_argument("job_file", help="Path to job.json")
    p_jrun.add_argument("--isolation", choices=["job", "stage", "inproc"], default=None)
    p_jrun.add_argument("--malloc-trim", action="store_true", help="Invoke glibc malloc_trim(0) after release")
    p_jrun.add_argument("--comfyui-dir", default=None, help="Optional ComfyUI directory for legacy H3 generate")
    p_jrun.add_argument("--preview", choices=["auto", "on", "off"], default="auto", help="Live diffusion preview HUD")
    p_jrun.add_argument("--preview-mode", choices=["single", "strip"], default="single", help="Single mid-frame or 3-frame strip preview")
    p_jrun.add_argument("--graphics", choices=["auto", "kitty", "halfblock"], default="auto", help="Terminal image protocol (default: auto-detect Kitty)")
    p_jrun.add_argument("--lang", choices=["en", "zh", "ja"], default="en", help="TUI display language (default: en; press L to switch live)")
    p_jrun.add_argument("--stay", action=argparse.BooleanOptionalAction, default=None, help="Stay in persistent TUI console after completion (default: auto on TTY)")
    p_jrun.set_defaults(func=_cmd_job_run)

    p_jq = job_sub.add_parser("quick", help="Quick single-job launcher without writing job.json")
    p_jq.add_argument("--family", default="auto", help="Model family (default: auto-infer from checkpoint name)")
    p_jq.add_argument("--model", "--checkpoint", dest="model", required=True, help="Checkpoint safetensors path")
    p_jq.add_argument("--prompt", default="", help="Generation prompt")
    p_jq.add_argument("--first-frame", default=None, help="Optional first-frame image path")
    p_jq.add_argument("--width", type=int, default=None, help="Output width (default: inferred from checkpoint)")
    p_jq.add_argument("--height", type=int, default=None, help="Output height (default: inferred from checkpoint)")
    p_jq.add_argument("--frames", type=int, default=None, help="Output frames (default: inferred from checkpoint)")
    p_jq.add_argument("--steps", type=int, default=None, help="Sampling steps (default: inferred from checkpoint)")
    p_jq.add_argument("--seed", type=int, default=42)
    p_jq.add_argument("--device", default="cuda:0")
    p_jq.add_argument("--vram-budget", type=float, default=24.0)
    p_jq.add_argument("--sage-fp8", action="store_true")
    p_jq.add_argument("--step-cache", type=float, default=0.0)
    p_jq.add_argument("--models-dir", default=None)
    p_jq.add_argument("--comfyui-dir", default=None)
    p_jq.add_argument("--clip-name", default=None)
    p_jq.add_argument("--video-vae", default=None)
    p_jq.add_argument("--audio-vae", default=None)
    p_jq.add_argument("--out-dir", default=None)
    p_jq.add_argument("--job-id", default=None)
    p_jq.add_argument("--filename", default="output.mp4")
    p_jq.add_argument("--preview", choices=["auto", "on", "off"], default="auto")
    p_jq.add_argument("--preview-mode", choices=["single", "strip"], default="single")
    p_jq.add_argument("--graphics", choices=["auto", "kitty", "halfblock"], default="auto", help="Terminal image protocol (default: auto-detect Kitty)")
    p_jq.add_argument("--lang", choices=["en", "zh", "ja"], default="en", help="TUI display language (default: en; press L to switch live)")
    p_jq.add_argument("--stay", action=argparse.BooleanOptionalAction, default=None, help="Stay in persistent TUI console after completion (default: auto on TTY)")
    p_jq.add_argument("--save-preview-history", action="store_true", help="Save per-step preview_steps/step_XXX.png")
    p_jq.add_argument("--isolation", choices=["job", "stage", "inproc"], default=None)
    p_jq.add_argument("--malloc-trim", action="store_true")
    p_jq.set_defaults(func=_cmd_job_quick)

    p_watch = sub.add_parser("watch", help="Watch a running or completed job directory in retro pixel HUD")
    p_watch.add_argument("job_dir", help="Path to worker job output directory")
    p_watch.add_argument("--once", action="store_true", help="Render one snapshot frame and exit")
    p_watch.add_argument("--graphics", choices=["auto", "kitty", "halfblock"], default="auto", help="Terminal image protocol (default: auto-detect Kitty)")
    p_watch.add_argument("--lang", choices=["en", "zh", "ja"], default="en", help="HUD display language (default: en; press L to switch live)")
    p_watch.set_defaults(func=_cmd_watch)

    p_tui = sub.add_parser("tui", help="Launch single-screen TUI console (zero-torch parent)")
    p_tui.add_argument("--models-dir", default=None, help="Optional models root directory to scan")
    p_tui.add_argument("--comfyui-dir", default=None, help="Optional ComfyUI directory for legacy H3 generate")
    p_tui.add_argument("--out-root", default="./outputs/orbit_tui", help="Output root directory for TUI jobs")
    p_tui.add_argument("--graphics", choices=["auto", "kitty", "halfblock"], default="auto", help="Terminal image protocol (default: auto-detect Kitty)")
    p_tui.add_argument("--lang", choices=["en", "zh", "ja"], default="en", help="TUI display language (default: en; press L to switch live)")
    p_tui.add_argument("--dev", action="store_true", help="Expose dev-only smoke/probe tasks in TASK selector")
    p_tui.set_defaults(func=_cmd_tui)

    p_q = sub.add_parser("quantize", help="Consumer-GPU streaming quantization engine (ComfyUI-free core)")
    q_sub = p_q.add_subparsers(dest="quantize_cmd", required=True)

    p_qs = q_sub.add_parser("solvers", help="List registered quantization solvers (zero-torch)")
    p_qs.add_argument("--json", action="store_true", help="Print JSON output")
    p_qs.set_defaults(func=_cmd_quantize_solvers)

    p_qp = q_sub.add_parser("plan", help="Pure-CPU capacity plan for a safetensors checkpoint (zero-torch)")
    p_qp.add_argument("src", help="Source safetensors checkpoint path")
    p_qp.add_argument(
        "--format",
        choices=["w3a8", "w4a8", "w5a8", "w6a8", "hybrid_w6", "nvfp4", "hybrid_nvfp4_w6"],
        default="w4a8",
    )
    p_qp.add_argument("--solver", default="convrot_ldlq")
    p_qp.add_argument("--scale-rule", choices=["standard", "four_over_six", "four_over_six_ulp"], default="four_over_six")
    p_qp.add_argument("--max-vram", type=float, default=16.0)
    p_qp.add_argument("--max-ram", type=float, default=30.0)
    p_qp.add_argument("--w6-edge", type=int, default=2)
    p_qp.add_argument("--w6-tail", type=int, default=10)
    p_qp.add_argument("--w6-layers-json", default=None, help="JSON list or {'promoted_layers': [...]} override")
    p_qp.add_argument("--damp", type=float, default=0.01)
    p_qp.add_argument("--panel-size", type=int, default=128)
    p_qp.add_argument("--output-dir", default=None, help="Optional output directory to run disk free-space preflight")
    p_qp.add_argument("--with-work-dir", action="store_true", help="Account for journal shard disk overhead (3x)")
    p_qp.add_argument("--json", action="store_true", help="Print JSON output")
    p_qp.set_defaults(func=_cmd_quantize_plan)

    p_qpc = q_sub.add_parser("prep-calib", help="Build calibration .pt packs for Hessian-guided quantization")
    p_qpc.add_argument("src", nargs="?", default=None, help="Optional source safetensors path for auto family detection")
    p_qpc.add_argument("-o", "--output-dir", required=True, help="Output directory for encoded calibration .pt packs")
    p_qpc.add_argument("--family", choices=["auto", "minimax_h3", "ltx25", "wan22", "hunyuan15"], default="auto")
    p_qpc.add_argument("--task", choices=["auto", "t2va", "fl2va", "ref2va", "t2v"], default="auto")
    p_qpc.add_argument("--prompts-file", default=None, help="Optional .json or .txt prompt list")
    p_qpc.add_argument("--refs-dir", default=None, help="Optional directory of reference images for fl2va/ref2va")
    p_qpc.add_argument("--prompt", default=None, help="Optional single prompt override")
    p_qpc.add_argument("--num-scenes", type=int, default=4, help="Number of starter/image scenes to encode")
    p_qpc.add_argument("--exclude-pattern", action="append", default=[], help="Reject scene/ref names matching substring (repeatable)")
    p_qpc.add_argument("--width", type=int, default=None)
    p_qpc.add_argument("--height", type=int, default=None)
    p_qpc.add_argument("--frames", type=int, default=None)
    p_qpc.add_argument("--fps", type=float, default=24.0)
    p_qpc.add_argument("--cfg", type=float, default=1.0)
    p_qpc.add_argument("--sigmas", default="auto", help="Comma-separated sigmas, 'auto', or 'none'")
    p_qpc.add_argument("--comfyui-dir", default=None, help="Path to ComfyUI root (defaults to ORBIT_COMFYUI_DIR discovery)")
    p_qpc.add_argument("--models-dir", default=None, help="Path to models root (defaults to ORBIT_MODELS_DIR discovery)")
    p_qpc.add_argument("--clip-name", default=None, help="Text encoder filename or full path")
    p_qpc.add_argument("--clip-type", default=None, help="Override ComfyUI CLIPLoader type (e.g. wan, hunyuan_video)")
    p_qpc.add_argument("--video-vae", default=None, help="Video VAE filename or full path (MiniMax-H3)")
    p_qpc.add_argument("--audio-vae", default=None, help="Audio VAE filename or full path (LTX-2.5)")
    p_qpc.add_argument("--overwrite", action="store_true", help="Re-encode existing calibration packs instead of skipping")
    p_qpc.add_argument("--dry-run", action="store_true", help="Pure-CPU plan without importing torch or ComfyUI")
    p_qpc.add_argument("--json", action="store_true", help="Print JSON output")
    p_qpc.set_defaults(func=_cmd_quantize_prep_calib)

    p_qr = q_sub.add_parser("run", help="Run streaming block-wise quantization")
    p_qr.add_argument("src", help="Source safetensors checkpoint path")
    p_qr.add_argument("-o", "--output", required=True, help="Output safetensors path")
    p_qr.add_argument(
        "--format",
        choices=["w3a8", "w4a8", "w5a8", "w6a8", "hybrid_w6", "nvfp4", "hybrid_nvfp4_w6"],
        default="w4a8",
    )
    p_qr.add_argument("--solver", default="rtn")
    p_qr.add_argument("--scale-rule", choices=["standard", "four_over_six", "four_over_six_ulp"], default="four_over_six")
    p_qr.add_argument("--group-act-order", action="store_true", help="Permute 16-col NVFP4 groups by descending diag(H)")
    p_qr.add_argument("--no-zero-dead-channels", action="store_true", help="Skip zeroing dead Hessian channels before LDLQ")
    p_qr.add_argument("--source-dtype", choices=["auto", "fp32", "bf16"], default="auto", help="Optional source weight rounding before solving")
    p_qr.add_argument("--calib-dir", default=None, help="Calibration conditioning directory (required for Hessian solvers)")
    p_qr.add_argument("--hessian-cache-dir", default=None, help="Optional directory to cache/reuse per-block FP32 Hessians")
    p_qr.add_argument("--task", choices=["t2va", "fl2va", "ref2va"], default="fl2va")
    p_qr.add_argument("--comfyui-dir", default=None, help="Optional ComfyUI root for Hessian calibration (auto-discovered)")
    p_qr.add_argument("--models-dir", default=None, help="Optional models root for calibration auto-bootstrap")
    p_qr.add_argument("--steps-per-scene", type=int, default=4)
    p_qr.add_argument("--blocks-per-pass", type=int, default=0, help="Blocks to hook per calibration pass (0=auto)")
    p_qr.add_argument(
        "--calibration-loading",
        choices=["comfy", "nvme"],
        default="comfy",
        help="Calibration weight loader: full ComfyUI RAM ('comfy') or zero-mmap Tier-3 NVMe block streaming ('nvme')",
    )
    p_qr.add_argument(
        "--calibration-prefetch",
        type=int,
        choices=[0, 1],
        default=0,
        help="NVMe Tier-3 lookahead prefetch (0=sync single slot, 1=double-buffered background IO)",
    )
    p_qr.add_argument(
        "--calibration-strategy",
        choices=["auto", "multipass", "sequential"],
        default="auto",
        help="Calibration execution strategy: auto-select single-pass sequential replay when eligible, or hybrid VRAM+RAM multipass",
    )
    p_qr.add_argument("--work-dir", default=None, help="Directory for atomic per-block resume shards")
    p_qr.add_argument("--resume", action="store_true", help="Resume from existing matching journal in --work-dir")
    p_qr.add_argument("--max-vram", type=float, default=16.0)
    p_qr.add_argument("--max-ram", type=float, default=30.0)
    p_qr.add_argument("--w6-edge", type=int, default=2)
    p_qr.add_argument("--w6-tail", type=int, default=10)
    p_qr.add_argument("--w6-layers-json", default=None, help="JSON list or {'promoted_layers': [...]} override")
    p_qr.add_argument("--damp", type=float, default=0.01)
    p_qr.add_argument("--panel-size", type=int, default=128)
    p_qr.add_argument("--report-json", default=None, help="Optional path to write the full JSON run report (incl. timings/memory)")
    p_qr.add_argument("--emit-card", default=None, help="Optional path to write a copy-ready Markdown model-card snippet")
    p_qr.set_defaults(func=_cmd_quantize_run)

    p_qv = q_sub.add_parser("verify", help="Verify stock-ComfyUI integrity of a quantized checkpoint")
    p_qv.add_argument("ckpt", help="Quantized safetensors checkpoint path")
    p_qv.add_argument("--sample-layers", type=int, default=4)
    p_qv.add_argument("--no-dequant", action="store_true")
    p_qv.add_argument("--compare-source", default=None, help="Optional source safetensors to compute per-layer FP64 SQNR/cosine")
    p_qv.add_argument("--source-dtype", choices=["auto", "fp32", "bf16"], default="auto")
    p_qv.add_argument("--emit-card", default=None, help="Optional path to write a copy-ready Markdown model-card snippet")
    p_qv.add_argument("--json", action="store_true")
    p_qv.set_defaults(func=_cmd_quantize_verify)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
