"""ComfyKitchen / PyTorch ExecutionBackend wrapping Dense MiniMax-H3 (FL2VA / Ref2VA / Regen2K / Image)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import BackendCapabilities, ExecutionBackend, ParallelTopology


class ComfyKitchenBackend(ExecutionBackend):
    capabilities = BackendCapabilities(
        name="comfy_kitchen",
        device_types=("cuda",),
        precisions=("bf16", "fp8", "int8_convrot", "asym_w4a8_int8", "w3a8_int8", "nvfp4"),
        supports_cuda_graph=False,
        supports_device_graph=False,
        supports_fixed_slot_streaming=True,
        supports_shared_weight_concurrency=False,
        supports_ulysses_sp=False,
        supports_moe_ep=False,
        supports_unified_memory=True,
    )

    @staticmethod
    def _parse_keep_gpu_blocks(raw_keep: Any) -> int | str | None:
        if raw_keep is None:
            return "auto"
        if isinstance(raw_keep, str):
            low = raw_keep.strip().lower()
            if low in ("all", "auto"):
                return low
            return int(low)
        return int(raw_keep)

    def resolve_assets(self, asset_spec: dict[str, Any]) -> dict[str, Any]:
        unet = Path(asset_spec["unet_path"])
        if not unet.exists():
            raise FileNotFoundError(f"ComfyKitchenBackend: missing UNET checkpoint: {unet}")
        raw_chunk = asset_spec.get("chunk_size", asset_spec.get("mlp_chunk_size"))
        return {
            "unet_path": str(unet),
            "vram_budget_gb": float(asset_spec.get("vram_budget_gb", 16.0)),
            "keep_gpu_blocks": self._parse_keep_gpu_blocks(asset_spec.get("keep_gpu_blocks", "auto")),
            "chunk_size": int(raw_chunk) if raw_chunk is not None else None,
            "runtime_paradigm": asset_spec.get("runtime_paradigm"),
            "sage_fp8_attention": bool(asset_spec.get("sage_fp8_attention", False)),
            "step_cache_thresh": float(asset_spec.get("step_cache_thresh", 0.0)),
            "comfyui_root": asset_spec.get("comfyui_root"),
            "models_dir": asset_spec.get("models_dir"),
            "clip_path": asset_spec.get("clip_path"),
            "video_vae_path": asset_spec.get("video_vae_path"),
            "image_vae_path": asset_spec.get("image_vae_path"),
            "resident": bool(asset_spec.get("resident", False)),
            "device": asset_spec.get("device", 0),
        }

    def load_and_init(self, resolved_assets: dict[str, Any], *, topology: ParallelTopology | None = None) -> dict[str, Any]:
        from orbit_x2v.dense.runner import MiniMaxH3Runner

        kw: dict[str, Any] = {
            "vram_budget_gb": resolved_assets["vram_budget_gb"],
            "resident": bool(resolved_assets.get("resident", False)),
            "device": resolved_assets.get("device", 0),
        }
        if resolved_assets.get("comfyui_root"):
            kw["comfyui_root"] = resolved_assets["comfyui_root"]
        if resolved_assets.get("models_dir"):
            kw["models_dir"] = resolved_assets["models_dir"]
        return {
            "runner": MiniMaxH3Runner(**kw),
            "assets": resolved_assets,
            "topology": topology,
            "streamer": None,
        }

    def canonicalize_request(self, request: dict[str, Any]) -> dict[str, Any]:
        task = str(request.get("task", "fl2va")).strip().lower()
        return {
            "task": task,
            "prompt": str(request["prompt"]),
            "image": request.get("image"),
            "ref_images": request.get("ref_images"),
            "ref_audios": request.get("ref_audios"),
            "ref_image_size": str(request.get("ref_image_size", "match")),
            "is_ph3": bool(request.get("is_ph3", False)),
            "output_mp4": str(request.get("output_mp4") or request.get("output") or ""),
            "width": int(request.get("width", 1024)),
            "height": int(request.get("height", 1024 if task == "image" else 576)),
            "frames": int(request.get("frames", 1 if task == "image" else 124)),
            "steps": int(request.get("steps", 20)),
            "seed": int(request.get("seed", 42)),
            "custom_sigmas": request.get("custom_sigmas"),
        }

    def prepare_profile(self, instance: dict[str, Any], canonical_req: dict[str, Any]) -> dict[str, Any]:
        assets = instance["assets"]
        return {
            "keep_gpu_blocks": assets["keep_gpu_blocks"],
            "chunk_size": assets["chunk_size"],
            "runtime_paradigm": assets.get("runtime_paradigm"),
            "sage_fp8_attention": bool(assets.get("sage_fp8_attention", False)),
            "step_cache_thresh": float(assets.get("step_cache_thresh", 0.0)),
            "shape_key": (canonical_req["width"], canonical_req["height"], canonical_req["frames"]),
        }

    def execute(self, instance: dict[str, Any], profile: dict[str, Any], canonical_req: dict[str, Any]) -> Any:
        runner = instance["runner"]
        assets = instance["assets"]
        common_kw: dict[str, Any] = {
            "unet_path": assets["unet_path"],
            "prompt": canonical_req["prompt"],
            "width": canonical_req["width"],
            "height": canonical_req["height"],
            "steps": canonical_req["steps"],
            "seed": canonical_req["seed"],
            "keep_gpu_blocks": profile.get("keep_gpu_blocks"),
            "mlp_chunk_size": profile.get("chunk_size"),
            "runtime_paradigm": profile.get("runtime_paradigm"),
            "sage_fp8_attention": bool(profile.get("sage_fp8_attention", False)),
            "step_cache_thresh": float(profile.get("step_cache_thresh", 0.0)),
        }
        if assets.get("clip_path"):
            common_kw["clip_path"] = assets["clip_path"]
        if canonical_req["task"] == "image":
            ref_imgs = canonical_req.get("ref_images") or (
                [canonical_req["image"]] if canonical_req.get("image") else None
            )
            if assets.get("image_vae_path") or assets.get("video_vae_path"):
                common_kw["image_vae_path"] = assets.get("image_vae_path") or assets.get("video_vae_path")
            return runner.generate_image(
                output_png=canonical_req["output_mp4"],
                ref_images=ref_imgs,
                is_ph3=bool(canonical_req.get("is_ph3", False)),
                **common_kw,
            )
        if assets.get("video_vae_path"):
            common_kw["video_vae_path"] = assets["video_vae_path"]
        return runner.generate(
            first_frame=canonical_req["image"],
            output_mp4=canonical_req["output_mp4"],
            length=canonical_req["frames"],
            task=canonical_req["task"],
            ref_images=canonical_req.get("ref_images"),
            ref_audios=canonical_req.get("ref_audios"),
            ref_image_size=canonical_req.get("ref_image_size", "match"),
            custom_sigmas=canonical_req.get("custom_sigmas"),
            **common_kw,
        )

    def interpret_output(self, raw_output: Any, canonical_req: dict[str, Any]) -> dict[str, Any]:
        return {"backend": self.capabilities.name, "result": raw_output}

    def release(self, instance: dict[str, Any]) -> None:
        st = instance.get("streamer")
        if st is not None and hasattr(st, "close"):
            st.close()
        instance["streamer"] = None
        runner = instance.get("runner")
        if runner is not None and hasattr(runner, "close"):
            runner.close()
        instance["runner"] = None
