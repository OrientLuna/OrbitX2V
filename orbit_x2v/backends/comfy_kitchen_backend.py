"""ComfyKitchen / PyTorch ExecutionBackend wrapping Dense MiniMax-H3 (FL2VA / Ref2VA / Regen2K) and MoE runners."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import BackendCapabilities, ExecutionBackend, ParallelTopology


class ComfyKitchenBackend(ExecutionBackend):
    capabilities = BackendCapabilities(
        name="comfy_kitchen",
        device_types=("cuda", "cpu"),
        precisions=("bf16", "fp8", "int8_convrot", "asym_w4a8_int8", "w3a8_int8"),
        supports_cuda_graph=False,
        supports_fixed_slot_streaming=True,
        supports_shared_weight_concurrency=True,
        supports_ulysses_sp=True,
        supports_moe_ep=True,
        supports_unified_memory=True,
    )

    def resolve_assets(self, asset_spec: dict[str, Any]) -> dict[str, Any]:
        unet = Path(asset_spec["unet_path"])
        if not unet.exists():
            raise FileNotFoundError(f"ComfyKitchenBackend: missing UNET checkpoint: {unet}")
        return {
            "unet_path": str(unet),
            "vram_budget_gb": float(asset_spec.get("vram_budget_gb", 16.0)),
            "keep_gpu_blocks": int(asset_spec.get("keep_gpu_blocks", 50)),
            "chunk_size": int(asset_spec.get("chunk_size", 16384)),
            "comfyui_root": asset_spec.get("comfyui_root"),
            "models_dir": asset_spec.get("models_dir"),
        }

    def load_and_init(self, resolved_assets: dict[str, Any], *, topology: ParallelTopology | None = None) -> dict[str, Any]:
        from orbit_x2v.dense.runner import MiniMaxH3Runner

        kw = {"vram_budget_gb": resolved_assets["vram_budget_gb"]}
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
        return {
            "prompt": str(request["prompt"]),
            "image": request.get("image"),
            "output_mp4": str(request["output_mp4"]),
            "width": int(request.get("width", 1024)),
            "height": int(request.get("height", 576)),
            "frames": int(request.get("frames", 124)),
            "steps": int(request.get("steps", 20)),
            "seed": int(request.get("seed", 42)),
        }

    def prepare_profile(self, instance: dict[str, Any], canonical_req: dict[str, Any]) -> dict[str, Any]:
        assets = instance["assets"]
        return {
            "keep_gpu_blocks": assets["keep_gpu_blocks"],
            "chunk_size": assets["chunk_size"],
            "shape_key": (canonical_req["width"], canonical_req["height"], canonical_req["frames"]),
        }

    def execute(self, instance: dict[str, Any], profile: dict[str, Any], canonical_req: dict[str, Any]) -> Any:
        runner = instance["runner"]
        return runner.generate(
            unet_path=instance["assets"]["unet_path"],
            prompt=canonical_req["prompt"],
            first_frame=canonical_req["image"],
            output_mp4=canonical_req["output_mp4"],
            width=canonical_req["width"],
            height=canonical_req["height"],
            length=canonical_req["frames"],
            steps=canonical_req["steps"],
            seed=canonical_req["seed"],
        )

    def interpret_output(self, raw_output: Any, canonical_req: dict[str, Any]) -> dict[str, Any]:
        return {"backend": self.capabilities.name, "result": raw_output}

    def release(self, instance: dict[str, Any]) -> None:
        st = instance.get("streamer")
        if st is not None and hasattr(st, "close"):
            st.close()
        instance["streamer"] = None
