# OrbitX2V v0.5.4.1 · Windows loading and ComfyUI prefetch fixes

[简体中文](RELEASE_NOTES_v0.5.4.1_zh.md)

- **Windows** weight loading skips unavailable OS cache hints. The text encoder can import without `resource`, and the sharded weight reader uses binary file reads when `os.pread` is unavailable.
- **ComfyUI** sampling with SVDQuant could fail with a missing `_combined_linear` attribute. Checkpoints with embedded SVDQuant bypasses now use the standard `ModelPatcher` and can still stream blocks. For LoRAs added at runtime, the wrapper and underlying operator share prefetch state.

## Upgrading

Update the engine and node pack in the Python environment that runs ComfyUI, then fully restart ComfyUI. Keep your existing workflows and weights. On 10 GB GPUs, leave `keep_gpu_blocks = -1` (automatic). Forcing all blocks to stay on the GPU can exhaust VRAM.

## Validation

On Linux with ComfyUI 0.48.0 and a 10 GB CMP 90HX, we reused text conditioning to run TriPrism for 8 steps, upscale the latent from 256×160 to 512×320, and run Regen2K v1.1 for 3 steps. Reloading Regen2K and repeating the sample produced identical video and audio latents. Simulated Windows API tests passed. Windows GPU and ComfyUI 0.49 runs are pending.
