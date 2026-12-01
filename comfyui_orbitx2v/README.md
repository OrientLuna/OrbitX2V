# OrbitX2V Custom Nodes for ComfyUI (`comfyui_orbitx2v`)

Run **LingBot-Video-MoE-30B-A3B** inside ComfyUI on **16 GB consumer GPUs + 32 GB system RAM**, or plan **MAGI-2-preview 114B** expert placement right on the canvas.

## 1. Installation (3 Steps)

1. Install `orbit-x2v` into your ComfyUI Python environment:
   ```bash
   cd OrbitX2V
   pip install -e .
   ```
2. Symlink (or copy) `comfyui_orbitx2v` into `ComfyUI/custom_nodes/`:
   ```bash
   ln -s "$(pwd)/comfyui_orbitx2v" /path/to/ComfyUI/custom_nodes/comfyui_orbitx2v
   ```
3. Restart ComfyUI and drag in [`workflows/lingbot_30b_16g_t2v.json`](workflows/lingbot_30b_16g_t2v.json).

> **Note**: Make sure your ComfyUI environment has `lingbot_video`, `sdnq`, and `VideoHelperSuite` (`VHS_VideoCombine`) if you use the MP4 combine node. Even without `VHS_VideoCombine`, `OrbitX2VLingBotSampler` already exports `.mp4` directly when `save_mp4=True`.

## 2. Included Nodes (`OrbitX2V` Category)

| Node | Inputs | Outputs | Purpose |
| :--- | :--- | :--- | :--- |
| **`OrbitX2VLingBotLoader`** | `model_root`, `vram_budget_gb`, `precision_mode` (`fast`/`exact`), `step_cache_thresh`, `attn_backend`, `kernel_mode` | `ORBIT_LINGBOT_PIPE` | Stage-isolated pipeline + `LingBotMoEAdapter` with exact-pinned Tier-2 streaming |
| **`OrbitX2VLingBotSampler`** | `orbit_pipe`, `prompt`, `width`, `height`, `num_frames`, `steps`, `seed`, `save_mp4` | `IMAGE`, `mp4_path`, `metrics_json` | Stage 1 → Stage 2 → Stage 3 inference; outputs standard ComfyUI `[T, H, W, 3]` `float32` `IMAGE` batch |
| **`OrbitX2VMagi2Planner`** | `paradigm` (`single`/`dual_pp`), `vram_budget_gb`, `activation_reserve_gb` | `plan_json`, `tier1_experts_per_layer`, `tier2_pinned_gb` | Pure-CPU capacity planner for MAGI-2 114B NVFP4 |
| **`OrbitX2VHardwareProbe`** | `gpu_index` | `telemetry_json` | Reports GPU VRAM, host RAM, and cgroup v2 memory headroom |
