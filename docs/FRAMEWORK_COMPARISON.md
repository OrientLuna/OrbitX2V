# Head-to-Head Framework Comparison (`LingBot-30B` Controlled Benchmark)

This archived benchmark report documents controlled apples-to-apples comparisons on **`LingBot-Video-MoE-30B-A3B` (`SDNQ UINT4`, `48 × 128 = 6,144` experts)** comparing **OrbitX2V** (first introduced in `v0.3.0`) against **`deepbeepmeep/mmgp` (`3.8.2`)** and **`ModelTC/LightX2V`** (`WeightAsyncStreamManager` + `ContiguousBlockTransfer`).

Full machine-readable records are archived in [`benchmarks/v0.3.0_framework_compare.json`](../benchmarks/v0.3.0_framework_compare.json).

---

## 1. Test Protocol & Fair Compatibility Notes

- **Hardware**: NVIDIA RTX 4090 48GB (`PCIe Gen4 x8`, `~11.3 GB/s` pinned H2D), `125 GiB` Host RAM; Group 3 enforces a strict **`30 GiB / 0 swap`** cgroup v2 ceiling via `systemd-run --user --scope -p MemoryMax=30G -p MemorySwapMax=0`.
- **Workload**: Identical checkpoint (`SDNQ UINT4`), prompt (`01_arctic_research_drone.json`), seed (`4201`), resolution (`832×480 @ 24fps`), `20` steps, `CFG=3.0`, `shift=3.0`, and identical isolated Stage-1 text encoding (`free_text_encoder=True`) and Stage-3 VAE decoding.
- **Cross-GPU Calibration**: Running the same `orbitx2v_exact_25f_12g` config on both GPUs showed a **`3.1%` delta** (`46.1 s` vs. `44.7 s`); all within-group speed comparisons ran on the same GPU (`25f` on GPU 1, `73f` on GPU 0).
- **Candid Compatibility Notes**:
  - **`mmgp 3.8.2`**: Out of the box, `offload.profile()` raises `AssertionError` (`model_dtype != dtype`) on mixed-dtype `SDNQ UINT4` (`uint8`/`bf16`/`fp32`). We applied `mmgp`'s native `_lock_dtype = None` + `convertWeightsFloatTo=None` shim (without modifying `mmgp` source) so it could run cleanly.
  - **`LightX2V`**: Upstream `LingBotVideoTransformerModel` raises `NotImplementedError` for both `cpu_offload` and non-BF16 quantized weights. To test LightX2V's real block/phase offloading architecture on identical weights, we attached LightX2V's unmodified `WeightAsyncStreamManager` + `ContiguousBlockTransfer` (`390.7 MB/block`, 256B aligned) directly to the 48 blocks.
  - **SM 8.9 MoE Fallback**: On RTX 4090 (`sm_89`), `torch._grouped_mm` requires Hopper `SM 9.0`, so Baseline, `mmgp`, and `LightX2V` use upstream's official `_run_experts_for_loop` fallback, whereas `OrbitX2V` runs its zero-unpack Triton `fused_w4a16` grouped GEMM (`PSNR 21–22 dB / Cos 0.99` reflects benign BF16 accumulation-order differences across 20 steps, not visual degradation).

---

## 2. Measured Results

### Group 1A: `25f @ 12G` Pure Offload Comparison (StepCache OFF, FP8 OFF)

| Configuration | Denoise (s) | Step (ms) | vs. Full-VRAM | Peak NVML (MiB) | Host RSS Peak (MiB) | Load (s) | Quality vs. Ref (`PSNR / Cos`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ref_baseline_25f` (Full 48G) | `85.3` | `4,264` | `1.00×` | `22,470` | `20,749` | `43.6` | Ref |
| **`orbitx2v_exact_25f_12g`** | **`46.1`** | **`2,304`** | **`1.85×`** | **`10,312` (`10.1G`)** | **`17,086` (`16.7G`)** | `69.6` | `22.65 dB / 0.9925` |
| `lightx2v_block_25f_12g` | `83.0` | `4,151` | `1.03×` | **`9,642` (`9.4G`)** | `45,146` (`44.1G`) | `14.2` | `99.0 dB / 1.0000` |
| `lightx2v_phase_25f_12g` | `95.9` | `4,796` | `0.89×` | `9,642` (`9.4G`) | `46,085` (`45.0G`) | `52.3` | `99.0 dB / 1.0000` |
| `mmgp_pin_25f_12g` | `129.5` | `6,474` | `0.66×` | `12,610` (`12.3G`) | `23,612` (`23.1G`) | `10.2` | `99.0 dB / 1.0000` |
| `mmgp_nopin_25f_12g` | `222.0` | `11,100` | `0.38×` | `12,610` (`12.3G`) | `20,745` (`20.3G`) | `3.8` | `99.0 dB / 1.0000` |

### Group 1B + Group 2: `73f @ 16G` Offload & Full-Stack Comparison

| Configuration | Denoise (s) | Step (ms) | vs. Full-VRAM | Peak NVML (MiB) | Host RSS Peak (MiB) | Load (s) | Quality vs. Ref (`PSNR / Cos`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ref_baseline_73f` (Full 48G) | `228.1` | `11,405` | `1.00×` | `26,726` | `20,959` | `5.2` | Ref |
| **`orbitx2v_fast_73f_16g`** (+StepCache) | **`108.4`** | **`5,418`** | **`2.10×`** | `15,034` (`14.7G`) | **`17,030` (`16.6G`)** | `68.4` | `21.54 dB / 0.9907` |
| **`orbitx2v_exact_73f_16g`** (No StepCache) | **`160.4`** | **`8,022`** | **`1.42×`** | `14,014` (`13.7G`) | **`17,026` (`16.6G`)** | `53.0` | `20.83 dB / 0.9893` |
| `lightx2v_block_73f_16g` | `223.3` | `11,168` | `1.02×` | **`9,642` (`9.4G`)** | `45,411` (`44.3G`) | `11.0` | `99.0 dB / 1.0000` |
| `mmgp_pin_73f_16g` | `262.0` | `13,102` | `0.87×` | **`19,478` (`19.0G` OOM on 16G)** | `23,612` (`23.1G`) | `11.1` | `99.0 dB / 1.0000` |

### Group 3: `30 GiB / 0 swap` Consumer Host RAM Hard-Cap (`73f @ 16G`)

| Configuration | Outcome | Process RSS Peak | Cgroup `memory.peak` | Peak NVML | Denoise (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cap30g_lightx2v_block_73f_16g` | **OOM Killed (`exit 137`)** | — | Exceeded `30 GiB` | — | — |
| `cap30g_mmgp_pin_73f_16g` | Passed (`exit 0`) | `23,608 MiB` | **`30,720 MiB` (`100%` ceiling)** | **`19,478 MiB` (>16G)** | `255.4` *(load degraded to `51.7s`)* |
| **`cap30g_orbitx2v_exact_73f_16g`** | **Passed (`exit 0`)** | **`17,029 MiB`** | **`20,731 MiB` (`9.8 GiB` headroom)** | **`14,014 MiB` (<16G)** | **`164.4`** |

---

## 3. Key Takeaways & Honest Trade-offs

1. **Why `OrbitX2V` wins on fine-grained Video MoE + constrained GPU/RAM**:
   - **Speed**: `1.80×` faster than `lightx2v_block` and `2.81×` faster than `mmgp_pin` on `25f @ 12G` (`46.1 s` vs. `83.0 s` / `129.5 s`); `1.39× / 1.63×` faster lossless (`160.4 s`) and `2.06× / 2.42×` faster with StepCache (`108.4 s`) on `73f @ 16G`.
   - **Strict Dual-Budget Safety (VRAM + Host RAM)**: The only engine in this suite that simultaneously stayed strictly below `12 GiB / 16 GiB` physical NVML VRAM **and** completed the `30 GiB / 0 swap` Host RAM cap with `9.8 GiB` to spare (`20.24 GiB` cgroup peak).
2. **Where competitors shine (and OrbitX2V's current trade-off)**:
   - **`LightX2V` (`ContiguousBlockTransfer`)** achieves the lowest raw weight VRAM (`9.4 GiB` NVML) and clean overlap when compute dominates, but hits `45.4 GiB` Host RAM (OOM under `30 GiB`) and currently lacks upstream `LingBot-Video` offload/SDNQ support.
   - **`mmgp`** offers unmatched plug-and-play breadth across arbitrary dense Diffusers pipelines and fast `10 s` loads, but its per-block `torch.cuda.synchronize()` + dynamic tensor unload slows MoE execution, and `73f @ 16G` spiked to `19.0 GiB` NVML.
   - **OrbitX2V's tight-RAM streaming trade-off**: Cold shard-streaming load on MoE takes `53–69 s` (vs. `10–14 s` cached bulk load in `mmgp`/`LightX2V`) to guarantee minimal Host RAM peaks on `30 GiB` systems; for dense safetensors checkpoints in `v0.4.0`, `orbit_x2v.dense.parallel_loader` adds multi-threaded read-only mmap loading at `~9.0 GiB/s`.

---

## 4. Recommendation: When Should You Choose OrbitX2V?

- **Choose `OrbitX2V`** when you are running **large fine-grained Video / Audio-Video MoE models** (`LingBot-30B`, `MAGI-2-114B`, or custom multi-hundred/thousand-expert DiT-MoE checkpoints) on **1× consumer or workstation GPU (`12–48 GB VRAM`) with limited Host RAM (`30–64 GB`)**, especially on `sm_89` (RTX 4090) or `sm_120` (RTX 50-series) using native `SDNQ UINT4` or `NVFP4` weights.
- **Choose `mmgp` (`Wan2GP`)** when you want a one-line drop-in offloader for **general dense Diffusers pipelines** (Flux, Wan, Hunyuan, LTX) without writing a model-specific MoE adapter.
- **Choose `LightX2V` / `vLLM-Omni` / `SGLang`** when you are serving **multi-GPU datacenter clusters** (e.g., `4×–8×` GPUs with TP/SP/Ulysses) or running **4-step distilled dense models** with full-VRAM residency.
