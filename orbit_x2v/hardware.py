"""Hardware detection, PCIe/Attention probing, and tier auto-tuning."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psutil
import torch

_LOG = logging.getLogger(__name__)


@dataclass
class HardwareProfile:
    gpu_name: str
    gpu_index: int
    gpu_total_mb: float
    host_total_mb: float
    host_available_mb: float
    h2d_pinned_gbps: float | None = None
    compute_capability: tuple[int, int] = (0, 0)
    host_cgroup_available_mb: float | None = None
    best_exact_attn_backend: str = "native"
    best_fast_attn_backend: str = "native"
    attn_fp8_speedup: float | None = None

    @property
    def supports_triton_grouped_mm(self) -> bool:
        """Whether the selected GPU supports Triton BF16/W4A16 grouped GEMM kernels."""
        if self.compute_capability >= (8, 0):
            return True
        if self.compute_capability == (0, 0) and self.gpu_name.lower().startswith("cpu"):
            return False
        try:
            if not torch.cuda.is_available():
                return False
            major, minor = torch.cuda.get_device_capability(self.gpu_index)
            return (major, minor) >= (8, 0)
        except Exception:
            return False

    @property
    def supports_nvfp4(self) -> bool:
        """Whether the selected NVIDIA GPU supports native Blackwell NVFP4 Tensor Cores (SM 10.0+)."""
        if getattr(torch.version, "hip", None) is not None:
            return False
        if self.compute_capability >= (10, 0):
            return True
        if self.compute_capability == (0, 0) and self.gpu_name.lower().startswith("cpu"):
            return False
        if self.compute_capability != (0, 0):
            return False
        try:
            if not torch.cuda.is_available():
                return False
            major, minor = torch.cuda.get_device_capability(self.gpu_index)
            return (int(major), int(minor)) >= (10, 0)
        except Exception:
            return False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TierPlan:
    vram_budget_mb: float
    backbone_mb: float
    activation_and_workspace_mb: float
    ring_staging_mb: float
    tier1_expert_budget_mb: float
    expert_size_mb: float
    num_layers: int
    experts_per_layer: int
    total_experts: int
    gpu_cache_slots: int
    pinned_ram_slots: int
    disk_cold_slots: int
    ring_layers: int
    dequant_chunk_experts: int
    enable_tier3_disk: bool
    scalar_temb6: bool = True
    effective_host_avail_mb: float = 0.0
    attn_backend: str = "native"
    precision_mode: str = "fast"
    rho_dma: float | None = None
    use_strata_hot_placement: bool = False
    use_exact_page_pinning: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_stat_inactive_file(stat_path: Path, keys: tuple[str, ...]) -> int:
    if not stat_path.is_file():
        return 0
    found: dict[str, int] = {}
    try:
        for line in stat_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] in keys:
                found[parts[0]] = max(0, int(parts[1]))
    except (OSError, ValueError):
        pass
    for k in keys:
        if k in found:
            return found[k]
    return 0


def _iter_cgroup_ancestors(root: Path, rel_path: str) -> list[Path]:
    clean_parts = [p for p in rel_path.replace("\\", "/").split("/") if p not in ("", ".")]
    dirs: list[Path] = []
    cur = root
    dirs.append(cur)
    for part in clean_parts:
        if part == ".." or (len(part) >= 2 and part[1] == ":"):
            return [root]
        cur = cur / part
        dirs.append(cur)
    dirs.reverse()
    return dirs


def read_cgroup_available_mb(
    *,
    proc_cgroup_path: str | Path = "/proc/self/cgroup",
    cgroup_v2_root: str | Path = "/sys/fs/cgroup",
    cgroup_v1_root: str | Path = "/sys/fs/cgroup/memory",
) -> float | None:
    """Read tightest remaining cgroup v2/v1 memory headroom (MiB), walking ancestors & subtracting inactive_file."""
    proc_cg = Path(proc_cgroup_path)
    v2_rel: str | None = None
    v1_rel: str | None = None
    if proc_cg.is_file():
        try:
            for line in proc_cg.read_text(encoding="utf-8").splitlines():
                parts = line.split(":", 2)
                if len(parts) != 3 or not parts[2].startswith("/"):
                    continue
                if parts[0] == "0" and parts[1] == "":
                    v2_rel = parts[2]
                else:
                    subsystems = [s.strip() for s in parts[1].split(",") if s.strip()]
                    if "memory" in subsystems:
                        v1_rel = parts[2]
        except OSError:
            pass

    min_avail_bytes: int | None = None

    # 1. Cgroup v2: walk leaf -> root and pick minimum remaining headroom
    v2_root = Path(cgroup_v2_root)
    if v2_root.is_dir():
        for d in _iter_cgroup_ancestors(v2_root, v2_rel or "/"):
            cur_p = d / "memory.current"
            max_p = d / "memory.max"
            if not (cur_p.is_file() and max_p.is_file()):
                continue
            try:
                raw_max = max_p.read_text(encoding="utf-8").strip()
                if raw_max == "max":
                    continue
                mem_max = int(raw_max)
                mem_cur = int(cur_p.read_text(encoding="utf-8").strip())
                inactive = _parse_stat_inactive_file(d / "memory.stat", ("inactive_file",))
                eff_used = max(0, mem_cur - inactive)
                avail = max(0, mem_max - eff_used)
                min_avail_bytes = avail if min_avail_bytes is None else min(min_avail_bytes, avail)
            except (OSError, ValueError):
                continue

    if min_avail_bytes is not None:
        return round(min_avail_bytes / (1024.0**2), 1)

    # 2. Cgroup v1 fallback when no v2 numeric limit is active
    v1_root = Path(cgroup_v1_root)
    if v1_root.is_dir():
        for d in _iter_cgroup_ancestors(v1_root, v1_rel or "/"):
            cur_p = d / "memory.usage_in_bytes"
            max_p = d / "memory.limit_in_bytes"
            if not (cur_p.is_file() and max_p.is_file()):
                continue
            try:
                mem_max = int(max_p.read_text(encoding="utf-8").strip())
                if mem_max >= (1 << 60):
                    continue
                mem_cur = int(cur_p.read_text(encoding="utf-8").strip())
                inactive = _parse_stat_inactive_file(
                    d / "memory.stat", ("total_inactive_file", "inactive_file")
                )
                eff_used = max(0, mem_cur - inactive)
                avail = max(0, mem_max - eff_used)
                min_avail_bytes = avail if min_avail_bytes is None else min(min_avail_bytes, avail)
            except (OSError, ValueError):
                continue

    if min_avail_bytes is not None:
        return round(min_avail_bytes / (1024.0**2), 1)
    return None


def probe_h2d_bandwidth(device: torch.device | int = 0, probe_mb: int = 128) -> float:
    """Measure pinned-host-to-GPU DMA bandwidth in GiB/s."""
    num_bytes = probe_mb * 1024 * 1024
    host_buf = torch.empty(num_bytes, dtype=torch.uint8, pin_memory=True)
    host_buf.fill_(7)
    dev_buf = torch.empty(num_bytes, dtype=torch.uint8, device=device)

    dev_buf.copy_(host_buf, non_blocking=True)
    torch.cuda.synchronize(device)

    iters = 4
    t0 = time.perf_counter()
    for _ in range(iters):
        dev_buf.copy_(host_buf, non_blocking=True)
    torch.cuda.synchronize(device)
    dt = max(time.perf_counter() - t0, 1e-6)
    del dev_buf, host_buf
    return (iters * probe_mb / 1024.0) / dt


def probe_attention_backends(
    device: torch.device | int = 0,
    *,
    seq_len: int = 8192,
    num_heads: int = 16,
    head_dim: int = 128,
) -> tuple[str, str, float | None]:
    """Quick ~0.5s probe comparing Flash / cuDNN / Triton SageAttention-FP8 on local GPU."""
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from .backends.runtime import KernelDispatcher, get_device_runtime

    rt = get_device_runtime()
    dev = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
    with rt.device_context(dev):
        q = torch.randn((1, seq_len, num_heads, head_dim), dtype=torch.bfloat16, device=dev)
        k = torch.randn_like(q)
        v = torch.randn_like(q)

        def _time_ms(fn) -> float | None:
            try:
                _ = fn()
                torch.cuda.synchronize(dev)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(3):
                    _ = fn()
                e1.record()
                torch.cuda.synchronize(dev)
                return e0.elapsed_time(e1) / 3.0
            except Exception:
                return None

        def _sdpa(be):
            qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            with sdpa_kernel([be]):
                return F.scaled_dot_product_attention(qt, kt, vt).transpose(1, 2)

        t_flash = _time_ms(lambda: _sdpa(SDPBackend.FLASH_ATTENTION))
        t_cudnn = _time_ms(lambda: _sdpa(SDPBackend.CUDNN_ATTENTION))
        exact_cands = [(n, t) for n, t in (("cudnn", t_cudnn), ("flash", t_flash)) if t is not None]
        best_exact, best_exact_ms = min(exact_cands, key=lambda x: x[1]) if exact_cands else ("native", None)

        best_fast = best_exact
        fp8_speedup: float | None = None
        if KernelDispatcher.supports_sage_fp8(dev) and best_exact_ms is not None:
            from .fusion_kernels import triton_sage_fp8_full_attn

            t_fp8 = _time_ms(lambda: triton_sage_fp8_full_attn(q, k, v))
            if t_fp8 is not None and t_fp8 > 0.0:
                fp8_speedup = round(best_exact_ms / t_fp8, 3)
                if fp8_speedup >= 1.15:
                    best_fast = "sage_fp8"

        del q, k, v
        torch.cuda.empty_cache()
        return best_exact, best_fast, fp8_speedup


def detect_hardware(
    device: torch.device | int = 0,
    *,
    measure_pcie: bool = False,
    probe_attention: bool = False,
) -> HardwareProfile:
    if not torch.cuda.is_available():
        raise RuntimeError("orbit_x2v requires a CUDA GPU.")
    idx = device.index if isinstance(device, torch.device) else int(device)
    if idx is None:
        idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    cc = tuple(int(v) for v in torch.cuda.get_device_capability(idx)[:2])
    vm = psutil.virtual_memory()
    cg_avail = read_cgroup_available_mb()
    bw = probe_h2d_bandwidth(idx) if measure_pcie else None
    if probe_attention:
        best_exact, best_fast, fp8_sp = probe_attention_backends(idx)
    else:
        best_exact, best_fast, fp8_sp = "native", "native", None
    return HardwareProfile(
        gpu_name=props.name,
        gpu_index=idx,
        gpu_total_mb=props.total_memory / (1024.0**2),
        host_total_mb=vm.total / (1024.0**2),
        host_available_mb=vm.available / (1024.0**2),
        h2d_pinned_gbps=None if bw is None else round(bw, 2),
        compute_capability=cc,
        host_cgroup_available_mb=cg_avail,
        best_exact_attn_backend=best_exact,
        best_fast_attn_backend=best_fast,
        attn_fp8_speedup=fp8_sp,
    )


def estimate_activation_workspace_mb(
    *,
    num_tokens: int,
    hidden_size: int = 2048,
    moe_intermediate_size: int = 768,
    top_k: int = 8,
    dequant_chunk_experts: int = 64,
    safety_margin_mb: float = 1250.0,
    scalar_temb6: bool = True,
) -> float:
    """Estimate transient VRAM needed for activations, attention, and micro-chunked dequant."""
    per_expert_bf16_mb = (hidden_size * moe_intermediate_size * 2) / (1024.0**2)
    dequant_buf_mb = dequant_chunk_experts * per_expert_bf16_mb
    # Scalar temb6 eliminates redundant [S, 6D] modulation buffers, lowering activation slope.
    slope = 0.115 if scalar_temb6 else 0.245
    floor_mb = 2800.0 if scalar_temb6 else 3850.0
    return max(dequant_buf_mb + num_tokens * slope + safety_margin_mb, floor_mb)


def _resolve_attn_backend(
    hw: HardwareProfile,
    *,
    precision_mode: str,
    attn_backend: str,
) -> str:
    if precision_mode not in ("fast", "exact"):
        raise ValueError(f"precision_mode must be 'fast' or 'exact', got {precision_mode!r}")
    if attn_backend not in ("auto", "native", "flash", "cudnn", "sage_fp8"):
        raise ValueError(
            f"attn_backend must be one of auto|native|flash|cudnn|sage_fp8, got {attn_backend!r}"
        )
    cc = tuple(hw.compute_capability)
    is_nvidia_cuda = getattr(torch.version, "hip", None) is None
    if precision_mode == "exact":
        if attn_backend in ("auto", "sage_fp8"):
            return hw.best_exact_attn_backend
        return attn_backend

    # fast mode
    speedup_ok = hw.attn_fp8_speedup is None or float(hw.attn_fp8_speedup) >= 1.15
    if attn_backend == "auto":
        if is_nvidia_cuda and hw.best_fast_attn_backend == "sage_fp8" and speedup_ok and (cc == (0, 0) or cc >= (8, 9)):
            return "sage_fp8"
        # Require an explicit attention probe win before enabling sage_fp8 over native/cudnn/flash SDPA.
        return hw.best_exact_attn_backend
    if attn_backend == "sage_fp8" and ((not is_nvidia_cuda) or (cc != (0, 0) and cc < (8, 9))):
        return hw.best_exact_attn_backend
    return attn_backend


def auto_tune_plan(
    hw: HardwareProfile,
    *,
    vram_budget_gb: float,
    backbone_mb: float,
    expert_size_mb: float,
    num_layers: int,
    experts_per_layer: int,
    num_tokens: int = 12000,
    hidden_size: int = 2048,
    moe_intermediate_size: int = 768,
    top_k: int = 8,
    ring_layers: int = 2,
    dequant_chunk_experts: int = 64,
    pinned_ram_reserve_mb: float = 8192.0,
    safety_margin_mb: float = 1250.0,
    cuda_context_reserve_mb: float = 900.0,
    scalar_temb6: bool = True,
    precision_mode: str = "fast",
    attn_backend: str = "auto",
    est_block_compute_s: float | None = None,
    uma_resident: bool | None = None,
) -> TierPlan:
    """Compute tiered VRAM / Pinned-RAM / Cold-slot allocations and kernel strategy inside budget."""
    from .uma import classify_uma_hardware

    total_experts = num_layers * experts_per_layer
    if uma_resident is None:
        is_uma, _ = classify_uma_hardware(
            gpu_name=hw.gpu_name,
            is_integrated=False,
            gpu_total_bytes=int(hw.gpu_total_mb * (1024.0**2)),
            host_total_bytes=int(hw.host_total_mb * (1024.0**2)),
        )
    else:
        is_uma = bool(uma_resident)

    effective_host_avail_mb = hw.host_available_mb
    if hw.host_cgroup_available_mb is not None:
        effective_host_avail_mb = min(effective_host_avail_mb, hw.host_cgroup_available_mb)

    requested_mb = float(vram_budget_gb) * 1024.0
    effective_budget_mb = min(
        max(0.0, requested_mb - cuda_context_reserve_mb),
        hw.gpu_total_mb * 0.94,
    )
    if is_uma:
        effective_budget_mb = min(
            effective_budget_mb,
            max(0.0, effective_host_avail_mb - cuda_context_reserve_mb),
        )

    act_ws_mb = estimate_activation_workspace_mb(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        moe_intermediate_size=moe_intermediate_size,
        top_k=top_k,
        dequant_chunk_experts=dequant_chunk_experts,
        safety_margin_mb=safety_margin_mb,
        scalar_temb6=scalar_temb6,
    )
    eff_ring_layers = 0 if is_uma else ring_layers
    ring_staging_mb = eff_ring_layers * experts_per_layer * expert_size_mb
    tier1_budget_mb = max(
        0.0,
        effective_budget_mb - backbone_mb - act_ws_mb - ring_staging_mb,
    )
    gpu_cache_slots = min(total_experts, int(tier1_budget_mb // expert_size_mb))
    if is_uma and gpu_cache_slots < total_experts:
        # Constrained UMA budget cannot hold all experts -> keep ring staging for cold experts (no pinning).
        eff_ring_layers = ring_layers
        ring_staging_mb = eff_ring_layers * experts_per_layer * expert_size_mb
        tier1_budget_mb = max(
            0.0,
            effective_budget_mb - backbone_mb - act_ws_mb - ring_staging_mb,
        )
        gpu_cache_slots = min(total_experts, int(tier1_budget_mb // expert_size_mb))

    if is_uma and gpu_cache_slots >= total_experts:
        remaining_experts = 0
        pinned_ram_slots = 0
        disk_cold_slots = 0
    else:
        remaining_experts = max(0, total_experts - gpu_cache_slots)
        if is_uma:
            # Hot and cold experts share the same unified physical RAM pool.
            used_uma_mb = backbone_mb + act_ws_mb + ring_staging_mb + (gpu_cache_slots * expert_size_mb)
            usable_host_mb = max(0.0, effective_host_avail_mb - used_uma_mb - pinned_ram_reserve_mb)
        else:
            usable_host_mb = max(0.0, effective_host_avail_mb - pinned_ram_reserve_mb)
        max_pinned_slots = int(usable_host_mb // expert_size_mb)
        pinned_ram_slots = min(remaining_experts, max_pinned_slots)
        disk_cold_slots = max(0, remaining_experts - pinned_ram_slots)

    resolved_attn = _resolve_attn_backend(hw, precision_mode=precision_mode, attn_backend=attn_backend)

    rho_dma: float | None = None
    use_strata_hot = False
    if not is_uma and hw.h2d_pinned_gbps is not None and hw.h2d_pinned_gbps > 0.0:
        cold_per_layer = remaining_experts / max(1, num_layers)
        t_cold_dma_s = (cold_per_layer * expert_size_mb / 1024.0) / hw.h2d_pinned_gbps
        block_s = est_block_compute_s if est_block_compute_s is not None else max(0.05, num_tokens / 120000.0)
        rho_dma = round(t_cold_dma_s / max(block_s, 1e-6), 3)
        use_strata_hot = bool(rho_dma >= 0.7)

    cold_total_mb = remaining_experts * expert_size_mb
    if disk_cold_slots > 0:
        _LOG.warning(
            "OrbitX2V Tier-3 NVMe cold expert paging is not implemented in TieredExpertStore; "
            "%d cold experts still require %.1f MiB host RAM (available=%.1f MiB).",
            disk_cold_slots,
            cold_total_mb,
            effective_host_avail_mb,
        )
    use_exact_page_pinning = bool(
        not is_uma and effective_host_avail_mb > 0.0 and cold_total_mb > 0.65 * effective_host_avail_mb
    )

    return TierPlan(
        vram_budget_mb=round(effective_budget_mb, 1),
        backbone_mb=round(backbone_mb, 1),
        activation_and_workspace_mb=round(act_ws_mb, 1),
        ring_staging_mb=round(ring_staging_mb, 1),
        tier1_expert_budget_mb=round(gpu_cache_slots * expert_size_mb, 1),
        expert_size_mb=round(expert_size_mb, 4),
        num_layers=num_layers,
        experts_per_layer=experts_per_layer,
        total_experts=total_experts,
        gpu_cache_slots=gpu_cache_slots,
        pinned_ram_slots=pinned_ram_slots,
        disk_cold_slots=disk_cold_slots,
        ring_layers=eff_ring_layers,
        dequant_chunk_experts=dequant_chunk_experts,
        enable_tier3_disk=False,
        scalar_temb6=bool(scalar_temb6),
        effective_host_avail_mb=round(effective_host_avail_mb, 1),
        attn_backend=resolved_attn,
        precision_mode=precision_mode,
        rho_dma=rho_dma,
        use_strata_hot_placement=use_strata_hot,
        use_exact_page_pinning=use_exact_page_pinning,
    )
