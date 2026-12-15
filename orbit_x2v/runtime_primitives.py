"""Unified runtime admission state machine, budget contract, and thrash guard primitives."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Literal, Sequence

import psutil

try:
    import resource
except ImportError:  # Windows has no getrusage/ru_majflt.
    resource = None

if TYPE_CHECKING:
    from .plugins.hardware_probe import HardwareSnapshot

AdmissionState = Literal["resident", "streamed", "tier3_disk", "fail_fast"]

BACKEND_SUPPORT_STATUS: dict[str, str] = {
    "cuda": "supported",
    "cpu": "fallback_diagnostics_only",
    "rocm": "unavailable_roadmap",
    "npu": "unavailable_roadmap",
    "mps": "unavailable_roadmap",
    "xpu": "unavailable_roadmap",
}


def format_budget_error_guidance(decision: "AdmissionDecision") -> str:
    """Format concise, actionable EN + ZH remediation tips for tight-budget admission failures."""
    tips: list[str] = []
    if decision.remediation:
        tips.extend(decision.remediation)
    return (
        "Actionable remediation / 建议处理方式: "
        + (" | ".join(tips) if tips else "Lower resolution/frames, close background memory consumers, or opt into lightweight Stage-1 encoding.")
    )


@dataclass(frozen=True)
class ClampedBudgetLimits:
    """Effective hard limits after clamping an overrideable contract to live hardware."""

    effective_vram_gib: float
    effective_ram_gib: float
    hw_vram_limit_gib: float
    hw_ram_limit_gib: float
    clamp_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class WorkloadBudgetContract:
    """Overridable workload budget contract strictly clamped to hardware & cgroup limits."""

    vram_budget_gib: float | None = None
    ram_budget_gib: float | None = None
    allow_tier3_disk: bool = True
    prefer_pinned_host: bool = True
    preserve_fidelity: bool = True
    stage_isolated: bool = True
    safety_headroom_gib: float = 1.5
    host_headroom_gib: float = 2.0

    def clamped_to(self, hw: HardwareSnapshot) -> ClampedBudgetLimits:
        """Clamp requested VRAM/RAM caps to actual physical/cgroup limits (never exceed hardware)."""
        notes: list[str] = []
        if hw.topology_kind == "cpu_only" or not hw.devices:
            hw_vram = 0.0
        elif hw.topology_kind == "single_uma" and len(hw.devices) == 1:
            dev_vram = float(hw.devices[0].vram_total_gib)
            host_eff = float(hw.host.effective_available_gib)
            cg = hw.host.cgroup_available_gib
            uma_cap = min(dev_vram, float(cg)) if cg is not None else dev_vram
            hw_vram = min(uma_cap, host_eff) if host_eff > 0.0 else uma_cap
        else:
            hw_vram = max(float(d.vram_total_gib) for d in hw.devices)

        hw_ram = max(0.0, float(hw.host.effective_available_gib))
        if hw.topology_kind == "single_uma":
            hw_ram = min(hw_ram, hw_vram) if hw_ram > 0.0 else hw_vram

        if self.vram_budget_gib is not None:
            req_vram = max(0.0, float(self.vram_budget_gib))
            eff_vram = min(req_vram, hw_vram)
            if req_vram > hw_vram + 1e-6:
                notes.append(
                    f"Requested vram_budget_gib={req_vram:.2f} clamped to hardware limit {hw_vram:.2f} GiB."
                )
        else:
            eff_vram = hw_vram

        if self.ram_budget_gib is not None:
            req_ram = max(0.0, float(self.ram_budget_gib))
            eff_ram = min(req_ram, hw_ram)
            if req_ram > hw_ram + 1e-6:
                notes.append(
                    f"Requested ram_budget_gib={req_ram:.2f} clamped to effective host/cgroup limit {hw_ram:.2f} GiB."
                )
        else:
            eff_ram = hw_ram

        return ClampedBudgetLimits(
            effective_vram_gib=round(eff_vram, 3),
            effective_ram_gib=round(eff_ram, 3),
            hw_vram_limit_gib=round(hw_vram, 3),
            hw_ram_limit_gib=round(hw_ram, 3),
            clamp_notes=tuple(notes),
        )


@dataclass(frozen=True)
class StageFootprint:
    """Memory footprint and streaming capability of one execution stage (e.g. text_encoder, dit, vae)."""

    name: str
    weights_gib: float
    activations_gib: float = 0.0
    scratch_gib: float = 0.0
    min_resident_vram_gib: float | None = None
    streamable: bool = True
    supports_tier3_disk: bool = False
    num_blocks: int = 0
    block_size_gib: float | None = None

    @property
    def per_block_gib(self) -> float:
        if self.block_size_gib is not None:
            return max(0.0, float(self.block_size_gib))
        if self.num_blocks > 0:
            return max(0.0, (float(self.weights_gib) * 0.85) / float(self.num_blocks))
        return 0.0

    @property
    def total_vram_gib(self) -> float:
        return max(0.0, float(self.weights_gib) + float(self.activations_gib) + float(self.scratch_gib))

    @property
    def min_streamed_vram_gib(self) -> float:
        if self.min_resident_vram_gib is not None:
            return max(0.0, float(self.min_resident_vram_gib))
        if self.streamable and self.num_blocks > 0:
            non_block = max(0.0, float(self.weights_gib) - self.per_block_gib * float(self.num_blocks))
            return max(0.5, non_block + 2.0 * self.per_block_gib + float(self.activations_gib) + float(self.scratch_gib))
        return self.total_vram_gib


@dataclass(frozen=True)
class StageAdmissionPlan:
    """Resolved per-stage placement under the chosen AdmissionState."""

    stage_name: str
    state: AdmissionState
    vram_gib: float
    ram_gib: float
    disk_gib: float
    keep_gpu_blocks: int | None = None
    pin_host: bool = False


@dataclass(frozen=True)
class AdmissionDecision:
    """Result of evaluating the 4-state monotonic admission state machine."""

    state: AdmissionState
    effective_vram_gib: float
    effective_ram_gib: float
    stage_plans: tuple[StageAdmissionPlan, ...]
    feasible: bool
    reasons: tuple[str, ...] = ()
    remediation: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class OrbitBudgetExceededError(RuntimeError):
    """Fail-fast error raised when workload requirements cannot fit clamped VRAM/RAM budgets."""

    def __init__(self, decision: AdmissionDecision, message: str | None = None) -> None:
        self.decision = decision
        if message is None:
            reason_txt = "; ".join(decision.reasons) or "budget exceeded"
            guidance = format_budget_error_guidance(decision)
            message = (
                f"OrbitBudgetExceededError(state={decision.state}, "
                f"vram_limit={decision.effective_vram_gib:.2f}GiB, "
                f"ram_limit={decision.effective_ram_gib:.2f}GiB): {reason_txt}. {guidance}"
            )
        super().__init__(message)


def _peak_usage(plans: Sequence[StageAdmissionPlan], *, isolated: bool, is_uma: bool) -> tuple[float, float]:
    if not plans:
        return 0.0, 0.0
    if isolated:
        peak_vram = max(p.vram_gib for p in plans)
        peak_ram = max((p.vram_gib + p.ram_gib) if is_uma else p.ram_gib for p in plans)
        return peak_vram, peak_ram
    sum_vram = sum(p.vram_gib for p in plans)
    sum_ram = sum((p.vram_gib + p.ram_gib) if is_uma else p.ram_gib for p in plans)
    return sum_vram, sum_ram


def evaluate_pipeline_admission(
    hw: HardwareSnapshot,
    stages: Sequence[StageFootprint],
    contract: WorkloadBudgetContract | None = None,
    *,
    fail_fast: bool = False,
) -> AdmissionDecision:
    """Evaluate pipeline stages along the monotonic ladder: resident -> streamed -> tier3_disk -> fail_fast."""
    cfg = contract if contract is not None else WorkloadBudgetContract()
    limits = cfg.clamped_to(hw)
    is_uma = hw.topology_kind == "single_uma"
    eff_vram = limits.effective_vram_gib
    eff_ram = limits.effective_ram_gib
    usable_vram = max(0.0, eff_vram - max(0.0, float(cfg.safety_headroom_gib)))
    usable_ram = max(0.0, eff_ram - max(0.0, float(cfg.host_headroom_gib)))
    notes = list(limits.clamp_notes)

    if hw.topology_kind == "cpu_only" or not hw.devices or eff_vram <= 0.0:
        dec = AdmissionDecision(
            state="fail_fast",
            effective_vram_gib=eff_vram,
            effective_ram_gib=eff_ram,
            stage_plans=(),
            feasible=False,
            reasons=tuple([*notes, "No accelerator VRAM budget available for pipeline execution."]),
            remediation=("Attach a supported accelerator device or raise vram_budget_gib.",),
        )
        if fail_fast:
            raise OrbitBudgetExceededError(dec)
        return dec

    # State 1: Resident
    res_plans = tuple(
        StageAdmissionPlan(
            stage_name=s.name,
            state="resident",
            vram_gib=round(s.total_vram_gib, 3),
            ram_gib=round(0.0 if is_uma else min(s.weights_gib * 0.25, 1.5), 3),
            disk_gib=0.0,
            keep_gpu_blocks=(s.num_blocks if s.num_blocks > 0 else None),
            pin_host=False,
        )
        for s in stages
    )
    res_vram, res_ram = _peak_usage(res_plans, isolated=cfg.stage_isolated, is_uma=is_uma)
    ram_ok_res = (res_ram <= usable_ram) if is_uma else (res_ram <= eff_ram)
    if res_vram <= usable_vram and ram_ok_res:
        return AdmissionDecision(
            state="resident",
            effective_vram_gib=eff_vram,
            effective_ram_gib=eff_ram,
            stage_plans=res_plans,
            feasible=True,
            reasons=tuple(
                [*notes, f"Resident execution fits peak {res_vram:.2f} GiB VRAM / {res_ram:.2f} GiB host pool."]
            ),
            remediation=(),
        )

    # State 2: Streamed (2-slot block/tier streaming within host RAM)
    stream_plans: list[StageAdmissionPlan] = []
    stream_vram_ok = True
    stream_reasons: list[str] = list(notes)
    for s in stages:
        if s.total_vram_gib <= usable_vram:
            stream_plans.append(
                StageAdmissionPlan(
                    stage_name=s.name,
                    state="resident",
                    vram_gib=round(s.total_vram_gib, 3),
                    ram_gib=round(0.0 if is_uma else min(s.weights_gib * 0.25, 1.5), 3),
                    disk_gib=0.0,
                    keep_gpu_blocks=(s.num_blocks if s.num_blocks > 0 else None),
                    pin_host=False,
                )
            )
            continue
        if not s.streamable:
            stream_vram_ok = False
            stream_reasons.append(
                f"Non-streamable stage '{s.name}' requires {s.total_vram_gib:.2f} GiB > usable VRAM {usable_vram:.2f} GiB."
            )
            break
        if s.min_streamed_vram_gib > usable_vram:
            stream_vram_ok = False
            stream_reasons.append(
                f"Stage '{s.name}' minimum streamed footprint {s.min_streamed_vram_gib:.2f} GiB exceeds usable VRAM {usable_vram:.2f} GiB."
            )
            break
        if s.num_blocks > 0 and s.per_block_gib > 0.0:
            overhead = float(s.activations_gib) + float(s.scratch_gib) + 2.0 * s.per_block_gib
            non_block = max(0.0, float(s.weights_gib) - s.per_block_gib * float(s.num_blocks))
            keep = int(max(0, min(s.num_blocks, (usable_vram - overhead - non_block) // s.per_block_gib)))
            resident_w = non_block + keep * s.per_block_gib
            cold_ram = max(0.0, (s.num_blocks - keep) * s.per_block_gib)
            vram_used = resident_w + overhead
        else:
            keep = None
            cold_ram = max(0.0, float(s.weights_gib) - max(0.0, usable_vram - float(s.activations_gib) - float(s.scratch_gib)))
            vram_used = min(usable_vram, s.total_vram_gib)
        pin_ok = bool(cfg.prefer_pinned_host and not is_uma and (cold_ram * 1.15 <= usable_ram))
        stream_plans.append(
            StageAdmissionPlan(
                stage_name=s.name,
                state="streamed",
                vram_gib=round(vram_used, 3),
                ram_gib=round(cold_ram, 3),
                disk_gib=0.0,
                keep_gpu_blocks=keep,
                pin_host=pin_ok,
            )
        )

    if stream_vram_ok:
        st_vram, st_ram = _peak_usage(stream_plans, isolated=cfg.stage_isolated, is_uma=is_uma)
        if st_vram <= usable_vram and st_ram <= usable_ram:
            return AdmissionDecision(
                state="streamed",
                effective_vram_gib=eff_vram,
                effective_ram_gib=eff_ram,
                stage_plans=tuple(stream_plans),
                feasible=True,
                reasons=tuple(
                    [*notes, f"2-slot streaming fits peak {st_vram:.2f} GiB VRAM / {st_ram:.2f} GiB RAM."]
                ),
                remediation=(),
            )
        stream_reasons.append(
            f"Streamed host memory demand {st_ram:.2f} GiB exceeds usable RAM {usable_ram:.2f} GiB."
        )

    # State 3: Tier-3 / Disk paging for cold streamable tensors (when explicitly allowed & stage supports it)
    if stream_vram_ok and cfg.allow_tier3_disk:
        tier3_plans: list[StageAdmissionPlan] = []
        tier3_ok = True
        for p, s in zip(stream_plans, stages):
            need_ram = (p.vram_gib + p.ram_gib) if is_uma else p.ram_gib
            if need_ram <= usable_ram:
                tier3_plans.append(p)
                continue
            if not s.supports_tier3_disk:
                tier3_ok = False
                stream_reasons.append(
                    f"Stage '{s.name}' needs {need_ram:.2f} GiB RAM (> {usable_ram:.2f} GiB) and does not support Tier-3 disk paging."
                )
                break
            overflow = need_ram - usable_ram
            ram_kept = max(0.5, p.ram_gib - overflow)
            tier3_plans.append(
                StageAdmissionPlan(
                    stage_name=s.name,
                    state="tier3_disk",
                    vram_gib=p.vram_gib,
                    ram_gib=round(ram_kept, 3),
                    disk_gib=round(overflow, 3),
                    keep_gpu_blocks=p.keep_gpu_blocks,
                    pin_host=False,
                )
            )
        if tier3_ok:
            t3_vram, t3_ram = _peak_usage(tier3_plans, isolated=cfg.stage_isolated, is_uma=is_uma)
            if t3_vram <= usable_vram and t3_ram <= usable_ram + 1e-6:
                return AdmissionDecision(
                    state="tier3_disk",
                    effective_vram_gib=eff_vram,
                    effective_ram_gib=eff_ram,
                    stage_plans=tuple(tier3_plans),
                    feasible=True,
                    reasons=tuple(
                        [
                            *notes,
                            f"Tier-3 disk cold paging keeps active RAM <= {t3_ram:.2f}/{eff_ram:.2f} GiB and VRAM <= {t3_vram:.2f} GiB.",
                        ]
                    ),
                    remediation=(),
                )

    # State 4: Fail-Fast
    remediation: list[str] = [
        "Isolate or shorten generation resolution/frames or increase free host RAM / cgroup limit.",
    ]
    if cfg.preserve_fidelity:
        remediation.append(
            "If high-VRAM text encoder is blocked under preserve_fidelity=True, switch explicitly to preserve_fidelity=False (lightweight_plato) rather than silent quality degradation."
        )
    if not cfg.allow_tier3_disk:
        remediation.append("Enable allow_tier3_disk=True on workloads that support NVMe cold paging.")

    fail_dec = AdmissionDecision(
        state="fail_fast",
        effective_vram_gib=eff_vram,
        effective_ram_gib=eff_ram,
        stage_plans=tuple(stream_plans),
        feasible=False,
        reasons=tuple(stream_reasons),
        remediation=tuple(remediation),
    )
    if fail_fast:
        raise OrbitBudgetExceededError(fail_dec)
    return fail_dec


@dataclass(frozen=True)
class ThrashSample:
    """Single step observation recorded by ProgressThrashMonitor."""

    step: int
    duration_s: float
    rss_gib: float
    major_faults: int | None
    thrashing: bool
    reason: str = ""


class ProgressThrashMonitor:
    """Detect severe swap/disk thrashing via step latency spikes, major page faults, and RSS growth."""

    def __init__(
        self,
        *,
        stall_multiplier: float = 4.0,
        max_step_seconds: float | None = None,
        max_rss_growth_gib: float = 4.0,
        max_major_faults_per_step: int = 256,
        warmup_steps: int = 1,
        on_thrash: Callable[[ThrashSample], None] | None = None,
    ) -> None:
        self.stall_multiplier = max(1.2, float(stall_multiplier))
        self.max_step_seconds = float(max_step_seconds) if max_step_seconds is not None else None
        self.max_rss_growth_gib = max(0.25, float(max_rss_growth_gib))
        self.max_major_faults_per_step = max(1, int(max_major_faults_per_step))
        self.warmup_steps = max(0, int(warmup_steps))
        self.on_thrash = on_thrash
        self._proc = psutil.Process()
        self._step_start_t: float | None = None
        self._step_start_majflt: int | None = 0
        self._baseline_durations: list[float] = []
        self._initial_rss_gib: float = self.current_rss_gib()
        self.history: list[ThrashSample] = []

    @staticmethod
    def _current_major_faults() -> int | None:
        if resource is None:
            return None
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_majflt)

    def current_rss_gib(self) -> float:
        return float(self._proc.memory_info().rss) / (1024.0**3)

    def begin_step(self) -> None:
        self._step_start_t = time.perf_counter()
        self._step_start_majflt = self._current_major_faults()

    def end_step(
        self,
        step: int,
        *,
        duration_s: float | None = None,
        rss_gib: float | None = None,
        major_faults: int | None = None,
    ) -> ThrashSample:
        if duration_s is None:
            dur = (time.perf_counter() - self._step_start_t) if self._step_start_t is not None else 0.0
        else:
            dur = float(duration_s)
        rss = self.current_rss_gib() if rss_gib is None else float(rss_gib)
        majflt = major_faults
        if majflt is None and self._step_start_majflt is not None:
            current = self._current_major_faults()
            if current is not None:
                majflt = max(0, current - self._step_start_majflt)

        reasons: list[str] = []
        step_idx = int(step)
        if step_idx >= self.warmup_steps:
            if not self._baseline_durations:
                self._baseline_durations.append(max(dur, 1e-4))
            else:
                baseline = sorted(self._baseline_durations)[len(self._baseline_durations) // 2]
                if len(self._baseline_durations) < 3 and dur <= baseline * self.stall_multiplier:
                    self._baseline_durations.append(max(dur, 1e-4))
                if dur > baseline * self.stall_multiplier and majflt is not None and majflt >= self.max_major_faults_per_step // 4:
                    reasons.append(
                        f"step latency {dur:.2f}s > {self.stall_multiplier:.1f}x baseline ({baseline:.2f}s) with {majflt} major faults"
                    )
        if self.max_step_seconds is not None and dur > self.max_step_seconds:
            reasons.append(f"step latency {dur:.2f}s exceeded ceiling {self.max_step_seconds:.2f}s")
        if majflt is not None and majflt >= self.max_major_faults_per_step:
            reasons.append(f"major page faults {majflt} >= {self.max_major_faults_per_step}")
        if rss - self._initial_rss_gib > self.max_rss_growth_gib:
            reasons.append(
                f"RSS growth +{rss - self._initial_rss_gib:.2f} GiB exceeded {self.max_rss_growth_gib:.2f} GiB"
            )

        sample = ThrashSample(
            step=step_idx,
            duration_s=round(dur, 4),
            rss_gib=round(rss, 3),
            major_faults=majflt,
            thrashing=bool(reasons),
            reason="; ".join(reasons),
        )
        self.history.append(sample)
        if sample.thrashing and self.on_thrash is not None:
            self.on_thrash(sample)
        return sample
