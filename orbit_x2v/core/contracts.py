"""Pure Python data contracts for OrbitX2V v0.8+ (zero ComfyUI / torch imports)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Any

JOB_SPEC_SCHEMA_VERSION = 1


class Ownership(str, Enum):
    """Explicit owner governing model residency, mutation, and disposal."""

    COMFY_MANAGED = "comfy_managed"
    WORKER_OWNED = "worker_owned"
    STANDALONE_OWNED = "standalone_owned"


class JobStatus(str, Enum):
    """Finite state machine for isolated worker job execution."""

    QUEUED = "QUEUED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    OOM = "OOM"
    CANCELLING = "CANCELLING"
    CANCELLED = "CANCELLED"


class OwnershipError(RuntimeError):
    """Raised when code attempts destructive disposal of a model it does not own."""


class MemoryAdmissionError(RuntimeError):
    """Raised when pre-flight RAM/VRAM/UMA headroom cannot satisfy job admission."""


VALID_OPERATIONS = ("probe", "synthetic_smoke", "generate")
VALID_ISOLATIONS = ("job", "stage", "inproc")


@dataclass
class JobSpec:
    """Validated JobSpec v1 for headless CLI and isolated subprocess worker execution."""

    job_id: str
    operation: str = "generate"
    schema_version: int = JOB_SPEC_SCHEMA_VERSION
    model: dict[str, Any] = field(default_factory=dict)
    input: dict[str, Any] = field(default_factory=dict)
    sampling: dict[str, Any] = field(default_factory=dict)
    execution: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> list[str]:
        errors: list[str] = []
        if int(self.schema_version) != JOB_SPEC_SCHEMA_VERSION:
            errors.append(
                f"Unsupported schema_version={self.schema_version!r}; expected {JOB_SPEC_SCHEMA_VERSION}"
            )
        if not isinstance(self.job_id, str) or not self.job_id.strip():
            errors.append("job_id must be a non-empty string")
        elif any(sep in self.job_id for sep in ("/", "\\", "..")):
            errors.append(f"job_id contains unsafe path characters: {self.job_id!r}")
        if self.operation not in VALID_OPERATIONS:
            errors.append(f"operation={self.operation!r} must be one of {VALID_OPERATIONS}")

        isolation = str(self.execution.get("isolation", "job")).strip().lower()
        if isolation not in VALID_ISOLATIONS:
            errors.append(f"execution.isolation={isolation!r} must be one of {VALID_ISOLATIONS}")

        for float_key in ("host_margin_gib", "vram_margin_gib", "estimated_host_peak_gib", "estimated_vram_peak_gib"):
            if float_key in self.execution:
                val = self.execution[float_key]
                if not isinstance(val, (int, float)) or val < 0:
                    errors.append(f"execution.{float_key} must be a non-negative number")

        if self.operation == "generate":
            ckpt = str(self.model.get("checkpoint", "")).strip()
            family = str(self.model.get("family", "")).strip()
            if not family:
                errors.append("model.family is required for operation='generate'")
            if not ckpt:
                errors.append("model.checkpoint is required for operation='generate'")
            for dim_key in ("width", "height", "frames", "steps"):
                if dim_key in self.sampling:
                    val = self.sampling[dim_key]
                    if not isinstance(val, int) or val <= 0:
                        errors.append(f"sampling.{dim_key} must be a positive integer")

        out_dir = str(self.output.get("directory", "")).strip()
        if not out_dir:
            errors.append("output.directory must be a non-empty path string")
        if "filename" in self.output and self.output["filename"] is not None:
            raw_fname = str(self.output["filename"])
            if raw_fname and (
                raw_fname in (".", "..")
                or any(sep in raw_fname for sep in ("/", "\\", "..", "\x00"))
                or Path(raw_fname).name != raw_fname
            ):
                errors.append(f"output.filename contains unsafe path characters: {raw_fname!r}")

        # Guard against disallowed Python-object / pickle payloads in protocol dict
        for sec_name, sec in (
            ("model", self.model),
            ("input", self.input),
            ("sampling", self.sampling),
            ("execution", self.execution),
            ("output", self.output),
        ):
            if not isinstance(sec, dict):
                errors.append(f"{sec_name} must be a JSON object")
                continue
            try:
                json.dumps(sec)
            except TypeError as exc:
                errors.append(f"{sec_name} contains non-JSON-serializable value: {exc}")
        return errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "job_id": self.job_id,
            "operation": self.operation,
            "model": dict(self.model),
            "input": dict(self.input),
            "sampling": dict(self.sampling),
            "execution": dict(self.execution),
            "output": dict(self.output),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JobSpec":
        if not isinstance(data, dict):
            raise ValueError("JobSpec payload must be a JSON object")
        return cls(
            schema_version=int(data.get("schema_version", JOB_SPEC_SCHEMA_VERSION)),
            job_id=str(data.get("job_id", "")),
            operation=str(data.get("operation", "generate")),
            model=dict(data.get("model") or {}),
            input=dict(data.get("input") or {}),
            sampling=dict(data.get("sampling") or {}),
            execution=dict(data.get("execution") or {}),
            output=dict(data.get("output") or {}),
        )

    @classmethod
    def load_json(cls, path: str | Path) -> "JobSpec":
        from .discovery import expand_spec_placeholders

        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        raw = expand_spec_placeholders(raw)
        return cls.from_dict(raw)


@dataclass
class StageArtifactManifest:
    """Strict metadata sidecar accompanying safetensors inter-stage artifacts."""

    stage: str
    artifact_file: str
    tensor_keys: list[str]
    shapes: dict[str, list[int]]
    dtypes: dict[str, str]
    model_id: str = ""
    layout: str = ""
    scale_factor: float = 1.0
    temporal_unit: str = "frames"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StageArtifactManifest":
        return cls(
            stage=str(data["stage"]),
            artifact_file=str(data["artifact_file"]),
            tensor_keys=list(data.get("tensor_keys") or []),
            shapes={str(k): [int(x) for x in v] for k, v in (data.get("shapes") or {}).items()},
            dtypes={str(k): str(v) for k, v in (data.get("dtypes") or {}).items()},
            model_id=str(data.get("model_id", "")),
            layout=str(data.get("layout", "")),
            scale_factor=float(data.get("scale_factor", 1.0)),
            temporal_unit=str(data.get("temporal_unit", "frames")),
            extra=dict(data.get("extra") or {}),
        )


@dataclass
class JobResult:
    """Final atomically committed result.json payload for a worker job."""

    job_id: str
    status: str
    exit_code: int
    outputs: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
