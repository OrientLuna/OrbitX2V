"""Strict safetensors + JSON manifest inter-stage artifact handoff (no pickle/CUDA refs)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

from ..core.contracts import StageArtifactManifest
from .protocol import atomic_write_json


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _validate_safe_name(name: str, label: str) -> str:
    val = str(name)
    if (
        not val
        or val in (".", "..")
        or any(sep in val for sep in ("/", "\\", "..", "\x00"))
        or Path(val).name != val
    ):
        raise ValueError(f"Unsafe {label}: {val!r}")
    return val


def save_artifact_safetensors(
    out_dir: str | Path,
    stage: str,
    tensors: Mapping[str, Any],
    *,
    filename: str | None = None,
    model_id: str = "",
    layout: str = "",
    scale_factor: float = 1.0,
    temporal_unit: str = "frames",
    extra: dict[str, Any] | None = None,
) -> StageArtifactManifest:
    """Save CPU tensors to an immutable safetensors file, then commit manifest atomically."""
    import torch
    from safetensors.torch import save_file

    safe_stage = _validate_safe_name(stage, "artifact stage")
    raw_dir = Path(out_dir)
    if raw_dir.is_symlink():
        raise ValueError(f"Refusing to write artifacts into symlink directory: {raw_dir}")
    target_dir = raw_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    if filename is not None:
        _validate_safe_name(filename, "artifact filename")

    cpu_tensors: dict[str, torch.Tensor] = {}
    shapes: dict[str, list[int]] = {}
    dtypes: dict[str, str] = {}
    for k, v in tensors.items():
        if not torch.is_tensor(v):
            raise TypeError(f"Artifact entry {k!r} must be a torch.Tensor, got {type(v).__name__}")
        if v.device.type != "cpu":
            raise ValueError(f"Refusing to serialize CUDA/non-CPU tensor {k!r} ({v.device}) across worker boundary")
        t = v.detach().contiguous()
        cpu_tensors[str(k)] = t
        shapes[str(k)] = [int(x) for x in t.shape]
        dtypes[str(k)] = str(t.dtype)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{safe_stage}.", suffix=".safetensors.tmp", dir=str(target_dir))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        save_file(cpu_tensors, str(tmp), metadata={"stage": safe_stage, "model_id": model_id})
        # Windows _commit()/os.fsync() requires a writable descriptor.
        with open(tmp, "r+b") as fh:
            os.fsync(fh.fileno())
        digest = _sha256_file(tmp)
        art_name = _validate_safe_name(
            filename if filename is not None else f"{safe_stage}.{digest[:12]}.safetensors",
            "artifact filename",
        )
        dst = target_dir / art_name
        if dst.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink artifact: {dst}")
        if dst.resolve().parent != target_dir:
            raise ValueError(f"Artifact path escapes directory: {art_name!r}")
        os.replace(tmp, dst)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    meta_extra = dict(extra or {})
    meta_extra["sha256"] = digest
    manifest = StageArtifactManifest(
        stage=safe_stage,
        artifact_file=art_name,
        tensor_keys=sorted(cpu_tensors.keys()),
        shapes=shapes,
        dtypes=dtypes,
        model_id=model_id,
        layout=layout,
        scale_factor=float(scale_factor),
        temporal_unit=temporal_unit,
        extra=meta_extra,
    )
    atomic_write_json(target_dir / f"{safe_stage}.manifest.json", manifest.to_dict())
    return manifest


def load_artifact_safetensors(
    out_dir: str | Path,
    stage: str,
) -> tuple[dict[str, Any], StageArtifactManifest]:
    """Load CPU tensors and strictly verify stage, digest, keys, shapes, and dtypes."""
    from safetensors.torch import load_file

    safe_stage = _validate_safe_name(stage, "artifact stage")
    raw_dir = Path(out_dir)
    if raw_dir.is_symlink():
        raise ValueError(f"Refusing to load artifacts from symlink directory: {raw_dir}")
    base = raw_dir.resolve()
    manifest_path = base / f"{safe_stage}.manifest.json"
    if manifest_path.is_symlink():
        raise ValueError(f"Refusing to read symlink manifest: {manifest_path}")
    if manifest_path.resolve().parent != base:
        raise ValueError(f"Artifact manifest path escapes directory: {safe_stage!r}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing artifact manifest: {manifest_path}")
    manifest = StageArtifactManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
    if manifest.stage != safe_stage:
        raise ValueError(f"Artifact manifest stage mismatch: got {manifest.stage!r} expected {safe_stage!r}")
    safe_art = _validate_safe_name(manifest.artifact_file, "manifest.artifact_file")
    art_path = base / safe_art
    if art_path.is_symlink():
        raise ValueError(f"Refusing to read symlink artifact: {art_path}")
    if art_path.resolve().parent != base:
        raise ValueError(f"Artifact path escapes directory: {safe_art!r}")
    if not art_path.is_file():
        raise FileNotFoundError(f"Missing artifact safetensors: {art_path}")
    expected_sha = manifest.extra.get("sha256")
    if expected_sha:
        actual_sha = _sha256_file(art_path)
        if actual_sha != str(expected_sha):
            raise ValueError(
                f"Artifact {art_path} sha256 mismatch: got {actual_sha[:12]} expected {str(expected_sha)[:12]}"
            )
    tensors = load_file(str(art_path), device="cpu")
    expected_keys = set(manifest.tensor_keys)
    actual_keys = set(tensors.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"Artifact {art_path} key mismatch: missing={missing} extra={extra}"
        )
    for k in manifest.tensor_keys:
        if k not in manifest.shapes:
            raise ValueError(f"Artifact manifest missing shape for key {k!r}")
        if [int(x) for x in tensors[k].shape] != manifest.shapes[k]:
            raise ValueError(
                f"Artifact {art_path} key {k!r} shape mismatch: got {list(tensors[k].shape)} expected {manifest.shapes[k]}"
            )
        if k not in manifest.dtypes:
            raise ValueError(f"Artifact manifest missing dtype for key {k!r}")
        if str(tensors[k].dtype) != manifest.dtypes[k]:
            raise ValueError(
                f"Artifact {art_path} key {k!r} dtype mismatch: got {tensors[k].dtype} expected {manifest.dtypes[k]}"
            )
    return tensors, manifest
