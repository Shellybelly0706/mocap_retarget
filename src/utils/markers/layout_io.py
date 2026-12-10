"""Reusable markers layout io helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from utils.markers.layout_models import (
    MeshData,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    """Write valid JSON to a same-directory temporary file, fsync, then replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def backup_once(path: Path) -> Path | None:
    """Create a byte-for-byte backup once; never replace an earlier backup."""
    if not path.exists():
        return None
    backup = path.with_name(path.name + ".bak")
    if not backup.exists():
        shutil.copy2(path, backup)
    return backup


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Layout root must be a JSON object: {path}")
    return value


def load_npz_labels(path: Path) -> tuple[str, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"NPZ does not exist: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if "labels" not in archive:
            raise ValueError(f"NPZ has no labels field: {path}")
        labels_array = np.asarray(archive["labels"])
    if labels_array.ndim != 1:
        raise ValueError(
            f"NPZ labels must be one-dimensional, got {labels_array.shape}"
        )
    labels = tuple(str(item) for item in labels_array)
    if len(labels) != len(set(labels)):
        duplicates = sorted(
            label for label, count in Counter(labels).items() if count > 1
        )
        raise ValueError(f"NPZ labels are not unique: {duplicates}")
    if any(not label.strip() for label in labels):
        raise ValueError("NPZ contains an empty marker label")
    return labels


def load_c3d_labels(
    path: Path,
    marker_prefix: str | Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Read labels independently and normalize only explicitly selected namespaces."""
    from utils.optitrack.c3d import load_c3d

    raw_labels = load_c3d(path).labels

    marker_prefixes = marker_prefix
    if isinstance(marker_prefixes, str):
        marker_prefixes = (marker_prefixes,)
    wanted_prefixes = tuple(
        prefix.rstrip(":") + ":" for prefix in (marker_prefixes or ())
    )
    if len(wanted_prefixes) != len(set(wanted_prefixes)):
        raise ValueError(f"C3D marker prefixes must be unique: {wanted_prefixes}")

    labels = []
    source_labels: dict[str, str] = {}
    for raw_label in raw_labels:
        if isinstance(raw_label, bytes):
            label = raw_label.decode("utf-8", errors="replace")
        else:
            label = str(raw_label)
        label = label.rstrip("\x00 ").strip()
        if not label:
            continue
        matched_prefix = next(
            (prefix for prefix in wanted_prefixes if label.startswith(prefix)), None
        )
        if wanted_prefixes and matched_prefix is None:
            continue
        # Layout names omit the explicitly selected Motive asset namespace.
        original_label = label
        if matched_prefix is not None:
            label = label[len(matched_prefix) :]
        if label in source_labels:
            if source_labels[label] == original_label:
                raise ValueError(f"C3D point labels are not unique: {[original_label]}")
            # Multiple selected Motive assets may contain the same suffix
            # (for example body and hand assets both containing RWristIn).
            # Keep each normalized name once in the draft; fitting separately
            # rejects ambiguous observation identities.
            continue
        source_labels[label] = original_label
        labels.append(label)
    if not labels:
        detail = f" with prefixes {wanted_prefixes!r}" if wanted_prefixes else ""
        raise ValueError(f"C3D contains no point labels{detail}: {path}")
    return tuple(labels)


def load_smplx_mesh(path: Path) -> MeshData:
    """Read template geometry from an official SMPL-X NPZ without pickle loading."""
    if not path.is_file():
        raise FileNotFoundError(f"SMPL-X neutral model does not exist: {path}")
    if path.suffix.lower() != ".npz":
        raise ValueError("SMPL-X model must be an official .npz file")
    with np.load(path, allow_pickle=False) as archive:
        data = {"v_template": archive["v_template"], "f": archive["f"]}

    vertices = data["v_template"]
    faces = data["f"]
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"Unexpected v_template shape: {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Unexpected face array shape: {faces.shape}")
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if not np.all(np.isfinite(vertices)):
        raise ValueError("SMPL-X v_template contains non-finite values")
    if faces.size and (int(faces.min()) < 0 or int(faces.max()) >= len(vertices)):
        raise ValueError("SMPL-X faces contain out-of-range vertex IDs")
    return MeshData(vertices, faces, path.resolve(), sha256_file(path))


def load_layout_indices(marker_layout):
    """Read fitting assignments, allowing finite calibrated skin offsets."""
    with Path(marker_layout).open("r", encoding="utf-8") as handle:
        layout = json.load(handle)
    if layout.get("surface_model_type") != "smplx":
        raise ValueError("Fitting layout must use the SMPL-X surface model")
    indices = {}
    for marker_set in layout.get("markersets", []):
        distance = marker_set.get("distance_from_skin", 0.0)
        if not isinstance(distance, (int, float)) or not math.isfinite(distance):
            raise ValueError("Marker-to-skin distance must be finite")
        for label, vertex_id in marker_set.get("indices", {}).items():
            if label in indices:
                raise ValueError(f"Marker layout contains duplicate label: {label}")
            if vertex_id is not None and (
                isinstance(vertex_id, bool) or not isinstance(vertex_id, int)
            ):
                raise ValueError(f"Invalid vertex ID for marker {label!r}")
            indices[label] = vertex_id
    return indices
