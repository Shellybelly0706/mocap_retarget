"""Reusable markers layout io helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping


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


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Layout root must be a JSON object: {path}")
    return value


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
