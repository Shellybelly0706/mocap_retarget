"""Marker observations and provenance for PyTorch SMPL-X fitting (no torch import)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from preprocessing.markers.layout_io import sha256_file
from preprocessing.optitrack.c3d import load_c3d
from preprocessing.markers.layout_io import load_layout_indices
from reconstruction.smplx.models import SMPLX_TO_MUJOCO


@dataclass(frozen=True)
class MarkerObservations:
    positions: np.ndarray
    valid: np.ndarray
    labels: tuple[str, ...]
    vertex_ids: np.ndarray
    skin_offsets: np.ndarray
    marker_types: tuple[str, ...]
    all_positions: np.ndarray
    all_labels: tuple[str, ...]
    rows: np.ndarray
    frame_numbers: np.ndarray
    times: np.ndarray
    source_rate: float
    report: dict
    anatomical_constraints: dict
    head_imu: object | None = None
    head_glasses: object | None = None


def prepare_observations(
    c3d: Path,
    layout: Path,
    *,
    subject_prefix: str | None = None,
    source_up: str = "z",
    start_frame: int = 0,
    frame_count: int | None = None,
    sample_step: int = 1,
    source_rows: np.ndarray | None = None,
) -> MarkerObservations:
    """Use explicit surface assignments; retain occlusions and exact source rows.

    Frame arguments are zero-based source *row* indices, not C3D frame IDs.
    Coordinates are meters in SMPL-X's Y-up frame. No clock alignment is done.
    """
    if source_up not in {"y", "z"}:
        raise ValueError("source_up must be explicitly y or z")
    if sample_step < 1 or start_frame < 0 or (frame_count is not None and frame_count < 1):
        raise ValueError("Invalid source-row range or sampling step")
    motion = load_c3d(Path(c3d))
    if start_frame >= len(motion.positions):
        raise ValueError("start_frame is beyond the capture")
    end = len(motion.positions) if frame_count is None else min(
        len(motion.positions), start_frame + frame_count
    )
    rows = np.arange(start_frame, end, sample_step, dtype=np.int64)
    if source_rows is not None:
        rows = np.asarray(source_rows, dtype=np.int64)
        if (rows.ndim != 1 or not len(rows) or np.any(np.diff(rows) <= 0)
                or rows[0] < 0 or rows[-1] >= len(motion.positions)):
            raise ValueError('Aligned source rows must be unique, increasing and in bounds')
    assignments = load_layout_indices(layout)
    if not assignments or any(v is None or not 0 <= v < 10475 for v in assignments.values()):
        raise ValueError("Every layout marker needs an explicit SMPL-X vertex ID in [0, 10475)")
    configuration = json.loads(Path(layout).read_text())
    constraints = configuration.get("anatomical_constraints", {})
    if set(constraints).difference(assignments):
        raise ValueError("Anatomical constraints must refer to explicitly mapped markers")
    from reconstruction.smplx.head_constraints import REGIONS
    if any(rule.get("region") not in REGIONS for rule in constraints.values()):
        raise ValueError("Unsupported anatomical marker region")
    sets = configuration["markersets"]
    marker_types, offsets = {}, {}
    for group in sets:
        if group["type"] not in {"body", "finger_left", "finger_right"}:
            raise ValueError("Supported marker types are body, finger_left and finger_right")
        for label in group["indices"]:
            marker_types[label] = group["type"]
            offsets[label] = float(group.get("distance_from_skin", 0))
    prefix = subject_prefix.rstrip(":") + ":" if subject_prefix else None
    columns, lookup = [], {}
    for column, label in enumerate(motion.labels):
        if prefix and not label.startswith(prefix):
            continue
        columns.append(column)
        lookup.setdefault(label.rsplit(":", 1)[-1], []).append(column)
    labels = tuple(assignments)
    for label in labels:
        if len(lookup.get(label, [])) != 1:
            raise ValueError(f"Marker {label!r} is absent or ambiguous; check --subject-prefix and layout")
    used = [lookup[label][0] for label in labels]
    all_positions = motion.positions[rows].copy()
    if source_up == "z":
        all_positions = all_positions @ SMPLX_TO_MUJOCO
    selected = all_positions[:, used]
    valid = motion.valid[rows][:, used].copy()
    if len(labels) < 3 or not np.any(valid.sum(axis=1) >= 3):
        raise ValueError("At least three observed mapped markers are needed to initialize a fit")
    report = {
        "backend": "pytorch-smplx-vposer",
        "source_c3d": str(Path(c3d).resolve()),
        "source_sha256": sha256_file(c3d),
        "source_units": motion.source_units,
        "source_up_axis": source_up,
        "source_frame_rate": motion.frame_rate,
        "source_frame_count": len(motion.positions),
        "subject_prefix": subject_prefix,
        "marker_layout": str(Path(layout).resolve()),
        "marker_layout_sha256": sha256_file(layout),
        "anatomical_constraints": constraints,
        "assigned_markers": list(labels),
        "excluded_capture_markers": [
            motion.labels[i] for i in columns if motion.labels[i].rsplit(":", 1)[-1] not in assignments
        ],
        "marker_valid_fraction": dict(zip(labels, valid.mean(axis=0).tolist())),
        "frames_without_observed_markers": motion.frame_numbers[rows][~valid.any(axis=1)].tolist(),
        "source_sample_rows": rows.tolist(),
        "source_frame_numbers": motion.frame_numbers[rows].tolist(),
        "source_relative_time_s": ((motion.frame_numbers[rows] - motion.frame_numbers[0]) / motion.frame_rate).tolist(),
        "sample_step": sample_step,
        "output_frame_rate": motion.frame_rate / sample_step,
        "expected_fitted_frames": len(rows),
        "clock_policy": "C3D-relative source timing only; no global or IMU clock correction",
        "fit_started": False,
        "fit_completed": False,
    }
    return MarkerObservations(
        selected, valid, labels, np.asarray(list(assignments.values()), dtype=np.int64),
        np.asarray([offsets[k] for k in labels]), tuple(marker_types[k] for k in labels),
        all_positions, motion.labels, rows, motion.frame_numbers[rows],
        (motion.frame_numbers[rows] - motion.frame_numbers[0]) / motion.frame_rate,
        motion.frame_rate, report, constraints,
    )


def rigid_initialization(template: np.ndarray, observations: np.ndarray, valid: np.ndarray):
    """Kabsch alignment for each observed frame; gaps use the previous transform.

    Gap initialization is not a fabricated observation; the valid mask is retained.
    """
    from scipy.spatial.transform import Rotation

    roots, translations = [], []
    previous = None
    for target, mask in zip(observations, valid):
        if mask.sum() >= 3:
            source = template[mask]
            target = target[mask]
            a, b = source.mean(axis=0), target.mean(axis=0)
            u, _, vt = np.linalg.svd((source - a).T @ (target - b))
            rotation = vt.T @ u.T
            if np.linalg.det(rotation) < 0:
                vt[-1] *= -1
                rotation = vt.T @ u.T
            previous = (Rotation.from_matrix(rotation).as_rotvec(), b - a @ rotation.T)
        roots.append(previous)
    first = next((p for p in roots if p is not None), None)
    if first is None:
        raise ValueError("No frame has enough markers for rigid initialization")
    roots = [first if p is None else p for p in roots]
    return np.stack([p[0] for p in roots]), np.stack([p[1] for p in roots])


def error_statistics(predicted: np.ndarray, observed: np.ndarray, valid: np.ndarray) -> dict:
    errors = np.linalg.norm(predicted - observed, axis=-1)[valid] * 1000
    if not len(errors):
        return {"samples": 0, "mean_mm": None, "median_mm": None, "p95_mm": None, "max_mm": None}
    return {"samples": len(errors), "mean_mm": float(errors.mean()),
            "median_mm": float(np.median(errors)), "p95_mm": float(np.percentile(errors, 95)),
            "max_mm": float(errors.max())}


def fit_triangle_attachment(triangles: np.ndarray, target: np.ndarray, offset: float = 0):
    """Find one shared surface attachment across posed triangles and observations.

    triangles is (observed frames, candidate faces, 3 vertices, xyz). The
    constrained least-squares solution checks triangle interiors and all edges.
    Returned barycentric weights are nonnegative and sum to one.
    """
    a = triangles[:, :, 1] - triangles[:, :, 0]
    b = triangles[:, :, 2] - triangles[:, :, 0]
    normals = np.cross(a, b)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    origin = triangles[:, :, 0] + offset * normals
    rhs = target[:, None] - origin
    dot = lambda x, y: np.sum(x * y, axis=(0, 2))
    aa, ab, bb, ar, br = dot(a, a), dot(a, b), dot(b, b), dot(a, rhs), dot(b, rhs)
    determinant = aa * bb - ab * ab
    safe = np.maximum(determinant, 1e-20)
    u, v = (bb * ar - ab * br) / safe, (aa * br - ab * ar) / safe
    interior = np.stack((1 - u - v, u, v), axis=-1)
    candidates = [interior]
    t = np.clip(ar / np.maximum(aa, 1e-20), 0, 1)
    candidates.append(np.stack((1-t, t, np.zeros_like(t)), axis=-1))
    t = np.clip(br / np.maximum(bb, 1e-20), 0, 1)
    candidates.append(np.stack((1-t, np.zeros_like(t), t), axis=-1))
    edge = b - a
    t = np.clip(dot(edge, rhs-a) / np.maximum(dot(edge, edge), 1e-20), 0, 1)
    candidates.append(np.stack((np.zeros_like(t), 1-t, t), axis=-1))
    weights = np.stack(candidates)
    prediction = origin[None] + weights[:, None, :, 1:2] * a[None] + weights[:, None, :, 2:3] * b[None]
    errors = ((prediction - target[None, :, None]) ** 2).sum(axis=-1).mean(axis=1)
    feasible = (interior >= 0).all(axis=-1) & (determinant > 1e-20)
    errors[0, ~feasible] = np.inf
    choice, face = np.unravel_index(np.argmin(errors), errors.shape)
    return int(face), weights[choice, face], float(errors[choice, face])
