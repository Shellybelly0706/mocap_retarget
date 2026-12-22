"""Reusable optitrack c3d helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

UNIT_TO_METERS = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "mm": 0.001,
    "millimeter": 0.001,
    "millimeters": 0.001,
    "cm": 0.01,
    "centimeter": 0.01,
    "centimeters": 0.01,
}


@dataclass(frozen=True)
class C3DMotion:
    path: Path
    labels: tuple[str, ...]
    positions: np.ndarray
    valid: np.ndarray
    frame_numbers: np.ndarray
    frame_rate: float
    source_units: str


def clean_label(value: object, index: int) -> str:
    if isinstance(value, bytes):
        label = value.decode("utf-8", errors="replace")
    else:
        label = str(value)
    return label.rstrip("\x00 ").strip() or f"Point_{index + 1}"


def load_c3d(path: Path) -> C3DMotion:
    """Read native frame IDs, residual validity and metric points using ezc3d."""
    import ezc3d

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    capture = ezc3d.c3d(str(path))
    point = capture["parameters"]["POINT"]
    raw_labels = list(point["LABELS"]["value"])
    block = 2
    while f"LABELS{block}" in point:
        raw_labels.extend(point[f"LABELS{block}"]["value"])
        block += 1
    labels = tuple(clean_label(value, index) for index, value in enumerate(raw_labels))
    source_units = str(point.get("UNITS", {}).get("value", [""])[0]).strip()
    scale = UNIT_TO_METERS.get(source_units.lower())
    if scale is None:
        raise ValueError(f"Unsupported or missing C3D POINT:UNITS {source_units!r}; "
                         f"supported units: {sorted(UNIT_TO_METERS)}")
    header = capture["header"]["points"]
    frame_rate = float(header["frame_rate"])
    positions = np.asarray(capture["data"]["points"][:3], dtype=float).transpose(2, 1, 0).copy()
    residuals = np.asarray(capture["data"]["meta_points"]["residuals"])[0].T
    if not len(positions):
        raise ValueError(f"C3D has no point frames: {path}")
    if positions.shape[1] != len(labels):
        raise ValueError(f"C3D has {positions.shape[1]} point tracks but {len(labels)} labels")
    if frame_rate <= 0 or not np.isfinite(frame_rate):
        raise ValueError(f"Invalid C3D point rate: {frame_rate}")
    first, last = int(header["first_frame"]), int(header["last_frame"])
    if last - first + 1 != len(positions):
        raise ValueError("C3D header frame range differs from point data")
    valid = np.isfinite(positions).all(axis=2) & (residuals >= 0.0)
    positions *= scale
    positions[~valid] = np.nan
    return C3DMotion(path, labels, positions, valid,
                     np.arange(first, last + 1, dtype=int), frame_rate, source_units)


def print_summary(motion: C3DMotion) -> None:
    frame_count, marker_count = motion.positions.shape[:2]
    print(f"C3D: {motion.path}")
    print(
        f"Frames: {frame_count} @ {motion.frame_rate:g} Hz; "
        f"duration: {(frame_count - 1) / motion.frame_rate:.3f} s"
    )
    print(
        f"Markers: {marker_count}; source units: {motion.source_units}; viewer units: m"
    )
    print(
        f"Valid samples: {int(motion.valid.sum())}/{motion.valid.size} "
        f"({100.0 * motion.valid.mean():.1f}%)"
    )
    print("Marker labels:")
    for index, label in enumerate(motion.labels, start=1):
        print(f"  {index:02d}: {label}")
