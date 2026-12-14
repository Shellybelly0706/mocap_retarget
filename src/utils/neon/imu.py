"""Neon IMU mounting conventions, native orientations and world registration.

R_A_B maps vectors from frame B into A. IMU quaternions map the local IMU
frame into the magnetic/gravity world, whose heading differs from OptiTrack.
No timestamp correction or position integration is performed here.
"""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from utils.paths import ASSETS_DIR


def imu_reference() -> dict:
    return json.loads((ASSETS_DIR / "neon" / "imu_reference.json").read_text())


def camera_to_imu() -> tuple[np.ndarray, np.ndarray]:
    """Return manufacturer's nominal scene-camera -> IMU point transform, metres."""
    reference = imu_reference()
    return (
        Rotation.from_euler(
            "x", reference["rotation_imu_from_camera_x_degrees"], degrees=True
        ).as_matrix(),
        np.asarray(reference["translation_imu_from_camera_m"], dtype=float),
    )


def imu_pose_in_cad(
    camera_position: np.ndarray, camera_rotation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Place the top-bar IMU relative to the existing CAD optical reference."""
    rotation_i_c, translation_i_c = camera_to_imu()
    rotation_a_i = np.asarray(camera_rotation) @ rotation_i_c.T
    position_a_i = np.asarray(camera_position) - rotation_a_i @ translation_i_c
    return position_a_i, rotation_a_i


@dataclass
class SampledImu:
    rotations: np.ndarray
    source_left: np.ndarray
    source_right: np.ndarray
    fractions: np.ndarray
    gaps_s: np.ndarray
    report: dict


def _load_native_imu(recording, fields):
    recording = Path(recording)
    dtype_path = recording / "imu.dtype"
    raw_path = recording / "imu ps1.raw"
    dtype = np.dtype(ast.literal_eval(dtype_path.read_text())).newbyteorder("<")
    required = {"timestamp_ns", *fields}
    if (
        dtype.names is None
        or not required.issubset(dtype.names)
        or raw_path.stat().st_size % dtype.itemsize
    ):
        raise ValueError("Native module IMU format is incomplete or inconsistent")
    raw = np.fromfile(raw_path, dtype=dtype)
    raw_times = np.asarray(raw["timestamp_ns"], dtype=np.int64)
    if len(raw_times) < 2 or np.any(np.diff(raw_times) <= 0):
        raise ValueError("IMU timestamps must be strictly increasing")
    return raw, raw_times, dtype_path, raw_path


def sample_native_imu(
    recording: Path, timestamps_ns: np.ndarray, max_gap_s: float = 0.05
) -> SampledImu:
    """SLERP native module quaternions onto video timestamps without extrapolation."""
    raw, raw_times, dtype_path, raw_path = _load_native_imu(recording, [f"quaternion_{axis}" for axis in "wxyz"])
    quats = np.column_stack([raw[f"quaternion_{axis}"] for axis in "wxyz"]).astype(
        float
    )
    norms = np.linalg.norm(quats, axis=1)
    valid = np.isfinite(quats).all(axis=1) & (norms > 0.9) & (norms < 1.1)
    indices = np.flatnonzero(valid)
    times = raw_times[valid]
    targets = np.asarray(timestamps_ns, dtype=np.int64)
    if len(times) < 2 or len(targets) < 2 or np.any(np.diff(targets) <= 0):
        raise ValueError(
            "Need at least two valid IMU samples and increasing target times"
        )
    if targets[0] < times[0] or targets[-1] > times[-1]:
        raise ValueError("Native IMU does not cover the aligned video interval")
    right = np.searchsorted(times, targets, side="left").clip(1, len(times) - 1)
    left = right - 1
    spans = times[right] - times[left]
    fractions = (targets - times[left]) / spans
    gaps = spans / 1e9
    if np.any(gaps > max_gap_s):
        raise ValueError(
            f"IMU interpolation would bridge a gap longer than {max_gap_s}s"
        )
    epoch = int(times[0])
    rotations = Slerp(
        (times - epoch) / 1e9, Rotation.from_quat(quats[valid][:, [1, 2, 3, 0]])
    )((targets - epoch) / 1e9).as_matrix()
    report = {
        "source": "native Neon module imu ps1.raw (not extimu/phone)",
        "sources": {
            key: {
                "path": str(path.resolve()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for key, path in (("raw", raw_path), ("dtype", dtype_path))
        },
        "sample_count": len(raw),
        "invalid_quaternion_count": int((~valid).sum()),
        "observed_median_rate_hz": float(1e9 / np.median(np.diff(raw_times))),
        "quaternion_order": "WXYZ; local IMU to magnetic/gravity world",
        "sampling": "SLERP on unchanged canonical Neon video timestamps; no extrapolation",
        "clock_correction_ns": 0,
        "maximum_interpolation_gap_s": float(gaps.max()),
    }
    return SampledImu(rotations, indices[left], indices[right], fractions, gaps, report)


def sample_camera_gyro_steps(recording, timestamps_ns, max_gap_s=.05):
    """Integrate native gyro samples between video frames in the camera axes."""
    fields = [f"gyro_{axis}" for axis in "xyz"]
    raw, raw_times, _, _ = _load_native_imu(recording, fields)
    targets = np.asarray(timestamps_ns, dtype=np.int64)
    if len(targets) < 2 or np.any(np.diff(targets) <= 0):
        raise ValueError('Gyro integration needs increasing video timestamps')
    times = (raw_times - raw_times[0]) * 1e-9
    video_times = (targets - raw_times[0]) * 1e-9
    rates = np.deg2rad(np.column_stack([raw[field] for field in fields]).astype(float))
    boundary_rates = np.column_stack([np.interp(video_times, times, axis) for axis in rates.T])
    first_samples = np.searchsorted(raw_times, targets, side='right') - 1
    last_samples = np.searchsorted(raw_times, targets, side='left')
    rotation_imu_from_camera, _ = camera_to_imu()
    steps = np.full((len(targets), 3, 3), np.nan)
    for row in range(1, len(targets)):
        first, last = first_samples[row - 1], last_samples[row]
        if first < 0 or last >= len(times) or np.any(np.diff(times[first:last + 1]) > max_gap_s):
            continue
        inside = slice(first + 1, last)
        step_times = np.r_[video_times[row - 1], times[inside], video_times[row]]
        step_rates = np.vstack((boundary_rates[row - 1], rates[inside], boundary_rates[row]))
        if not np.isfinite(step_rates).all():
            continue
        increments = Rotation.from_rotvec(.5 * (step_rates[:-1] + step_rates[1:]) * np.diff(step_times)[:, None])
        delta = Rotation.identity()
        for increment in increments:
            delta = delta * increment
        steps[row] = rotation_imu_from_camera.T @ delta.as_matrix() @ rotation_imu_from_camera
    return steps
