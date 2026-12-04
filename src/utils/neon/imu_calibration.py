"""Initial-only Neon IMU world calibration, independent of IO, tracking and GUI.

T_A_B maps points from B coordinates into A. R_nativeWorld_imu is the native
Neon quaternion orientation. The calibration estimates R_global_nativeWorld
and the initial sensor position from independent initial camera/tag poses.
Manufacturer camera/IMU extrinsics are supplied explicitly, never a head mount.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def _check_rotations(rotations: np.ndarray) -> None:
    if (rotations.shape[-2:] != (3, 3) or not np.isfinite(rotations).all()
            or not np.allclose(rotations.swapaxes(-1, -2) @ rotations, np.eye(3), atol=1e-6)
            or not np.allclose(np.linalg.det(rotations), 1.0, atol=1e-6)):
        raise ValueError("Expected finite proper rotation matrices")


def inverse_transform(matrix: np.ndarray) -> np.ndarray:
    """Invert a rigid 4x4 transform, including the rotated translation."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError("Expected a rigid homogeneous 4x4 transform")
    _check_rotations(matrix[:3, :3])
    if not np.isfinite(matrix[:3, 3]).all():
        raise ValueError("Translation must be finite")
    result = np.eye(4)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ matrix[:3, 3]
    return result


def calibrate_world(visual_rotations, native_rotations):
    """Robustly fit R_global_nativeWorld from paired initial IMU orientations.

    Returns rotation, per-observation residuals in degrees, and the inlier mask.
    These are calibration-consistency residuals, not independent accuracy.
    """
    visual = np.asarray(visual_rotations, dtype=float)
    native = np.asarray(native_rotations, dtype=float)
    if visual.ndim != 3 or visual.shape != native.shape or len(visual) < 3:
        raise ValueError("Need at least three matching (N,3,3) orientation pairs")
    _check_rotations(visual)
    _check_rotations(native)
    candidates = visual @ native.transpose(0, 2, 1)
    mean = Rotation.from_matrix(candidates).mean()
    error = np.degrees((mean.inv() * Rotation.from_matrix(candidates)).magnitude())
    mad = np.median(np.abs(error - np.median(error)))
    inliers = error <= max(1.0, float(np.median(error) + 3 * mad))
    if inliers.sum() < 3:
        raise ValueError("Need at least three consistent initial tag poses")
    mean = Rotation.from_matrix(candidates[inliers]).mean()
    error = np.degrees((mean.inv() * Rotation.from_matrix(candidates)).magnitude())
    if np.quantile(error[inliers], .9) > 3:
        raise ValueError("Initial IMU world calibration is inconsistent")
    return mean.as_matrix(), error, inliers


@dataclass(frozen=True)
class ImuWorldCalibration:
    """A recording-specific world alignment frozen after initialization."""

    rotation_global_from_native_imu_world: np.ndarray
    initial_imu_position_global_m: np.ndarray
    source_video_frames: np.ndarray
    source_timestamps_ns: np.ndarray
    residual_degrees: np.ndarray
    inliers: np.ndarray
    source_frame_limit: int

    def to_dict(self) -> dict:
        return {
            "method": "Robust SO(3) mean of initial visual-IMU/native-IMU orientation pairs",
            "rotation_global_from_native_imu_world": self.rotation_global_from_native_imu_world.tolist(),
            "initial_imu_position_global_m": self.initial_imu_position_global_m.tolist(),
            "calibration_source_video_frames": self.source_video_frames.tolist(),
            "calibration_source_timestamps_ns": self.source_timestamps_ns.tolist(),
            "calibration_inlier_source_video_frames": self.source_video_frames[self.inliers].tolist(),
            "calibration_residual_degrees": self.residual_degrees.tolist(),
            "calibration_median_residual_degrees": float(np.median(self.residual_degrees[self.inliers])),
            "initial_calibration_source_frame_limit": self.source_frame_limit,
            "table_tag_used_after_initial_calibration": False,
            "camera_imu_extrinsics": "Provided fixed manufacturer nominal transform",
            "head_attachment_used": False,
            "translation_policy": "Initial absolute sensor position only; later translation requires a position tracker",
        }

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return path


def calibrate_initial_imu(
    global_from_camera: np.ndarray,
    native_imu_rotations: np.ndarray,
    imu_from_camera: np.ndarray,
    source_video_frames: np.ndarray,
    source_timestamps_ns: np.ndarray,
    *,
    frame_limit: int = 10,
) -> ImuWorldCalibration:
    """Calibrate using only usable observations in the first frame_limit rows.

    Camera poses may contain NaN rows for missing tag observations. Later poses
    cannot influence the result, even if they are available. Native rotations
    must already be sampled at the unchanged source video timestamps.
    """
    cameras = np.asarray(global_from_camera, dtype=float)
    native = np.asarray(native_imu_rotations, dtype=float)
    frames = np.asarray(source_video_frames, dtype=np.int64)
    stamps = np.asarray(source_timestamps_ns, dtype=np.int64)
    n = len(frames)
    if (frame_limit < 3 or cameras.shape != (n, 4, 4)
            or native.shape != (n, 3, 3) or stamps.shape != (n,)
            or np.any(np.diff(frames) <= 0) or np.any(np.diff(stamps) <= 0)):
        raise ValueError("Inconsistent calibration shapes, source IDs, timestamps or window")
    selected = np.flatnonzero((np.arange(n) < frame_limit)
                              & np.isfinite(cameras).all(axis=(1, 2)))
    if len(selected) < 3:
        raise ValueError("Fewer than three usable tag poses in the initial source-frame window")
    visual_imu = cameras[selected] @ inverse_transform(imu_from_camera)
    rotation, residuals, inliers = calibrate_world(visual_imu[:, :3, :3], native[selected])
    position = np.median(visual_imu[inliers, :3, 3], axis=0)
    return ImuWorldCalibration(rotation, position, frames[selected].copy(),
                               stamps[selected].copy(), residuals, inliers, frame_limit)
