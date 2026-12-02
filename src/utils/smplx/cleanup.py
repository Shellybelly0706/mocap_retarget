"""Offline cleanup and low-pass smoothing of fitted SMPL-X motion."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from utils.markers.analysis import robust_jump_threshold, zero_phase_butterworth
from utils.smplx.kinematics import (
    axis_angle_to_matrix,
    full_pose,
    global_joint_motion,
    shaped_template_and_joints,
)
from utils.paths import REPOSITORY_ROOT


@dataclass(frozen=True)
class CleanupResult:
    poses: np.ndarray
    translations: np.ndarray
    modified_mask: np.ndarray
    interpolated_mask: np.ndarray
    hand_prior_constrained_mask: np.ndarray
    finger_imputed_mask: np.ndarray
    finger_pose_outlier_imputed_mask: np.ndarray
    lowpass_modified_mask: np.ndarray
    report: dict[str, object]


FINGER_JOINTS = {
    "LIndex": (25, 26, 27),
    "LMiddle": (28, 29, 30),
    "LPinky": (31, 32, 33),
    "LRing": (34, 35, 36),
    "LThumb": (37, 38, 39),
    "RIndex": (40, 41, 42),
    "RMiddle": (43, 44, 45),
    "RPinky": (46, 47, 48),
    "RRing": (49, 50, 51),
    "RThumb": (52, 53, 54),
}


def _constrain_hand_pca(
    poses: np.ndarray,
    prior: dict[str, np.ndarray],
    coefficient_limit: float,
) -> tuple[np.ndarray, dict[str, object]]:
    """Clamp the original MoSh++ hand PCA coordinates before SO(3) processing."""
    if coefficient_limit <= 0.0:
        raise ValueError("hand PCA coefficient limit must be positive")
    if poses.shape[1] < 55:
        raise ValueError("hand PCA constraint requires the 55-joint SMPL-X pose")
    hand = poses[:, 25:55].reshape(len(poses), 2, 45)
    constrained = np.zeros((len(poses), 30), dtype=bool)
    reports: dict[str, object] = {}

    for side_index, side in enumerate(("l", "r")):
        components = np.asarray(prior[f"components{side}"], dtype=np.float64)[:24]
        mean = np.asarray(prior[f"hands_mean{side}"], dtype=np.float64)
        if components.shape != (24, 45) or mean.shape != (45,):
            raise ValueError("unexpected SMPL-X/MANO hand-prior dimensions")
        coefficients = (hand[:, side_index] - mean) @ np.linalg.pinv(components)
        clipped = np.abs(coefficients) > coefficient_limit
        frame_mask = np.any(clipped, axis=1)
        limited = np.clip(coefficients, -coefficient_limit, coefficient_limit)
        hand[:, side_index] = mean + limited @ components
        start = side_index * 15
        constrained[frame_mask, start : start + 15] = True
        reports["left" if side == "l" else "right"] = {
            "coefficient_count": int(coefficients.size),
            "clipped_coefficient_count": int(np.count_nonzero(clipped)),
            "constrained_frame_count": int(np.count_nonzero(frame_mask)),
            "maximum_absolute_coefficient_before": float(
                np.max(np.abs(coefficients))
            ),
            "maximum_absolute_coefficient_after": float(np.max(np.abs(limited))),
        }
    poses[:, 25:55] = hand.reshape(len(poses), 30, 3)
    return constrained, reports


def _rotation_steps(matrices: np.ndarray) -> np.ndarray:
    relative = np.einsum(
        "fjba,fjbc->fjac", matrices[:-1], matrices[1:]
    )
    cosine = np.clip(
        (np.trace(relative, axis1=-2, axis2=-1) - 1.0) / 2.0,
        -1.0,
        1.0,
    )
    return np.arccos(cosine)


def _rotation_distance(first: np.ndarray, second: np.ndarray) -> float:
    relative = first.T @ second
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cosine))


def _diagnostics(
    poses: np.ndarray,
    translations: np.ndarray,
    rest_joints: np.ndarray,
    parents: np.ndarray,
    jump_floor_m: float,
    rotation_floor_degrees: float,
) -> dict[str, np.ndarray | float | int]:
    positions, _ = global_joint_motion(poses, rest_joints, parents, translations)
    matrices = axis_angle_to_matrix(poses)
    position_steps = np.linalg.norm(np.diff(positions, axis=0), axis=2)
    rotation_steps = _rotation_steps(matrices)
    position_thresholds = np.array(
        [
            robust_jump_threshold(position_steps[:, joint], jump_floor_m)
            for joint in range(position_steps.shape[1])
        ],
        dtype=np.float64,
    )
    rotation_floor = np.deg2rad(rotation_floor_degrees)
    rotation_thresholds = np.array(
        [
            robust_jump_threshold(rotation_steps[:, joint], rotation_floor)
            for joint in range(rotation_steps.shape[1])
        ],
        dtype=np.float64,
    )
    position_jumps = position_steps > position_thresholds[None, :]
    rotation_jumps = rotation_steps > rotation_thresholds[None, :]
    return {
        "positions": positions,
        "matrices": matrices,
        "position_steps": position_steps,
        "rotation_steps": rotation_steps,
        "position_thresholds": position_thresholds,
        "rotation_thresholds": rotation_thresholds,
        "position_jumps": position_jumps,
        "rotation_jumps": rotation_jumps,
    }


def _short_excursions(
    diagnostics: dict[str, np.ndarray | float | int],
    max_excursion_frames: int,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    positions = np.asarray(diagnostics["positions"])
    matrices = np.asarray(diagnostics["matrices"])
    frame_count = len(positions)
    mask = np.zeros(frame_count, dtype=bool)
    causes: list[dict[str, object]] = []

    streams = (
        (
            "joint_position",
            np.asarray(diagnostics["position_jumps"]),
            np.asarray(diagnostics["position_thresholds"]),
        ),
        (
            "local_rotation",
            np.asarray(diagnostics["rotation_jumps"]),
            np.asarray(diagnostics["rotation_thresholds"]),
        ),
    )
    for kind, jumps, thresholds in streams:
        for joint in range(jumps.shape[1]):
            edges = np.flatnonzero(jumps[:, joint])
            for left, right in zip(edges[:-1], edges[1:], strict=False):
                left, right = int(left), int(right)
                excursion_frames = right - left
                if not 1 <= excursion_frames <= max_excursion_frames:
                    continue
                if kind == "joint_position":
                    bridge = float(
                        np.linalg.norm(positions[right + 1, joint] - positions[left, joint])
                    )
                else:
                    bridge = _rotation_distance(
                        matrices[left, joint], matrices[right + 1, joint]
                    )
                if bridge > thresholds[joint]:
                    continue
                start, stop = left + 1, right + 1
                mask[start:stop] = True
                causes.append(
                    {
                        "kind": kind,
                        "joint_index": joint,
                        "start_frame_index": start,
                        "stop_frame_index_exclusive": stop,
                        "excursion_frames": excursion_frames,
                        "endpoint_distance": bridge,
                        "threshold": float(thresholds[joint]),
                    }
                )
    return mask, causes


def _true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False])).astype(
        np.int8
    )
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), stops.tolist(), strict=True))


def _interpolate_runs(
    poses: np.ndarray, translations: np.ndarray, mask: np.ndarray
) -> None:
    matrices = axis_angle_to_matrix(poses)
    for start, stop in _true_runs(mask):
        if start == 0 or stop >= len(poses):
            continue
        count = stop - start
        alpha = np.arange(1, count + 1, dtype=np.float64) / (count + 1)
        translations[start:stop] = (
            (1.0 - alpha[:, None]) * translations[start - 1]
            + alpha[:, None] * translations[stop]
        )

        first = Rotation.from_matrix(matrices[start - 1])
        last = Rotation.from_matrix(matrices[stop])
        relative = (first.inv() * last).as_rotvec()
        for frame, fraction in zip(range(start, stop), alpha, strict=True):
            poses[frame] = (
                first * Rotation.from_rotvec(fraction * relative)
            ).as_rotvec()


def _rotation_interpolation(
    first: np.ndarray, last: np.ndarray, fractions: np.ndarray
) -> np.ndarray:
    """Interpolate matching arrays of local rotations on SO(3)."""
    first_rotation = Rotation.from_rotvec(first)
    relative = (first_rotation.inv() * Rotation.from_rotvec(last)).as_rotvec()
    return np.stack(
        [
            (first_rotation * Rotation.from_rotvec(fraction * relative)).as_rotvec()
            for fraction in fractions
        ]
    )


def _repair_unreliable_fingers(
    poses: np.ndarray,
    reliability: dict[str, np.ndarray],
    neutral_hand_pose: np.ndarray,
    *,
    sample_rate_hz: float,
    short_gap_seconds: float,
    neutral_blend_seconds: float,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Replace unsupported finger poses while retaining an explicit mask."""
    if poses.shape[1] < 55:
        raise ValueError("finger repair requires the 55-joint SMPL-X full pose")
    neutral = np.asarray(neutral_hand_pose, dtype=np.float64)
    if neutral.shape != (30, 3):
        raise ValueError("neutral_hand_pose must have shape (30, 3)")
    if short_gap_seconds < 0.0 or neutral_blend_seconds <= 0.0:
        raise ValueError("finger gap durations must be non-negative and positive")

    short_limit = int(round(short_gap_seconds * sample_rate_hz))
    blend_limit = max(1, int(round(neutral_blend_seconds * sample_rate_hz)))
    imputed = np.zeros((len(poses), 30), dtype=bool)
    reports: list[dict[str, object]] = []

    for finger, joints_tuple in FINGER_JOINTS.items():
        if finger not in reliability:
            raise ValueError(f"missing marker reliability for {finger}")
        reliable = np.asarray(reliability[finger], dtype=bool)
        if reliable.shape != (len(poses),):
            raise ValueError(f"{finger} reliability has the wrong frame count")
        joints = np.asarray(joints_tuple, dtype=np.int64)
        hand_joints = joints - 25
        target = neutral[hand_joints]
        runs: list[dict[str, object]] = []

        for start, stop in _true_runs(~reliable):
            count = stop - start
            left = poses[start - 1, joints].copy() if start > 0 else target
            right = poses[stop, joints].copy() if stop < len(poses) else target
            kind = "short_slerp" if count <= short_limit else "long_neutral"

            if kind == "short_slerp":
                fractions = np.arange(1, count + 1, dtype=np.float64) / (count + 1)
                poses[start:stop, joints] = _rotation_interpolation(
                    left, right, fractions
                )
            else:
                poses[start:stop, joints] = target
                # Limit each side to half the gap so both transitions reach the
                # neutral hand without overlapping.
                blend = min(blend_limit, max(1, count // 2))
                if start > 0:
                    fractions = np.arange(1, blend + 1, dtype=np.float64) / blend
                    poses[start : start + blend, joints] = _rotation_interpolation(
                        left, target, fractions
                    )
                if stop < len(poses):
                    fractions = np.arange(1, blend + 1, dtype=np.float64) / (
                        blend + 1
                    )
                    poses[stop - blend : stop, joints] = _rotation_interpolation(
                        target, right, fractions
                    )

            imputed[start:stop, hand_joints] = True
            runs.append(
                {
                    "start_frame_index": start,
                    "stop_frame_index_exclusive": stop,
                    "frame_count": count,
                    "method": kind,
                }
            )

        reports.append(
            {
                "finger": finger,
                "joint_indices": joints.tolist(),
                "unreliable_frame_count": int(np.count_nonzero(~reliable)),
                "runs": runs,
            }
        )
    return imputed, reports


def _filtered_finger_pose_outliers(
    poses: np.ndarray,
    *,
    threshold_degrees: float,
    padding_frames: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, object]]:
    """Find residual bursts after low-pass filtering, independently per finger."""
    if threshold_degrees <= 0.0 or padding_frames < 0:
        raise ValueError("pose-outlier threshold must be positive and padding nonnegative")
    matrices = axis_angle_to_matrix(poses)
    steps = np.rad2deg(_rotation_steps(matrices))
    reliability: dict[str, np.ndarray] = {}
    mask = np.zeros((len(poses), 30), dtype=bool)
    reports: dict[str, object] = {}
    kernel = np.ones(2 * padding_frames + 1, dtype=np.int64)

    for finger, joints_tuple in FINGER_JOINTS.items():
        joints = np.asarray(joints_tuple, dtype=np.int64)
        edges = np.flatnonzero(np.any(steps[:, joints] > threshold_degrees, axis=1))
        frames = np.zeros(len(poses), dtype=bool)
        frames[edges] = True
        frames[edges + 1] = True
        if padding_frames:
            frames = np.convolve(frames.astype(np.int64), kernel, mode="same") > 0
        reliability[finger] = ~frames
        mask[:, joints - 25] = frames[:, None]
        reports[finger] = {
            "transition_indices": edges.tolist(),
            "padded_frame_count": int(np.count_nonzero(frames)),
        }
    return reliability, mask, {
        "threshold_degrees_per_frame": threshold_degrees,
        "padding_frames_each_side": padding_frames,
        "fingers": reports,
    }


def _zero_phase_lowpass(
    poses: np.ndarray,
    translations: np.ndarray,
    *,
    sample_rate_hz: float,
    cutoff_hz: float,
    hand_cutoff_hz: float | None,
    order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter translations and continuous unit quaternions along time."""
    frame_count, joint_count, _ = poses.shape
    quaternions = Rotation.from_rotvec(poses.reshape(-1, 3)).as_quat().reshape(
        frame_count, joint_count, 4
    )
    # q and -q encode the same rotation. Keep every joint on one continuous
    # quaternion branch before filtering its components.
    for frame in range(1, frame_count):
        flip = np.sum(quaternions[frame - 1] * quaternions[frame], axis=1) < 0.0
        quaternions[frame, flip] *= -1.0

    filtered_quaternions = zero_phase_butterworth(
        quaternions,
        sample_rate_hz=sample_rate_hz,
        cutoff_hz=cutoff_hz,
        order=order,
        axis=0,
    )
    # SMPL-X full-pose ordering is root, 21 body joints, jaw, two eyes, then
    # 15 joints for each hand. A lower hand-only cutoff suppresses fitted
    # finger jitter without dulling the wrist, torso, or head motion.
    if hand_cutoff_hz is not None:
        if joint_count < 55:
            raise ValueError(
                "hand-specific filtering requires the 55-joint SMPL-X full pose"
            )
        filtered_quaternions[:, 25:55] = zero_phase_butterworth(
            quaternions[:, 25:55],
            sample_rate_hz=sample_rate_hz,
            cutoff_hz=hand_cutoff_hz,
            order=order,
            axis=0,
        )
    norms = np.linalg.norm(filtered_quaternions, axis=2, keepdims=True)
    if np.any(norms <= np.finfo(np.float64).eps):
        raise ValueError("low-pass filtering produced a zero-length quaternion")
    filtered_quaternions /= norms
    filtered_poses = Rotation.from_quat(
        filtered_quaternions.reshape(-1, 4)
    ).as_rotvec().reshape(frame_count, joint_count, 3)
    filtered_translations = zero_phase_butterworth(
        translations,
        sample_rate_hz=sample_rate_hz,
        cutoff_hz=cutoff_hz,
        order=order,
        axis=0,
    )
    return filtered_poses, filtered_translations


def _lowpass_effect(
    before: dict[str, np.ndarray | float | int],
    after: dict[str, np.ndarray | float | int],
) -> dict[str, float]:
    position_error = np.linalg.norm(
        np.asarray(after["positions"]) - np.asarray(before["positions"]), axis=2
    )
    before_matrices = np.asarray(before["matrices"])
    after_matrices = np.asarray(after["matrices"])
    relative = np.einsum("fjba,fjbc->fjac", before_matrices, after_matrices)
    rotation_error = np.arccos(
        np.clip(
            (np.trace(relative, axis1=-2, axis2=-1) - 1.0) / 2.0,
            -1.0,
            1.0,
        )
    )
    return {
        "joint_position_rms_m": float(np.sqrt(np.mean(position_error**2))),
        "joint_position_p95_m": float(np.percentile(position_error, 95)),
        "joint_position_maximum_m": float(np.max(position_error)),
        "local_rotation_rms_degrees": float(
            np.rad2deg(np.sqrt(np.mean(rotation_error**2)))
        ),
        "local_rotation_p95_degrees": float(
            np.rad2deg(np.percentile(rotation_error, 95))
        ),
        "local_rotation_maximum_degrees": float(
            np.rad2deg(np.max(rotation_error))
        ),
    }


def _hand_motion_summary(
    diagnostics: dict[str, np.ndarray | float | int],
    sample_rate_hz: float,
) -> dict[str, float]:
    """Summarize local finger speed and acceleration for joints 25--54."""
    rotation_steps = np.asarray(diagnostics["rotation_steps"])[:, 25:55]
    angular_speed = np.rad2deg(rotation_steps) * sample_rate_hz
    angular_acceleration = np.abs(np.diff(angular_speed, axis=0)) * sample_rate_hz
    return {
        "angular_step_p95_degrees": float(
            np.rad2deg(np.percentile(rotation_steps, 95))
        ),
        "angular_step_maximum_degrees": float(
            np.rad2deg(np.max(rotation_steps))
        ),
        "angular_speed_p95_degrees_per_second": float(
            np.percentile(angular_speed, 95)
        ),
        "angular_acceleration_p95_degrees_per_second_squared": float(
            np.percentile(angular_acceleration, 95)
        ),
        "angular_acceleration_maximum_degrees_per_second_squared": float(
            np.max(angular_acceleration)
        ),
    }


def _summary(diagnostics: dict[str, np.ndarray | float | int]) -> dict[str, object]:
    position_steps = np.asarray(diagnostics["position_steps"])
    rotation_steps = np.asarray(diagnostics["rotation_steps"])
    return {
        "position_jump_entries": int(
            np.count_nonzero(diagnostics["position_jumps"])
        ),
        "rotation_jump_entries": int(
            np.count_nonzero(diagnostics["rotation_jumps"])
        ),
        "transitions_with_any_position_jump": int(
            np.count_nonzero(np.any(diagnostics["position_jumps"], axis=1))
        ),
        "transitions_with_any_rotation_jump": int(
            np.count_nonzero(np.any(diagnostics["rotation_jumps"], axis=1))
        ),
        "maximum_joint_step_m": float(np.max(position_steps)),
        "maximum_local_rotation_step_degrees": float(
            np.rad2deg(np.max(rotation_steps))
        ),
    }


def clean_motion_arrays(
    poses: np.ndarray,
    translations: np.ndarray,
    rest_joints: np.ndarray,
    parents: np.ndarray,
    *,
    jump_floor_m: float = 0.05,
    rotation_floor_degrees: float = 45.0,
    max_excursion_frames: int = 5,
    max_passes: int = 3,
    sample_rate_hz: float | None = None,
    lowpass_cutoff_hz: float | None = None,
    hand_lowpass_cutoff_hz: float | None = None,
    lowpass_order: int = 4,
    finger_reliability: dict[str, np.ndarray] | None = None,
    neutral_hand_pose: np.ndarray | None = None,
    finger_short_gap_seconds: float = 0.25,
    finger_neutral_blend_seconds: float = 0.15,
    finger_reliability_report: dict[str, object] | None = None,
    finger_pose_outlier_threshold_degrees: float | None = None,
    finger_pose_outlier_padding_seconds: float = 0.05,
    hand_pose_prior: dict[str, np.ndarray] | None = None,
    hand_prior_coefficient_limit: float | None = None,
) -> CleanupResult:
    """Repair short excursions and optionally low-pass the fitted motion.

    The adjacent-step threshold is the same median-plus-ten-MAD rule used by
    ``utils.markers.analysis``. Position evidence is measured on reconstructed
    SMPL-X joints, while interpolation is performed on translations and local
    rotations so the articulated model remains valid.
    """
    cleaned_poses = np.asarray(poses, dtype=np.float64).copy()
    cleaned_translations = np.asarray(translations, dtype=np.float64).copy()
    if cleaned_poses.ndim != 3 or cleaned_poses.shape[2] != 3:
        raise ValueError("poses must have shape (frames, joints, 3)")
    if cleaned_translations.shape != (len(cleaned_poses), 3):
        raise ValueError("translations must have shape (frames, 3)")
    if max_excursion_frames < 1 or max_passes < 1:
        raise ValueError("cleanup limits must be positive")
    if lowpass_cutoff_hz is not None and sample_rate_hz is None:
        raise ValueError("sample_rate_hz is required when low-pass filtering")
    if hand_lowpass_cutoff_hz is not None and lowpass_cutoff_hz is None:
        raise ValueError("hand filtering requires the general low-pass filter")
    if finger_reliability is not None and sample_rate_hz is None:
        raise ValueError("sample_rate_hz is required for marker-aware finger repair")
    if (finger_reliability is None) != (neutral_hand_pose is None):
        raise ValueError(
            "finger_reliability and neutral_hand_pose must be provided together"
        )
    if finger_pose_outlier_threshold_degrees is not None and (
        lowpass_cutoff_hz is None or neutral_hand_pose is None
    ):
        raise ValueError(
            "filtered finger pose-outlier repair requires low-pass filtering "
            "and neutral_hand_pose"
        )
    if (hand_pose_prior is None) != (hand_prior_coefficient_limit is None):
        raise ValueError(
            "hand_pose_prior and hand_prior_coefficient_limit must be provided together"
        )

    source_before = _diagnostics(
        cleaned_poses,
        cleaned_translations,
        rest_joints,
        parents,
        jump_floor_m,
        rotation_floor_degrees,
    )
    hand_prior_constrained = np.zeros((len(cleaned_poses), 30), dtype=bool)
    hand_prior_report = None
    if hand_pose_prior is not None:
        hand_prior_constrained, hand_prior_report = _constrain_hand_pca(
            cleaned_poses,
            hand_pose_prior,
            float(hand_prior_coefficient_limit),
        )
    before = _diagnostics(
        cleaned_poses,
        cleaned_translations,
        rest_joints,
        parents,
        jump_floor_m,
        rotation_floor_degrees,
    )
    interpolated = np.zeros(len(cleaned_poses), dtype=bool)
    pass_reports: list[dict[str, object]] = []
    current = before
    for pass_index in range(max_passes):
        mask, causes = _short_excursions(current, max_excursion_frames)
        if not np.any(mask):
            break
        _interpolate_runs(cleaned_poses, cleaned_translations, mask)
        interpolated |= mask
        pass_reports.append(
            {
                "pass": pass_index + 1,
                "modified_frame_indices": np.flatnonzero(mask).tolist(),
                "causes": causes,
            }
        )
        current = _diagnostics(
            cleaned_poses,
            cleaned_translations,
            rest_joints,
            parents,
            jump_floor_m,
            rotation_floor_degrees,
        )

    after_interpolation = current
    finger_imputed = np.zeros((len(cleaned_poses), 30), dtype=bool)
    finger_gap_reports: list[dict[str, object]] = []
    if finger_reliability is not None:
        finger_imputed, finger_gap_reports = _repair_unreliable_fingers(
            cleaned_poses,
            finger_reliability,
            np.asarray(neutral_hand_pose),
            sample_rate_hz=float(sample_rate_hz),
            short_gap_seconds=finger_short_gap_seconds,
            neutral_blend_seconds=finger_neutral_blend_seconds,
        )
        current = _diagnostics(
            cleaned_poses,
            cleaned_translations,
            rest_joints,
            parents,
            jump_floor_m,
            rotation_floor_degrees,
        )
    after_finger_repair = current
    lowpass_modified = np.zeros(len(cleaned_poses), dtype=bool)
    lowpass_effect = None
    if lowpass_cutoff_hz is not None:
        filtered_poses, filtered_translations = _zero_phase_lowpass(
            cleaned_poses,
            cleaned_translations,
            sample_rate_hz=float(sample_rate_hz),
            cutoff_hz=lowpass_cutoff_hz,
            hand_cutoff_hz=hand_lowpass_cutoff_hz,
            order=lowpass_order,
        )
        pose_change = _rotation_steps(
            np.stack(
                (
                    axis_angle_to_matrix(cleaned_poses),
                    axis_angle_to_matrix(filtered_poses),
                ),
                axis=1,
            ).reshape(len(cleaned_poses) * 2, cleaned_poses.shape[1], 3, 3)
        )[::2]
        translation_change = np.linalg.norm(
            filtered_translations - cleaned_translations, axis=1
        )
        lowpass_modified = (translation_change > 1e-12) | np.any(
            pose_change > 1e-12, axis=1
        )
        cleaned_poses = filtered_poses
        cleaned_translations = filtered_translations
        current = _diagnostics(
            cleaned_poses,
            cleaned_translations,
            rest_joints,
            parents,
            jump_floor_m,
            rotation_floor_degrees,
        )
        lowpass_effect = _lowpass_effect(after_finger_repair, current)

    after_first_lowpass = current
    pose_outlier_imputed = np.zeros((len(cleaned_poses), 30), dtype=bool)
    pose_outlier_report = None
    pose_outlier_cleanup_effect = None
    if finger_pose_outlier_threshold_degrees is not None:
        padding_frames = int(
            round(finger_pose_outlier_padding_seconds * float(sample_rate_hz))
        )
        outlier_reliability, detected_mask, pose_outlier_report = (
            _filtered_finger_pose_outliers(
                cleaned_poses,
                threshold_degrees=finger_pose_outlier_threshold_degrees,
                padding_frames=padding_frames,
            )
        )
        if np.any(detected_mask):
            pose_outlier_imputed, _ = _repair_unreliable_fingers(
                cleaned_poses,
                outlier_reliability,
                np.asarray(neutral_hand_pose),
                sample_rate_hz=float(sample_rate_hz),
                short_gap_seconds=finger_short_gap_seconds,
                neutral_blend_seconds=finger_neutral_blend_seconds,
            )
            refiltered_poses, _ = _zero_phase_lowpass(
                cleaned_poses,
                cleaned_translations,
                sample_rate_hz=float(sample_rate_hz),
                cutoff_hz=lowpass_cutoff_hz,
                hand_cutoff_hz=hand_lowpass_cutoff_hz,
                order=lowpass_order,
            )
            # The body and translation already have their final 10 Hz result.
            # Only the repaired 30 hand joints receive the second 6 Hz pass.
            cleaned_poses[:, 25:55] = refiltered_poses[:, 25:55]
            current = _diagnostics(
                cleaned_poses,
                cleaned_translations,
                rest_joints,
                parents,
                jump_floor_m,
                rotation_floor_degrees,
            )
            pose_outlier_cleanup_effect = _lowpass_effect(
                after_first_lowpass, current
            )

    finger_imputed_frames = np.any(finger_imputed, axis=1)
    pose_outlier_frames = np.any(pose_outlier_imputed, axis=1)
    hand_prior_frames = np.any(hand_prior_constrained, axis=1)
    modified = (
        hand_prior_frames
        | interpolated
        | finger_imputed_frames
        | pose_outlier_frames
        | lowpass_modified
    )
    method = (
        "robust per-joint adjacent-step threshold from utils.markers.analysis; "
        "short returning excursions interpolated with linear translation and "
        "SO(3) SLERP"
    )
    if hand_pose_prior is not None:
        method = (
            "original MoSh++ hand poses projected in their 24-component MANO PCA "
            "coordinates and coefficients limited before temporal processing; "
        ) + method
    if finger_reliability is not None:
        method += (
            "; finger poses without reliable mapped-marker observations replaced "
            "by SO(3) interpolation for short gaps or a documented transition to "
            "the SMPL-X hand mean for long gaps"
        )
    if lowpass_cutoff_hz is not None:
        method += (
            "; translations and sign-continuous normalized quaternions filtered "
            "with an offline zero-phase Butterworth low-pass"
        )
    if finger_pose_outlier_threshold_degrees is not None:
        method += (
            "; residual filtered finger-pose bursts above the configured local "
            "rotation step were padded, SO(3)-interpolated, and hand-filtered again"
        )

    report: dict[str, object] = {
        "schema_version": 5,
        "method": method,
        "parameters": {
            "jump_floor_m": jump_floor_m,
            "rotation_floor_degrees": rotation_floor_degrees,
            "max_excursion_frames": max_excursion_frames,
            "max_passes": max_passes,
            "sample_rate_hz": sample_rate_hz,
            "lowpass_cutoff_hz": lowpass_cutoff_hz,
            "hand_lowpass_cutoff_hz": hand_lowpass_cutoff_hz,
            "lowpass_order": lowpass_order,
            "finger_short_gap_seconds": finger_short_gap_seconds,
            "finger_neutral_blend_seconds": finger_neutral_blend_seconds,
            "finger_pose_outlier_threshold_degrees": (
                finger_pose_outlier_threshold_degrees
            ),
            "finger_pose_outlier_padding_seconds": (
                finger_pose_outlier_padding_seconds
            ),
            "hand_prior_coefficient_limit": hand_prior_coefficient_limit,
        },
        "modified_frame_count": int(np.count_nonzero(modified)),
        "modified_frame_indices": np.flatnonzero(modified).tolist(),
        "interpolated_frame_count": int(np.count_nonzero(interpolated)),
        "interpolated_frame_indices": np.flatnonzero(interpolated).tolist(),
        "hand_prior_constrained_frame_count": int(
            np.count_nonzero(hand_prior_frames)
        ),
        "hand_prior_constrained_joint_frame_count": int(
            np.count_nonzero(hand_prior_constrained)
        ),
        "finger_imputed_frame_count": int(
            np.count_nonzero(finger_imputed_frames)
        ),
        "finger_imputed_frame_indices": np.flatnonzero(
            finger_imputed_frames
        ).tolist(),
        "finger_imputed_joint_frame_count": int(np.count_nonzero(finger_imputed)),
        "finger_pose_outlier_imputed_frame_count": int(
            np.count_nonzero(pose_outlier_frames)
        ),
        "finger_pose_outlier_imputed_joint_frame_count": int(
            np.count_nonzero(pose_outlier_imputed)
        ),
        "lowpass_modified_frame_count": int(np.count_nonzero(lowpass_modified)),
        "before": _summary(source_before),
        "after_hand_prior_constraint": _summary(before),
        "after_short_excursion_interpolation": _summary(after_interpolation),
        "after_marker_aware_finger_repair": _summary(after_finger_repair),
        "after_first_lowpass": _summary(after_first_lowpass),
        "after": _summary(current),
        "lowpass_effect": lowpass_effect,
        "pose_outlier_cleanup_effect": pose_outlier_cleanup_effect,
        "hand_motion_before": (
            _hand_motion_summary(after_finger_repair, float(sample_rate_hz))
            if hand_lowpass_cutoff_hz is not None
            else None
        ),
        "hand_motion_after": (
            _hand_motion_summary(current, float(sample_rate_hz))
            if hand_lowpass_cutoff_hz is not None
            else None
        ),
        "finger_reliability": finger_reliability_report,
        "finger_gap_repairs": finger_gap_reports,
        "finger_pose_outliers": pose_outlier_report,
        "hand_prior_constraint": hand_prior_report,
        "passes": pass_reports,
    }
    return CleanupResult(
        cleaned_poses,
        cleaned_translations,
        modified,
        interpolated,
        hand_prior_constrained,
        finger_imputed,
        pose_outlier_imputed,
        lowpass_modified,
        report,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reported_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPOSITORY_ROOT))
    except ValueError:
        return str(path)


def _finger_marker_map(layout_path: Path) -> dict[str, tuple[str, ...]]:
    """Map SMPL-X fingers to raw labels using layout provenance metadata."""
    document = json.loads(Path(layout_path).read_text())
    semantic_map = document.get("layout_metadata", {}).get("semantic_label_map", {})
    if not semantic_map:
        semantic_map = {
            raw: details["semantic_label"]
            for raw, details in document.get("marker_sources", {}).items()
            if "semantic_label" in details
        }
    semantic_to_raw = {str(semantic): str(raw) for raw, semantic in semantic_map.items()}
    mapping: dict[str, tuple[str, ...]] = {}
    for finger in FINGER_JOINTS:
        if finger not in semantic_to_raw:
            raise ValueError(f"marker layout has no semantic marker for {finger}")
        labels = [semantic_to_raw[finger]]
        thumb_root = f"{finger[0]}ThumbRoot" if finger.endswith("Thumb") else None
        if thumb_root in semantic_to_raw:
            labels.append(semantic_to_raw[thumb_root])
        mapping[finger] = tuple(labels)
    return mapping


def _finger_marker_reliability(
    archive: np.lib.npyio.NpzFile,
    marker_map: dict[str, tuple[str, ...]],
    jump_floor_m: float,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Use marker presence and robust marker jumps as pose confidence."""
    labels = [str(label) for label in np.asarray(archive["labels"])]
    label_index = {label: index for index, label in enumerate(labels)}
    markers = np.asarray(archive["markers"], dtype=np.float64)
    observed = [set(map(str, row)) for row in archive["labels_obs"]]
    frame_count = len(markers)
    reliability: dict[str, np.ndarray] = {}
    finger_reports: dict[str, object] = {}

    for finger, marker_labels in marker_map.items():
        for label in marker_labels:
            if label not in label_index:
                raise ValueError(f"fitted result does not contain marker {label}")
        visible = np.array(
            [all(label in row for label in marker_labels) for row in observed],
            dtype=bool,
        )
        reliable = visible.copy()
        marker_reports: dict[str, object] = {}
        jump_invalid = np.zeros(frame_count, dtype=bool)
        for label in marker_labels:
            index = label_index[label]
            label_visible = np.array([label in row for row in observed], dtype=bool)
            steps = np.linalg.norm(np.diff(markers[:, index], axis=0), axis=1)
            steps[~(label_visible[:-1] & label_visible[1:])] = np.nan
            threshold = robust_jump_threshold(steps, jump_floor_m)
            jump_edges = np.flatnonzero(steps > threshold)
            jump_invalid[jump_edges] = True
            jump_invalid[jump_edges + 1] = True
            marker_reports[label] = {
                "missing_frame_count": int(np.count_nonzero(~label_visible)),
                "missing_rate": float(np.mean(~label_visible)),
                "jump_threshold_m": float(threshold),
                "jump_transition_indices": jump_edges.tolist(),
            }
        reliable &= ~jump_invalid
        reliability[finger] = reliable
        finger_reports[finger] = {
            "marker_labels": list(marker_labels),
            "missing_or_incomplete_frame_count": int(np.count_nonzero(~visible)),
            "jump_invalid_frame_count": int(np.count_nonzero(jump_invalid)),
            "reliable_frame_count": int(np.count_nonzero(reliable)),
            "markers": marker_reports,
        }
    return reliability, {
        "marker_jump_floor_m": jump_floor_m,
        "fingers": finger_reports,
    }


def _hand_prior_data(model_path: Path) -> tuple[dict[str, np.ndarray], Path]:
    prior_path = model_path.parent / "moshpp_support" / "pose_hand_prior.npz"
    if not prior_path.is_file():
        raise FileNotFoundError(f"SMPL-X hand prior does not exist: {prior_path}")
    with np.load(prior_path, allow_pickle=False) as prior:
        data = {
            name: np.asarray(prior[name], dtype=np.float64)
            for name in ("componentsl", "componentsr", "hands_meanl", "hands_meanr")
        }
    return data, prior_path


def _neutral_hand_pose(model_path: Path) -> tuple[np.ndarray, Path]:
    prior, prior_path = _hand_prior_data(model_path)
    neutral = np.concatenate((prior["hands_meanl"], prior["hands_meanr"]))
    return neutral.reshape(30, 3), prior_path


def clean_stageii(
    source: Path,
    model_path: Path,
    output_directory: Path,
    *,
    marker_layout_path: Path | None = None,
    repair_finger_gaps: bool = True,
    finger_marker_jump_floor_m: float = 0.03,
    **settings: object,
) -> tuple[Path, Path]:
    """Write a cleaned Stage-II NPZ and a provenance/quality report."""
    source, model_path = Path(source), Path(model_path)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    with np.load(source, allow_pickle=True) as archive, np.load(
        model_path, allow_pickle=False
    ) as model:
        arrays = {name: archive[name] for name in archive.files}
        poses = full_pose(archive)
        translations = np.asarray(archive["trans"], dtype=np.float64)
        _, rest_joints = shaped_template_and_joints(archive, model)
        parents = np.asarray(model["kintree_table"][0], dtype=np.int64).copy()
        parents[0] = -1
        frame_rate_hz = float(
            np.asarray(
                archive[
                    "source_frame_rate"
                    if "source_frame_rate" in archive.files
                    else "mocap_frame_rate"
                ]
            )
        )
        settings.setdefault("sample_rate_hz", frame_rate_hz)
        settings.setdefault("lowpass_cutoff_hz", 10.0)
        settings.setdefault("hand_lowpass_cutoff_hz", 6.0)
        settings.setdefault("finger_pose_outlier_threshold_degrees", 12.0)
        settings.setdefault("finger_pose_outlier_padding_seconds", 0.05)
        hand_prior_path = None
        resolved_layout_path = None
        if repair_finger_gaps:
            if marker_layout_path is None:
                marker_meta = np.asarray(archive["marker_meta"], dtype=object).item()
                marker_layout_path = Path(marker_meta["marker_layout_fname"])
            resolved_layout_path = Path(marker_layout_path)
            marker_map = _finger_marker_map(resolved_layout_path)
            reliability, reliability_report = _finger_marker_reliability(
                archive, marker_map, finger_marker_jump_floor_m
            )
            hand_prior, hand_prior_path = _hand_prior_data(model_path)
            neutral_hand = np.concatenate(
                (hand_prior["hands_meanl"], hand_prior["hands_meanr"])
            ).reshape(30, 3)
            settings.setdefault("finger_reliability", reliability)
            settings.setdefault("neutral_hand_pose", neutral_hand)
            settings.setdefault("finger_reliability_report", reliability_report)
            settings.setdefault("hand_pose_prior", hand_prior)
            settings.setdefault("hand_prior_coefficient_limit", 3.5)
        result = clean_motion_arrays(
            poses, translations, rest_joints, parents, **settings
        )
        source_frames = np.asarray(archive["source_frame_numbers"], dtype=np.int64)

    flat = result.poses.reshape(len(result.poses), -1)
    arrays["trans"] = result.translations
    arrays["poses"] = flat
    arrays["root_orient"] = flat[:, :3]
    arrays["pose_body"] = flat[:, 3:66]
    arrays["pose_jaw"] = flat[:, 66:69]
    arrays["pose_eye"] = flat[:, 69:75]
    arrays["pose_hand"] = flat[:, 75:165]
    arrays["cleaning_modified_frame_mask"] = result.modified_mask
    arrays["cleaning_interpolated_frame_mask"] = result.interpolated_mask
    arrays["cleaning_hand_prior_constrained_joint_mask"] = (
        result.hand_prior_constrained_mask
    )
    arrays["cleaning_finger_imputed_joint_mask"] = result.finger_imputed_mask
    arrays["cleaning_finger_pose_outlier_imputed_joint_mask"] = (
        result.finger_pose_outlier_imputed_mask
    )
    arrays["cleaning_lowpass_modified_frame_mask"] = result.lowpass_modified_mask
    arrays["cleaning_method"] = np.asarray(result.report["method"])
    removed_keys = []
    if "markers_sim" in arrays:
        del arrays["markers_sim"]
        removed_keys.append("markers_sim")

    cutoff = result.report["parameters"]["lowpass_cutoff_hz"]
    hand_cutoff = result.report["parameters"]["hand_lowpass_cutoff_hz"]
    suffix = ""
    if cutoff is not None:
        suffix = "_" + format(float(cutoff), "g").replace(".", "p") + "hz"
    if hand_cutoff is not None:
        suffix += (
            "_hands"
            + format(float(hand_cutoff), "g").replace(".", "p")
            + "hz"
        )
    if np.any(result.finger_imputed_mask):
        suffix += "_markeraware"
    pose_threshold = result.report["parameters"][
        "finger_pose_outlier_threshold_degrees"
    ]
    if np.any(result.finger_pose_outlier_imputed_mask):
        suffix += (
            "_poseguard"
            + format(float(pose_threshold), "g").replace(".", "p")
            + "deg"
        )
    prior_limit = result.report["parameters"]["hand_prior_coefficient_limit"]
    if np.any(result.hand_prior_constrained_mask):
        suffix += (
            "_handprior"
            + format(float(prior_limit), "g").replace(".", "p")
            + "sigma"
        )
    output_path = output_directory / f"{source.stem}_cleaned{suffix}.npz"
    np.savez_compressed(output_path, **arrays)
    report = dict(result.report)
    report.update(
        {
            "source": _reported_path(source),
            "source_sha256": _sha256(source),
            "model": _reported_path(model_path),
            "model_sha256": _sha256(model_path),
            "marker_layout": (
                _reported_path(resolved_layout_path)
                if resolved_layout_path is not None
                else None
            ),
            "marker_layout_sha256": (
                _sha256(resolved_layout_path)
                if resolved_layout_path is not None
                else None
            ),
            "hand_prior": (
                _reported_path(hand_prior_path) if hand_prior_path is not None else None
            ),
            "hand_prior_sha256": (
                _sha256(hand_prior_path) if hand_prior_path is not None else None
            ),
            "output": _reported_path(output_path),
            "output_sha256": _sha256(output_path),
            "source_frame_numbers_modified": source_frames[
                result.modified_mask
            ].tolist(),
            "preserved_observation_arrays": ["markers", "markers_obs", "labels_obs"],
            "removed_stale_arrays": removed_keys,
            "limitations": (
                "The zero-phase filter is offline and uses future frames. Smoothing "
                "cannot recover true motion that was absent because of missing or "
                "mislabeled marker observations. Finger poses marked by "
                "cleaning_finger_imputed_joint_mask are visualization-oriented "
                "interpolation or neutral-hand completion, not measurements. Inspect "
                "the separate pose-outlier imputation mask as well as boundary frames "
                "and fast finger motion for attenuation. The hand-prior constraint "
                "limits extreme fitted PCA coordinates; it improves plausibility but "
                "does not turn underconstrained finger poses into measurements."
            ),
        }
    )
    report_path = output_directory / f"cleaning_report{suffix}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return output_path, report_path
