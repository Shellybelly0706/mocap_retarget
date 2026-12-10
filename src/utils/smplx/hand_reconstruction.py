"""Source-anchored hand-PCA refinement on an SMPL-X body/wrist fit.

The source result is immutable input.  Short, paired wrist-orientation flips
are repaired in a separate playback layer before the hand fit.  Real marker
samples, confidence-weighted short-gap proposals and model-inferred positions
remain separate in the saved output so synthesized evidence cannot be mistaken
for measurement.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from utils.markers.gap_filling import (
    GapFillResult,
    GapFillSettings,
    propose_short_gap_positions,
)
from utils.markers.layout_io import read_json, sha256_file
from utils.smplx.kinematics import global_joint_motion, shaped_template_and_joints
from utils.smplx.torch_data import error_statistics, prepare_observations


SIDE_NAMES = ("left", "right")
WRIST_JOINTS = (20, 21)
HAND_JOINT_STARTS = (25, 40)
REQUIRED_SEMANTICS = {
    "left": ("LHandIn", "LThumb", "LIndex", "LMiddle", "LRing", "LPinky"),
    "right": ("RHandIn", "RThumb", "RIndex", "RMiddle", "RRing", "RPinky"),
}
EVIDENCE_NAMES = np.asarray(("observed", "gap_candidate", "model_only"), dtype="<U16")
HAND_PCA_COMPONENTS = 24
FINGER_ROTATION_LIMITS_DEGREES = (75.0, 60.0, 45.0)  # MCP, PIP, DIP
THUMB_ROTATION_LIMITS_DEGREES = (70.0, 50.0, 35.0)  # CMC, MCP, IP
FINGER_HINGE_MINIMUM_FLEXION_DEGREES = (5.0, 3.0)  # PIP, DIP
FINGER_MCP_EXTENSION_DEGREES = 15.0
FINGER_MCP_ABDUCTION_DEGREES = 20.0
# PIP and DIP are one-DoF hinges in the low-DoF model.  In particular, do not
# spend their small residual budget on axial twist merely because a fingertip
# marker is absent.
FINGER_PIP_ORTHOGONAL_DEGREES = 0.0
FINGER_DIP_ORTHOGONAL_DEGREES = 0.0
WRIST_FLIP_STEP_THRESHOLD_DEGREES = 90.0
WRIST_FLIP_BOUNDARY_THRESHOLD_DEGREES = 45.0
WRIST_FLIP_MAX_INTERVAL_FRAMES = 12
WRIST_FLIP_SUPPORTING_JOINT_THRESHOLD_DEGREES = 35.0
STATIONARY_PALM_TRANSLATION_M = 0.001
STATIONARY_PALM_ROTATION_DEGREES = 1.0
FINGERTIP_NAMES = ("Thumb", "Index", "Middle", "Ring", "Pinky")


@dataclass(frozen=True)
class HandFitSettings:
    """Optimization settings for source-anchored PCA hand refinement."""

    iterations: int = 180
    polish_iterations: int = 25
    batch_size: int = 128
    overlap: int = 16
    learning_rate: float = 0.025
    marker_scale_m: float = 0.010
    gap_candidate_weight: float = 0.10
    temporal_velocity_weight: float = 2e-4
    temporal_acceleration_weight: float = 2e-7
    finger_temporal_velocity_weight: float = 2e-4
    finger_temporal_acceleration_weight: float = 2e-7
    missing_temporal_multiplier: float = 10.0
    overlap_anchor_weight: float = 0.25
    source_pose_weight: float = 0.50
    pca_prior_weight: float = 2e-3
    anatomy_weight: float = 5.0
    semantic_weight: float = 0.05
    contact_weight: float = 0.10
    pinch_target_m: float = 0.015
    contact_target_m: float = 0.010
    seed: int = 100

    def validate(self) -> None:
        if self.iterations < 1 or self.polish_iterations < 0:
            raise ValueError("hand fitting iteration counts are invalid")
        if self.batch_size < 2 or not 0 <= self.overlap < self.batch_size:
            raise ValueError("hand fitting batch/overlap settings are invalid")
        positive = (self.learning_rate, self.marker_scale_m)
        nonnegative = (
            self.gap_candidate_weight,
            self.temporal_velocity_weight,
            self.temporal_acceleration_weight,
            self.finger_temporal_velocity_weight,
            self.finger_temporal_acceleration_weight,
            self.missing_temporal_multiplier,
            self.overlap_anchor_weight,
            self.source_pose_weight,
            self.pca_prior_weight,
            self.anatomy_weight,
            self.semantic_weight,
            self.contact_weight,
            self.pinch_target_m,
            self.contact_target_m,
        )
        if not all(np.isfinite(value) and value > 0.0 for value in positive):
            raise ValueError("learning rate and marker scale must be positive")
        if not all(np.isfinite(value) and value >= 0.0 for value in nonnegative):
            raise ValueError("hand loss weights/targets must be non-negative")


@dataclass(frozen=True)
class HandInputData:
    source_arrays: dict[str, np.ndarray]
    frame_numbers: np.ndarray
    times: np.ndarray
    observed_world: np.ndarray
    observed_local: np.ndarray
    fit_observed_local: np.ndarray
    observed_valid: np.ndarray
    marker_labels: tuple[str, ...]
    semantic_labels: tuple[str, ...]
    marker_sides: np.ndarray
    vertex_ids: np.ndarray
    skin_offsets: np.ndarray
    wrist_positions: np.ndarray
    wrist_rotations: np.ndarray
    rest_vertices: np.ndarray
    rest_joints: np.ndarray
    parents: np.ndarray
    gap_result: GapFillResult
    semantic_names: np.ndarray
    semantic_confidence: np.ndarray
    stationary_hand_transitions: np.ndarray
    stationary_tip_filter_mask: np.ndarray
    object_surface: np.ndarray
    object_surface_available: np.ndarray
    report: dict


def filter_stationary_fingertip_motion(
    observed_local: np.ndarray,
    observed_valid: np.ndarray,
    semantic_labels: tuple[str, ...],
    marker_sides: np.ndarray,
    wrist_positions: np.ndarray,
    wrist_rotations: np.ndarray,
    action_labels: np.ndarray,
    action_confidence: np.ndarray,
    *,
    maximum_translation_m: float = STATIONARY_PALM_TRANSLATION_M,
    maximum_rotation_degrees: float = STATIONARY_PALM_ROTATION_DEGREES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Freeze visible fingertip targets while palm and action label are stable.

    Raw observations are never changed. The returned copy is an optimization
    target in wrist-local coordinates, and every replaced sample is marked.
    """
    from scipy.spatial.transform import Rotation

    local = np.asarray(observed_local, dtype=np.float64)
    valid = np.asarray(observed_valid, dtype=bool)
    sides = np.asarray(marker_sides, dtype=np.int64)
    positions = np.asarray(wrist_positions, dtype=np.float64)
    rotations = np.asarray(wrist_rotations, dtype=np.float64)
    names = np.asarray(action_labels)
    confidence = np.asarray(action_confidence, dtype=np.float64)
    frames, markers = valid.shape
    if local.shape != (frames, markers, 3):
        raise ValueError("observed_local and observed_valid shapes differ")
    if len(semantic_labels) != markers or sides.shape != (markers,):
        raise ValueError("marker identities must match observed markers")
    if positions.shape != (frames, 2, 3) or rotations.shape != (frames, 2, 3, 3):
        raise ValueError("wrist transforms must have shape (frames, 2, ...)")
    if names.shape != (frames, 2) or confidence.shape != (frames, 2):
        raise ValueError("action labels/confidence must have shape (frames, 2)")
    if maximum_translation_m < 0.0 or maximum_rotation_degrees < 0.0:
        raise ValueError("stationary palm thresholds must be non-negative")

    same_label = (
        (names[1:] == names[:-1])
        & (names[1:] != "")
        & (confidence[1:] > 0.0)
        & (confidence[:-1] > 0.0)
    )
    stationary = np.zeros((frames, 2), dtype=bool)
    for side in range(2):
        anchor = 0
        for frame in range(1, frames):
            if not same_label[frame - 1, side]:
                anchor = frame
                continue
            translation = float(
                np.linalg.norm(positions[frame, side] - positions[anchor, side])
            )
            rotation = float(
                np.rad2deg(
                    Rotation.from_matrix(
                        rotations[anchor, side].T @ rotations[frame, side]
                    ).magnitude()
                )
            )
            if (
                translation <= maximum_translation_m
                and rotation <= maximum_rotation_degrees
            ):
                stationary[frame, side] = True
            else:
                anchor = frame

    filtered = local.copy()
    replaced = np.zeros((frames, markers), dtype=bool)
    for side, prefix in enumerate(("L", "R")):
        tip_markers = [
            marker
            for marker, semantic in enumerate(semantic_labels)
            if sides[marker] == side
            and semantic in {prefix + finger for finger in FINGERTIP_NAMES}
        ]
        for marker in tip_markers:
            anchor = None
            for frame in range(frames):
                if frame == 0 or not stationary[frame, side]:
                    anchor = local[frame, marker].copy() if valid[frame, marker] else None
                    continue
                if not valid[frame, marker]:
                    continue
                if anchor is None:
                    anchor = local[frame, marker].copy()
                    continue
                filtered[frame, marker] = anchor
                replaced[frame, marker] = not np.allclose(
                    local[frame, marker], anchor, rtol=0.0, atol=1e-12
                )

    report = {
        "enabled": bool(np.any(names != "")),
        "policy": (
            "when staged wrist translation/rotation remain within thresholds "
            "of a fixed run anchor and the reviewed action label is unchanged, "
            "visible fingertip targets are held at the previous wrist-local position"
        ),
        "maximum_translation_m": maximum_translation_m,
        "maximum_rotation_degrees": maximum_rotation_degrees,
        "stationary_transition_counts": {
            SIDE_NAMES[side]: int(stationary[:, side].sum()) for side in range(2)
        },
        "filtered_sample_count": int(replaced.sum()),
        "filtered_sample_counts": {
            SIDE_NAMES[side]: int(replaced[:, sides == side].sum())
            for side in range(2)
        },
    }
    return filtered, stationary, replaced, report


def repair_short_wrist_flips(
    pose_body: np.ndarray,
    frame_numbers: np.ndarray | None = None,
    *,
    step_threshold_degrees: float = WRIST_FLIP_STEP_THRESHOLD_DEGREES,
    boundary_threshold_degrees: float = WRIST_FLIP_BOUNDARY_THRESHOLD_DEGREES,
    maximum_interval_frames: int = WRIST_FLIP_MAX_INTERVAL_FRAMES,
    supporting_joint_threshold_degrees: float = (
        WRIST_FLIP_SUPPORTING_JOINT_THRESHOLD_DEGREES
    ),
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Repair only paired, short-lived wrist rotation flips on SO(3).

    A repair requires two large local-wrist steps close together and compatible
    orientations immediately outside the interval.  The samples between those
    boundaries are replaced by geodesic interpolation.  Isolated large motions
    are retained because they cannot be distinguished safely from real motion.
    """
    from scipy.spatial.transform import Rotation

    source = np.asarray(pose_body, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 63:
        raise ValueError("pose_body must have shape (frames, 63)")
    if len(source) < 3:
        return source.copy(), np.zeros((len(source), 2), dtype=bool), {
            "enabled": True,
            "intervals": [],
            "unmatched_large_steps": [],
        }
    if not np.isfinite(source).all():
        raise ValueError("pose_body contains nonfinite rotations")
    if not np.isfinite(step_threshold_degrees) or step_threshold_degrees <= 0.0:
        raise ValueError("wrist flip step threshold must be positive")
    if not np.isfinite(boundary_threshold_degrees) or boundary_threshold_degrees <= 0.0:
        raise ValueError("wrist flip boundary threshold must be positive")
    if maximum_interval_frames < 1:
        raise ValueError("maximum wrist flip interval must be positive")
    if (
        not np.isfinite(supporting_joint_threshold_degrees)
        or supporting_joint_threshold_degrees <= 0.0
    ):
        raise ValueError("supporting joint threshold must be positive")

    frames = (
        np.arange(len(source), dtype=np.int64)
        if frame_numbers is None
        else np.asarray(frame_numbers, dtype=np.int64)
    )
    if frames.shape != (len(source),):
        raise ValueError("frame_numbers must match pose_body")

    repaired = source.copy().reshape(len(source), 21, 3)
    mask = np.zeros((len(source), 2), dtype=bool)
    intervals: list[dict] = []
    unmatched: list[dict] = []
    for side, body_joint in enumerate((19, 20)):
        rotations = Rotation.from_rotvec(repaired[:, body_joint]).as_matrix()
        steps = np.zeros(len(source), dtype=np.float64)
        steps[1:] = np.rad2deg(
            Rotation.from_matrix(
                np.einsum("fji,fjk->fik", rotations[:-1], rotations[1:])
            ).magnitude()
        )
        jumps = np.flatnonzero(steps >= step_threshold_degrees)
        used: set[int] = set()
        for jump_index, start in enumerate(jumps):
            start = int(start)
            if start in used or start == 0:
                continue
            selected_end = None
            selected_boundary_angle = None
            for candidate in jumps[jump_index + 1 :]:
                end = int(candidate)
                if end - start > maximum_interval_frames:
                    break
                if end in used:
                    continue
                boundary_angle = float(
                    np.rad2deg(
                        Rotation.from_matrix(
                            rotations[start - 1].T @ rotations[end]
                        ).magnitude()
                    )
                )
                if boundary_angle <= boundary_threshold_degrees:
                    selected_end = end
                    selected_boundary_angle = boundary_angle
                    break
            if selected_end is None:
                continue

            end = selected_end
            repaired_joints = []
            for joint_name, target_joint in (
                (f"{SIDE_NAMES[side]}_elbow", 17 + side),
                (f"{SIDE_NAMES[side]}_wrist", body_joint),
            ):
                target_rotations = Rotation.from_rotvec(
                    repaired[:, target_joint]
                ).as_matrix()
                target_steps = np.zeros(len(source), dtype=np.float64)
                target_steps[1:] = np.rad2deg(
                    Rotation.from_matrix(
                        np.einsum(
                            "fji,fjk->fik",
                            target_rotations[:-1],
                            target_rotations[1:],
                        )
                    ).magnitude()
                )
                target_boundary_angle = float(
                    np.rad2deg(
                        Rotation.from_matrix(
                            target_rotations[start - 1].T
                            @ target_rotations[end]
                        ).magnitude()
                    )
                )
                is_wrist = target_joint == body_joint
                has_paired_supporting_jump = (
                    target_steps[start] >= supporting_joint_threshold_degrees
                    and target_steps[end] >= supporting_joint_threshold_degrees
                    and target_boundary_angle <= boundary_threshold_degrees
                )
                if not is_wrist and not has_paired_supporting_jump:
                    continue
                first = Rotation.from_matrix(target_rotations[start - 1])
                last = Rotation.from_matrix(target_rotations[end])
                delta = (first.inv() * last).as_rotvec()
                span = end - start + 1
                for index in range(start, end):
                    alpha = (index - start + 1) / span
                    repaired[index, target_joint] = (
                        first * Rotation.from_rotvec(alpha * delta)
                    ).as_rotvec()
                repaired_joints.append(joint_name)
            mask[start:end, side] = True
            used.update((start, end))
            intervals.append(
                {
                    "side": SIDE_NAMES[side],
                    "first_repaired_index": start,
                    "last_repaired_index": end - 1,
                    "first_repaired_source_frame": int(frames[start]),
                    "last_repaired_source_frame": int(frames[end - 1]),
                    "left_boundary_source_frame": int(frames[start - 1]),
                    "right_boundary_source_frame": int(frames[end]),
                    "entry_step_degrees": float(steps[start]),
                    "exit_step_degrees": float(steps[end]),
                    "boundary_rotation_degrees": selected_boundary_angle,
                    "repaired_body_joints": repaired_joints,
                }
            )

        for jump in jumps:
            if int(jump) not in used:
                unmatched.append(
                    {
                        "side": SIDE_NAMES[side],
                        "source_frame": int(frames[int(jump)]),
                        "step_degrees": float(steps[int(jump)]),
                    }
                )

    report = {
        "enabled": True,
        "method": (
            "paired local-wrist SO(3) discontinuities with compatible outer "
            "boundaries; geodesic interpolation only inside the short interval"
        ),
        "step_threshold_degrees": step_threshold_degrees,
        "boundary_threshold_degrees": boundary_threshold_degrees,
        "maximum_interval_frames": maximum_interval_frames,
        "supporting_joint_threshold_degrees": (
            supporting_joint_threshold_degrees
        ),
        "repaired_sample_count": int(mask.sum()),
        "intervals": intervals,
        "unmatched_large_steps": unmatched,
    }
    return repaired.reshape(len(source), 63), mask, report


def _require_result_arrays(arrays: dict[str, np.ndarray]) -> None:
    required = (
        "trans",
        "root_orient",
        "pose_body",
        "pose_hand",
        "betas",
        "source_frame_numbers",
    )
    missing = [name for name in required if name not in arrays]
    if missing:
        raise KeyError("body result is missing arrays: " + ", ".join(missing))
    frames = len(arrays["trans"])
    expected = {
        "trans": (frames, 3),
        "root_orient": (frames, 3),
        "pose_body": (frames, 63),
        "pose_hand": (frames, 90),
        "source_frame_numbers": (frames,),
    }
    for name, shape in expected.items():
        if np.asarray(arrays[name]).shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
    frame_numbers = np.asarray(arrays["source_frame_numbers"], dtype=np.int64)
    if len(np.unique(frame_numbers)) != frames or np.any(np.diff(frame_numbers) <= 0):
        raise ValueError("body result source frame IDs must be unique and increasing")
    if "staged_hand_pose_hand" in arrays:
        raise ValueError("body result already contains a staged hand layer")
    if "semantic_hand_completion_pose_hand" in arrays:
        raise ValueError(
            "use the pre-semantic first-stage result; semantic completion is a "
            "later display layer"
        )


def _semantic_map(layout: dict) -> dict[str, str]:
    mapping = dict(layout.get("layout_metadata", {}).get("semantic_label_map", {}))
    for raw, source in layout.get("marker_sources", {}).items():
        semantic = source.get("semantic_label")
        if semantic is not None:
            if raw in mapping and mapping[raw] != semantic:
                raise ValueError(f"conflicting semantic labels for {raw}")
            mapping[raw] = str(semantic)
    return mapping


def _layout_status(layout: dict, allow_provisional: bool) -> str:
    status = str(layout.get("layout_metadata", {}).get("status", "unspecified"))
    provisional = any(
        token in status.lower()
        for token in ("trajectory-inferred", "provisional", "unverified", "draft")
    )
    if provisional and not allow_provisional:
        raise ValueError(
            "hand layout is provisional; inspect marker identities/attachments and "
            "pass --allow-provisional-layout only for an explicitly labelled experiment"
        )
    return status


def _assemble_fixed_body_pose(arrays: dict[str, np.ndarray]) -> np.ndarray:
    frames = len(arrays["trans"])
    pose = np.zeros((frames, 55, 3), dtype=np.float64)
    pose[:, 0] = np.asarray(arrays["root_orient"], dtype=np.float64)
    body_name = (
        "staged_hand_pose_body"
        if "staged_hand_pose_body" in arrays
        else "pose_body"
    )
    pose[:, 1:22] = np.asarray(arrays[body_name], dtype=np.float64).reshape(
        frames, 21, 3
    )
    if "pose_jaw" in arrays:
        pose[:, 22] = np.asarray(arrays["pose_jaw"], dtype=np.float64)
    if "pose_eye" in arrays:
        pose[:, 23:25] = np.asarray(arrays["pose_eye"], dtype=np.float64).reshape(
            frames, 2, 3
        )
    return pose


def _to_wrist_local(
    positions: np.ndarray,
    marker_sides: np.ndarray,
    wrist_positions: np.ndarray,
    wrist_rotations: np.ndarray,
) -> np.ndarray:
    local = np.full_like(positions, np.nan, dtype=np.float64)
    for side in range(2):
        selected = marker_sides == side
        relative = positions[:, selected] - wrist_positions[:, side, None]
        local[:, selected] = np.einsum(
            "fmi,fij->fmj", relative, wrist_rotations[:, side]
        )
    return local


def _from_wrist_local(
    positions: np.ndarray,
    marker_sides: np.ndarray,
    wrist_positions: np.ndarray,
    wrist_rotations: np.ndarray,
) -> np.ndarray:
    world = np.full_like(positions, np.nan, dtype=np.float64)
    for side in range(2):
        selected = marker_sides == side
        world[:, selected] = (
            np.einsum(
                "fmi,fji->fmj", positions[:, selected], wrist_rotations[:, side]
            )
            + wrist_positions[:, side, None]
        )
    return world


def _load_semantic_arrays(
    session_directory: Path | None,
    annotations_path: Path | None,
    frame_numbers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    names = np.full((len(frame_numbers), 2), "", dtype="<U9")
    confidence = np.zeros((len(frame_numbers), 2), dtype=np.float64)
    if session_directory is None and annotations_path is None:
        return names, confidence, {"enabled": False}
    if session_directory is None or annotations_path is None:
        raise ValueError("session and hand annotations must be supplied together")
    from utils.recording.hand_semantics import HandSemanticStore
    from utils.recording.session import load_session

    session = load_session(session_directory)
    store = HandSemanticStore(annotations_path, session)
    for side, side_name in enumerate(SIDE_NAMES):
        for annotation in store.for_hand(side_name):
            start = int(annotation["start_mocap_source_frame"])
            end = int(annotation["end_mocap_source_frame"])
            selected = (frame_numbers >= start) & (frame_numbers <= end)
            names[selected, side] = str(annotation["semantic"])
            confidence[selected, side] = float(annotation["confidence"])
    return names, confidence, {
        "enabled": True,
        "session": str(Path(session_directory).resolve()),
        "annotations": str(Path(annotations_path).resolve()),
        "annotation_sha256": sha256_file(Path(annotations_path)),
        "labeled_frame_counts": {
            side: int(np.count_nonzero(names[:, index] != ""))
            for index, side in enumerate(SIDE_NAMES)
        },
    }


def _load_surface(
    object_surface_path: Path | None, frame_numbers: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict]:
    if object_surface_path is None:
        return (
            np.empty((len(frame_numbers), 0, 3), dtype=np.float64),
            np.zeros(len(frame_numbers), dtype=bool),
            {"enabled": False},
        )
    from utils.smplx.semantic_hand import _load_object_surface_points

    points, available = _load_object_surface_points(
        Path(object_surface_path), frame_numbers
    )
    return points, available, {
        "enabled": True,
        "path": str(Path(object_surface_path).resolve()),
        "sha256": sha256_file(Path(object_surface_path)),
        "available_frame_count": int(available.sum()),
    }


def prepare_hand_inputs(
    body_result: Path,
    c3d: Path,
    hand_layout: Path,
    model_path: Path,
    *,
    subject_prefix: str | None,
    source_up: str = "z",
    allow_provisional_layout: bool = False,
    gap_settings: GapFillSettings | None = None,
    session_directory: Path | None = None,
    annotations_path: Path | None = None,
    object_surface_path: Path | None = None,
    align_wrist_markers: bool = False,
    resolve_wrist_exchange: bool = False,
) -> HandInputData:
    """Prepare exact-frame evidence on the staged body/wrist trajectory."""
    body_result, c3d = Path(body_result), Path(c3d)
    hand_layout, model_path = Path(hand_layout), Path(model_path)
    layout = read_json(hand_layout)
    status = _layout_status(layout, allow_provisional_layout)
    semantic_mapping = _semantic_map(layout)
    with np.load(body_result, allow_pickle=True) as source:
        arrays = {name: np.asarray(source[name]) for name in source.files}
    _require_result_arrays(arrays)

    observations = prepare_observations(
        c3d,
        hand_layout,
        subject_prefix=subject_prefix,
        source_up=source_up,
    )
    hand_columns = np.flatnonzero(
        np.asarray(observations.marker_types) != "body"
    )
    if not len(hand_columns):
        raise ValueError("hand layout contains no finger_left/finger_right markers")
    labels = tuple(observations.labels[index] for index in hand_columns)
    semantics = tuple(semantic_mapping.get(label, "") for label in labels)
    if any(not semantic for semantic in semantics):
        missing = [label for label, semantic in zip(labels, semantics) if not semantic]
        raise ValueError("hand markers need explicit semantic labels: " + ", ".join(missing))
    types = tuple(observations.marker_types[index] for index in hand_columns)
    marker_sides = np.asarray(
        [0 if kind == "finger_left" else 1 for kind in types], dtype=np.int64
    )
    for side, required in enumerate(REQUIRED_SEMANTICS.values()):
        available = {semantics[index] for index in np.flatnonzero(marker_sides == side)}
        missing = sorted(set(required).difference(available))
        if missing:
            raise ValueError(
                f"{SIDE_NAMES[side]} hand layout lacks required semantics: "
                + ", ".join(missing)
            )

    source_frames = np.asarray(arrays["source_frame_numbers"], dtype=np.int64)
    lookup = {int(frame): index for index, frame in enumerate(observations.frame_numbers)}
    if any(int(frame) not in lookup for frame in source_frames):
        raise ValueError("body result contains source frame IDs absent from the C3D selection")
    rows = np.asarray([lookup[int(frame)] for frame in source_frames], dtype=np.int64)
    association_report={'enabled':False}
    if resolve_wrist_exchange:
        from dataclasses import replace
        from utils.markers.wrist_association import resolve_right_wrist_exchange
        raw_labels=[str(label).rsplit(':',1)[-1] for label in observations.all_labels]
        original_columns=np.asarray([raw_labels.index(label) for label in observations.labels])
        raw=observations.all_positions[rows]
        corrected,corrected_valid,source_columns,association_report=resolve_right_wrist_exchange(
            raw,np.isfinite(raw).all(axis=-1),observations.all_labels)
        positions=observations.positions.copy();valid=observations.valid.copy()
        positions[rows]=corrected[:,original_columns];valid[rows]=corrected_valid[:,original_columns]
        observations=replace(observations,positions=positions,valid=valid)
        arrays['staged_hand_association_source_columns']=source_columns[:,original_columns]
        arrays['staged_hand_association_labels']=np.asarray(observations.labels)
        arrays['staged_hand_association_source_labels']=np.asarray(observations.all_labels)
    observed_world = observations.positions[rows][:, hand_columns]
    observed_valid = observations.valid[rows][:, hand_columns]
    times = np.asarray(arrays.get("source_relative_time_s"), dtype=np.float64)
    if times.shape != source_frames.shape:
        times = (source_frames - source_frames[0]) / observations.source_rate
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("body result time samples must be strictly increasing")

    repaired_body, wrist_repair_mask, wrist_repair_report = repair_short_wrist_flips(
        arrays["pose_body"], source_frames
    )
    arrays["staged_hand_pose_body"] = repaired_body
    arrays["staged_hand_wrist_flip_repair_mask"] = wrist_repair_mask

    with np.load(body_result, allow_pickle=True) as source, np.load(
        model_path, allow_pickle=False
    ) as model:
        rest_vertices, rest_joints = shaped_template_and_joints(source, model)
        parents = np.asarray(model["kintree_table"][0], dtype=np.int64).copy()
    parents[0] = -1
    wrist_marker_report={'enabled':False}
    if align_wrist_markers:
        from utils.smplx.wrist_markers import align_wrist_orientations
        with np.load(model_path) as model:faces=model['f']
        corrected,marker_valid,wrist_marker_report=align_wrist_orientations(
            arrays['staged_hand_pose_body'],arrays['root_orient'],arrays['trans'],
            rest_vertices,rest_joints,parents,faces,layout,observations,rows)
        arrays['staged_hand_pose_body']=corrected
        arrays['staged_hand_wrist_marker_valid']=marker_valid
        wrist_marker_report['enabled']=True
    fixed_pose = _assemble_fixed_body_pose(arrays)
    joint_positions, joint_rotations = global_joint_motion(
        fixed_pose,
        rest_joints,
        parents,
        np.asarray(arrays["trans"], dtype=np.float64),
    )
    wrist_positions = joint_positions[:, WRIST_JOINTS]
    wrist_rotations = joint_rotations[:, WRIST_JOINTS]
    observed_local = _to_wrist_local(
        observed_world, marker_sides, wrist_positions, wrist_rotations
    )
    semantic_names, semantic_confidence, semantic_report = _load_semantic_arrays(
        session_directory, annotations_path, source_frames
    )
    (
        fit_observed_local,
        stationary_hand_transitions,
        stationary_tip_filter_mask,
        stationary_filter_report,
    ) = filter_stationary_fingertip_motion(
        observed_local,
        observed_valid,
        semantics,
        marker_sides,
        wrist_positions,
        wrist_rotations,
        semantic_names,
        semantic_confidence,
    )

    gap_settings = gap_settings or GapFillSettings()
    gap_positions = np.full_like(fit_observed_local, np.nan)
    gap_confidence = np.zeros(observed_valid.shape, dtype=np.float64)
    auxiliary_global: list[tuple[int, ...]] = [tuple() for _ in labels]
    gap_reports = {}
    distance_mean = np.full((len(labels), len(labels)), np.nan)
    distance_std = np.full_like(distance_mean, np.nan)
    for side, side_name in enumerate(SIDE_NAMES):
        selected = np.flatnonzero(marker_sides == side)
        result = propose_short_gap_positions(
            fit_observed_local[:, selected],
            observed_valid[:, selected],
            times,
            gap_settings,
        )
        gap_positions[:, selected] = result.positions
        gap_confidence[:, selected] = result.confidence
        distance_mean[np.ix_(selected, selected)] = result.distance_mean_m
        distance_std[np.ix_(selected, selected)] = result.distance_std_m
        for local_index, global_index in enumerate(selected):
            auxiliary_global[global_index] = tuple(
                int(selected[item]) for item in result.auxiliary_indices[local_index]
            )
        gap_reports[side_name] = result.report
    gap_result = GapFillResult(
        gap_positions,
        gap_confidence,
        tuple(auxiliary_global),
        distance_mean,
        distance_std,
        {"per_hand": gap_reports, "settings": asdict(gap_settings)},
    )
    gap_result.report["auxiliary_labels"] = {
        labels[index]: [labels[item] for item in auxiliary]
        for index, auxiliary in enumerate(gap_result.auxiliary_indices)
    }

    object_surface, object_available, object_report = _load_surface(
        object_surface_path, source_frames
    )
    report = {
        "body_result": str(body_result.resolve()),
        "body_result_sha256": sha256_file(body_result),
        "source_c3d": str(c3d.resolve()),
        "source_c3d_sha256": sha256_file(c3d),
        "hand_layout": str(hand_layout.resolve()),
        "hand_layout_sha256": sha256_file(hand_layout),
        "hand_layout_status": status,
        "provisional_layout_explicitly_allowed": bool(allow_provisional_layout),
        "model_path": str(model_path.resolve()),
        "model_sha256": sha256_file(model_path),
        "frame_count": len(source_frames),
        "marker_labels": list(labels),
        "semantic_labels": list(semantics),
        "observed_sample_count": int(observed_valid.sum()),
        "missing_sample_count": int(observed_valid.size - observed_valid.sum()),
        "gap_filling": gap_result.report,
        "semantics": semantic_report,
        "stationary_fingertip_filter": stationary_filter_report,
        "object_surface": object_report,
        "wrist_flip_repair": wrist_repair_report,
        "wrist_marker_alignment": wrist_marker_report,
        "wrist_marker_association": association_report,
        "coordinate_policy": (
            "raw observations transformed to the staged wrist frames after "
            "short paired flip repair; stationary-palm fingertip targets are a "
            "separate wrist-local layer; source frame IDs retained exactly"
        ),
    }
    prepared = HandInputData(
        arrays,
        source_frames,
        times,
        observed_world,
        observed_local,
        fit_observed_local,
        observed_valid,
        labels,
        semantics,
        marker_sides,
        observations.vertex_ids[hand_columns],
        observations.skin_offsets[hand_columns],
        wrist_positions,
        wrist_rotations,
        rest_vertices,
        rest_joints,
        parents,
        gap_result,
        semantic_names,
        semantic_confidence,
        stationary_hand_transitions,
        stationary_tip_filter_mask,
        object_surface,
        object_available,
        report,
    )
    return prepared


def _unit(vector: np.ndarray, name: str) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length <= 1e-10:
        raise ValueError(f"cannot derive anatomical axis {name}")
    return np.asarray(vector, dtype=np.float64) / length


def derive_anatomical_hand_axes(data: HandInputData) -> dict[str, np.ndarray]:
    """Derive local flexion/abduction axes from shaped rest geometry.

    The palm normal is oriented toward the explicitly labelled ``HandIn``
    surface point.  This avoids a left/right sign guess while still requiring
    marker identity to be supplied by the layout.
    """
    flexion = np.zeros((2, 15, 3), dtype=np.float64)
    abduction = np.zeros((2, 5, 3), dtype=np.float64)
    opposition = np.zeros((2, 3), dtype=np.float64)
    palm_normals = np.zeros((2, 3), dtype=np.float64)
    for side in range(2):
        prefix = "L" if side == 0 else "R"
        start = HAND_JOINT_STARTS[side]
        wrist = data.rest_joints[WRIST_JOINTS[side]]
        index_root = data.rest_joints[start]
        pinky_root = data.rest_joints[start + 6]
        normal = _unit(
            np.cross(index_root - wrist, pinky_root - wrist),
            f"{SIDE_NAMES[side]} palm normal",
        )
        hand_in_index = data.semantic_labels.index(prefix + "HandIn")
        plane_origin = (wrist + index_root + pinky_root) / 3.0
        toward_surface = data.rest_vertices[data.vertex_ids[hand_in_index]] - plane_origin
        if float(normal @ toward_surface) < 0.0:
            normal = -normal
        palm_normals[side] = normal

        for finger in range(4):
            base = start + finger * 3
            directions = (
                data.rest_joints[base + 1] - data.rest_joints[base],
                data.rest_joints[base + 2] - data.rest_joints[base + 1],
            )
            flexion[side, finger * 3] = _unit(
                np.cross(_unit(directions[0], "MCP bone"), normal),
                "MCP flexion",
            )
            flexion[side, finger * 3 + 1] = _unit(
                np.cross(_unit(directions[1], "PIP bone"), normal),
                "PIP flexion",
            )
            flexion[side, finger * 3 + 2] = flexion[side, finger * 3 + 1]
            abduction[side, finger] = normal

        thumb = start + 12
        first_direction = _unit(
            data.rest_joints[thumb + 1] - data.rest_joints[thumb], "thumb CMC bone"
        )
        second_direction = _unit(
            data.rest_joints[thumb + 2] - data.rest_joints[thumb + 1],
            "thumb MCP bone",
        )
        flexion[side, 12] = _unit(
            np.cross(first_direction, normal), "thumb CMC flexion"
        )
        flexion[side, 13] = _unit(
            np.cross(second_direction, normal), "thumb MCP flexion"
        )
        flexion[side, 14] = flexion[side, 13]
        abduction[side, 4] = normal
        opposition[side] = first_direction
    return {
        "flexion": flexion,
        "abduction": abduction,
        "opposition": opposition,
        "palm_normal": palm_normals,
    }


def load_hand_pca_space(
    model_path: Path, component_count: int = HAND_PCA_COMPONENTS
) -> tuple[np.ndarray, np.ndarray]:
    """Load the official SMPL-X/MANO hand means and leading PCA components."""
    if not 1 <= component_count <= 45:
        raise ValueError("hand PCA component count must lie in [1, 45]")
    means = []
    components = []
    with np.load(model_path, allow_pickle=False) as archive:
        for suffix in ("l", "r"):
            mean = np.asarray(archive[f"hands_mean{suffix}"], dtype=np.float64)
            basis = np.asarray(
                archive[f"hands_components{suffix}"], dtype=np.float64
            )[:component_count]
            if mean.shape != (45,) or basis.shape != (component_count, 45):
                raise ValueError("unexpected SMPL-X/MANO hand PCA dimensions")
            means.append(mean)
            components.append(basis)
    return np.stack(means), np.stack(components)


def project_hand_pose_to_pca(
    pose_hand: np.ndarray,
    means: np.ndarray,
    components: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Project full hand axis angles to PCA without changing the source array."""
    pose = np.asarray(pose_hand, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    components = np.asarray(components, dtype=np.float64)
    if pose.ndim != 2 or pose.shape[1] != 90:
        raise ValueError("pose_hand must have shape (frames, 90)")
    if (
        means.shape != (2, 45)
        or components.ndim != 3
        or components.shape[0] != 2
        or components.shape[2] != 45
    ):
        raise ValueError("invalid hand PCA means/components")
    hand = pose.reshape(len(pose), 2, 45)
    coefficients = np.empty((len(pose), 2, components.shape[1]), dtype=np.float64)
    reconstruction = np.empty_like(hand)
    side_report = {}
    for side, side_name in enumerate(SIDE_NAMES):
        coefficients[:, side] = (
            (hand[:, side] - means[side]) @ np.linalg.pinv(components[side])
        )
        reconstruction[:, side] = (
            means[side] + coefficients[:, side] @ components[side]
        )
        error = np.linalg.norm(reconstruction[:, side] - hand[:, side], axis=1)
        side_report[side_name] = {
            "mean_axis_angle_vector_error": float(error.mean()),
            "p95_axis_angle_vector_error": float(np.percentile(error, 95)),
            "maximum_axis_angle_vector_error": float(error.max()),
            "coefficient_rms": float(
                np.sqrt(np.mean(coefficients[:, side] ** 2))
            ),
        }
    return coefficients, reconstruction.reshape(len(pose), 90), side_report


def _make_pca_correction_model(
    model_path: Path,
    data: HandInputData,
    settings: HandFitSettings,
    device,
):
    import torch
    from torch import nn

    import smplx

    means, components = load_hand_pca_space(model_path)
    anatomical_axes = derive_anatomical_hand_axes(data)
    flexion_axes = anatomical_axes["flexion"]
    abduction_axes = anatomical_axes["abduction"]
    # The cross-product direction is geometrically valid up to sign.  Orient
    # each axis so the learned MANO mean curl is positive flexion; subsequent
    # limits then have an absolute anatomical meaning rather than describing a
    # correction relative to that already-curled mean pose.
    reverse = np.sum(means.reshape(2, 15, 3) * flexion_axes, axis=-1) < 0.0
    flexion_axes = np.where(reverse[..., None], -flexion_axes, flexion_axes)
    source_coefficients, source_projection, projection_report = (
        project_hand_pose_to_pca(
            np.asarray(data.source_arrays["pose_hand"], dtype=np.float64),
            means,
            components,
        )
    )
    with np.load(model_path, allow_pickle=False) as model_archive:
        faces = np.asarray(model_archive["f"], dtype=np.int64)
    marker_faces = [
        faces[np.flatnonzero(np.any(faces == vertex, axis=1))[0]]
        for vertex in data.vertex_ids
    ]
    barycentric = np.asarray(
        [
            [float(vertex == original) for vertex in face]
            for face, original in zip(marker_faces, data.vertex_ids, strict=True)
        ],
        dtype=np.float32,
    )

    class PcaCorrectionHandModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = smplx.SMPLXLayer(
                str(model_path),
                ext="npz",
                gender="neutral",
                num_betas=len(np.asarray(data.source_arrays["betas"]).reshape(-1)),
                use_pca=False,
                flat_hand_mean=True,
                use_face_contour=False,
            ).to(device).eval().requires_grad_(False)
            self.register_buffer(
                "hand_means",
                torch.as_tensor(means, dtype=torch.float32, device=device),
            )
            self.register_buffer(
                "hand_components",
                torch.as_tensor(components, dtype=torch.float32, device=device),
            )
            self.register_buffer(
                "flexion_axes",
                torch.as_tensor(flexion_axes, dtype=torch.float32, device=device),
            )
            self.register_buffer(
                "abduction_axes",
                torch.as_tensor(abduction_axes, dtype=torch.float32, device=device),
            )
            self.register_buffer(
                "marker_faces",
                torch.as_tensor(np.asarray(marker_faces), dtype=torch.long, device=device),
            )
            self.register_buffer(
                "marker_barycentric",
                torch.as_tensor(barycentric, dtype=torch.float32, device=device),
            )
            self.register_buffer(
                "skin_offsets",
                torch.as_tensor(data.skin_offsets, dtype=torch.float32, device=device),
            )
            self.register_buffer(
                "marker_sides",
                torch.as_tensor(data.marker_sides, dtype=torch.long, device=device),
            )
            self.has_offsets = bool(np.any(data.skin_offsets))

        def decode(self, correction, source_coefficients):
            from smplx.lbs import batch_rodrigues

            coefficients = source_coefficients + correction
            pca_axis_angles = self.hand_means[None] + torch.einsum(
                "fsc,scj->fsj", coefficients, self.hand_components
            )
            pca_axis_angles = pca_axis_angles.reshape(len(correction), 2, 15, 3)
            bounded_axis_angles = _bounded_anatomical_pose(
                pca_axis_angles,
                self.hand_means.reshape(2, 15, 3),
                self.flexion_axes,
                self.abduction_axes,
            )
            rotations = batch_rodrigues(
                bounded_axis_angles.reshape(-1, 3)
            ).reshape(
                len(correction), 2, 15, 3, 3
            )
            return coefficients, bounded_axis_angles, rotations, pca_axis_angles

        def forward(
            self,
            correction,
            source_coefficients,
            root,
            body_pose,
            translation,
            betas,
            wrist_positions,
            wrist_rotations,
            jaw,
            eyes,
        ):
            from smplx.lbs import batch_rodrigues

            coefficients, axis_angles, hands, pca_axis_angles = self.decode(
                correction, source_coefficients
            )
            count = len(correction)
            output = self.body(
                betas=betas.expand(count, -1),
                global_orient=batch_rodrigues(root).reshape(count, 1, 3, 3),
                body_pose=batch_rodrigues(body_pose.reshape(-1, 3)).reshape(
                    count, 21, 3, 3
                ),
                left_hand_pose=hands[:, 0],
                right_hand_pose=hands[:, 1],
                jaw_pose=batch_rodrigues(jaw).reshape(count, 1, 3, 3),
                leye_pose=batch_rodrigues(eyes[:, 0]).reshape(count, 1, 3, 3),
                reye_pose=batch_rodrigues(eyes[:, 1]).reshape(count, 1, 3, 3),
                transl=translation,
            )
            triangles = output.vertices[:, self.marker_faces]
            world = (
                triangles * self.marker_barycentric[None, :, :, None]
            ).sum(dim=2)
            if self.has_offsets:
                normals = torch.nn.functional.normalize(
                    torch.cross(
                        triangles[:, :, 1] - triangles[:, :, 0],
                        triangles[:, :, 2] - triangles[:, :, 0],
                        dim=-1,
                    ),
                    dim=-1,
                )
                world = world + self.skin_offsets[None, :, None] * normals
            local = torch.empty_like(world)
            for side in range(2):
                selected = self.marker_sides == side
                relative = world[:, selected] - wrist_positions[:, side, None]
                local[:, selected] = torch.einsum(
                    "fmi,fij->fmj", relative, wrist_rotations[:, side]
                )
            return (
                local,
                world,
                coefficients,
                correction,
                axis_angles,
                hands,
                pca_axis_angles,
            )

    return (
        PcaCorrectionHandModel(),
        source_coefficients,
        source_projection,
        projection_report,
    )


def _principal_hand_rotation_vectors(axis_angles):
    """Return branch-invariant local rotations relative to the flat rest pose."""
    from human_body_prior.tools.rotation_tools import matrot2aa
    from smplx.lbs import batch_rodrigues

    frame_count = len(axis_angles)
    matrices = batch_rodrigues(axis_angles.reshape(-1, 3))
    vectors = matrot2aa(matrices.reshape(-1, 3, 3))
    return vectors.reshape(frame_count, 2, 15, 3)


def _joint_rotation_limits(reference):
    limits = np.asarray(
        FINGER_ROTATION_LIMITS_DEGREES * 4 + THUMB_ROTATION_LIMITS_DEGREES,
        dtype=np.float64,
    )
    return reference.new_tensor(np.deg2rad(limits)).reshape(1, 1, 15, 1)


def _finger_hinge_parameters(reference, flexion_axes):
    """Return absolute shaped-hand hinge axes and directional limits."""
    import torch

    axes = torch.nn.functional.normalize(flexion_axes, dim=-1)
    hinge = reference.new_zeros((15,), dtype=torch.bool)
    pip = (1, 4, 7, 10)
    dip = (2, 5, 8, 11)
    hinge[list(pip) + list(dip)] = True
    flexion_minimum = reference.new_zeros((15,))
    flexion_minimum[list(pip)] = np.deg2rad(
        FINGER_HINGE_MINIMUM_FLEXION_DEGREES[0]
    )
    flexion_minimum[list(dip)] = np.deg2rad(
        FINGER_HINGE_MINIMUM_FLEXION_DEGREES[1]
    )
    flexion_limit = reference.new_zeros((15,))
    flexion_limit[list(pip)] = np.deg2rad(FINGER_ROTATION_LIMITS_DEGREES[1])
    flexion_limit[list(dip)] = np.deg2rad(FINGER_ROTATION_LIMITS_DEGREES[2])
    orthogonal_limit = reference.new_zeros((15,))
    orthogonal_limit[list(pip)] = np.deg2rad(FINGER_PIP_ORTHOGONAL_DEGREES)
    orthogonal_limit[list(dip)] = np.deg2rad(FINGER_DIP_ORTHOGONAL_DEGREES)
    return (
        axes,
        hinge.reshape(1, 1, 15, 1),
        flexion_minimum.reshape(1, 1, 15, 1),
        flexion_limit.reshape(1, 1, 15, 1),
        orthogonal_limit.reshape(1, 1, 15, 1),
    )


def _finger_mcp_parameters(reference, flexion_axes, abduction_axes):
    """Return orthonormal shaped-hand flexion/abduction axes for MCP joints."""
    import torch

    mcp = (0, 3, 6, 9)
    flexion = torch.nn.functional.normalize(flexion_axes[:, mcp], dim=-1)
    abduction = abduction_axes[:, :4]
    abduction = abduction - (
        (abduction * flexion).sum(dim=-1, keepdim=True) * flexion
    )
    abduction = torch.nn.functional.normalize(abduction, dim=-1)
    full_flexion = reference.new_zeros((2, 15, 3))
    full_abduction = reference.new_zeros((2, 15, 3))
    full_flexion[:, mcp] = flexion
    full_abduction[:, mcp] = abduction
    mask = reference.new_zeros((15,), dtype=torch.bool)
    mask[list(mcp)] = True
    return (
        full_flexion,
        full_abduction,
        mask.reshape(1, 1, 15, 1),
    )


def _bounded_anatomical_pose(
    axis_angles,
    hand_means,
    flexion_axes=None,
    abduction_axes=None,
):
    """Bound principal local rotations around the flat anatomical rest pose.

    The operation is part of the forward model, so marker predictions and the
    saved staged pose use the same bounded rotations. The unconstrained PCA
    decode is retained separately for provenance and a soft barrier continues
    to guide it back inside the feasible set. Operating on relative rotation
    matrices makes equivalent axis-angle branches, such as 0 and 2*pi, obey the
    same limit. Bounds are absolute joint rotations, not corrections from the
    already-curled MANO mean. When shaped-hand axes are supplied, non-thumb MCP
    joints retain only flexion and abduction while PIP and DIP become one-DoF
    hinges with a small minimum curl that prevents visual hyperextension.
    """
    import torch

    _ = hand_means  # Retained in the public helper signature for compatibility.
    principal = _principal_hand_rotation_vectors(axis_angles)
    limits = _joint_rotation_limits(principal)
    magnitudes = torch.linalg.norm(principal, dim=-1, keepdim=True)
    scale = torch.clamp(limits / magnitudes.clamp_min(1e-12), max=1.0)
    bounded = principal * scale
    if flexion_axes is not None:
        (
            hinge_axes,
            hinge_mask,
            flexion_minimum,
            flexion_limit,
            orthogonal_limit,
        ) = _finger_hinge_parameters(
            principal,
            flexion_axes,
        )
        flexion = (principal * hinge_axes[None]).sum(dim=-1, keepdim=True)
        flexion = torch.maximum(flexion, flexion_minimum)
        flexion = torch.minimum(flexion, flexion_limit)
        orthogonal = principal - (
            (principal * hinge_axes[None]).sum(dim=-1, keepdim=True)
            * hinge_axes[None]
        )
        orthogonal_magnitude = torch.linalg.norm(
            orthogonal, dim=-1, keepdim=True
        )
        orthogonal_scale = torch.clamp(
            orthogonal_limit / orthogonal_magnitude.clamp_min(1e-12),
            max=1.0,
        )
        hinge_pose = flexion * hinge_axes[None] + orthogonal * orthogonal_scale
        bounded = torch.where(
            hinge_mask,
            hinge_pose,
            bounded,
        )
        if abduction_axes is not None:
            mcp_flexion_axes, mcp_abduction_axes, mcp_mask = (
                _finger_mcp_parameters(
                    principal,
                    flexion_axes,
                    abduction_axes,
                )
            )
            mcp_flexion = (
                principal * mcp_flexion_axes[None]
            ).sum(dim=-1, keepdim=True)
            mcp_flexion = torch.clamp(
                mcp_flexion,
                min=-np.deg2rad(FINGER_MCP_EXTENSION_DEGREES),
                max=np.deg2rad(FINGER_ROTATION_LIMITS_DEGREES[0]),
            )
            mcp_abduction = (
                principal * mcp_abduction_axes[None]
            ).sum(dim=-1, keepdim=True)
            mcp_abduction = torch.clamp(
                mcp_abduction,
                min=-np.deg2rad(FINGER_MCP_ABDUCTION_DEGREES),
                max=np.deg2rad(FINGER_MCP_ABDUCTION_DEGREES),
            )
            mcp_pose = (
                mcp_flexion * mcp_flexion_axes[None]
                + mcp_abduction * mcp_abduction_axes[None]
            )
            bounded = torch.where(
                mcp_mask,
                mcp_pose,
                bounded,
            )
    return bounded


def _anatomy_soft_loss(
    axis_angles,
    hand_means,
    flexion_axes=None,
    abduction_axes=None,
):
    """Guide the PCA decode toward the same branch-invariant joint bounds."""
    import torch

    _ = hand_means
    principal = _principal_hand_rotation_vectors(axis_angles)
    scale = np.deg2rad(10.0)
    magnitudes = torch.linalg.norm(principal, dim=-1, keepdim=True)
    limits = _joint_rotation_limits(principal)
    penalty = (torch.relu(magnitudes - limits) / scale).square()
    if flexion_axes is not None:
        (
            hinge_axes,
            hinge_mask,
            flexion_minimum,
            flexion_limit,
            orthogonal_limit,
        ) = _finger_hinge_parameters(
            principal,
            flexion_axes,
        )
        flexion = (principal * hinge_axes[None]).sum(dim=-1, keepdim=True)
        orthogonal = principal - flexion * hinge_axes[None]
        orthogonal_magnitude = torch.linalg.norm(
            orthogonal, dim=-1, keepdim=True
        )
        extension_excess = torch.relu(flexion_minimum - flexion)
        flexion_excess = torch.relu(flexion - flexion_limit)
        orthogonal_excess = torch.relu(
            orthogonal_magnitude - orthogonal_limit
        )
        hinge_penalty = (
            extension_excess.square()
            + flexion_excess.square()
            + orthogonal_excess.square()
        ) / (scale ** 2)
        penalty = torch.where(hinge_mask, hinge_penalty, penalty)
        if abduction_axes is not None:
            mcp_flexion_axes, mcp_abduction_axes, mcp_mask = (
                _finger_mcp_parameters(
                    principal,
                    flexion_axes,
                    abduction_axes,
                )
            )
            mcp_flexion = (
                principal * mcp_flexion_axes[None]
            ).sum(dim=-1, keepdim=True)
            mcp_abduction = (
                principal * mcp_abduction_axes[None]
            ).sum(dim=-1, keepdim=True)
            mcp_twist = principal - (
                mcp_flexion * mcp_flexion_axes[None]
                + mcp_abduction * mcp_abduction_axes[None]
            )
            mcp_penalty = (
                torch.relu(
                    -principal.new_tensor(
                        np.deg2rad(FINGER_MCP_EXTENSION_DEGREES)
                    )
                    - mcp_flexion
                ).square()
                + torch.relu(
                    mcp_flexion
                    - principal.new_tensor(
                        np.deg2rad(FINGER_ROTATION_LIMITS_DEGREES[0])
                    )
                ).square()
                + torch.relu(
                    torch.abs(mcp_abduction)
                    - principal.new_tensor(
                        np.deg2rad(FINGER_MCP_ABDUCTION_DEGREES)
                    )
                ).square()
                + torch.linalg.norm(mcp_twist, dim=-1, keepdim=True).square()
            ) / (scale ** 2)
            penalty = torch.where(mcp_mask, mcp_penalty, penalty)
    return penalty.mean()


def _weighted_marker_loss(predicted, target, weights, scale):
    import torch

    safe = torch.where(weights[..., None] > 0.0, target, predicted.detach())
    squared = ((predicted - safe) / scale).square().sum(dim=-1)
    robust = 2.0 * (torch.sqrt(1.0 + squared) - 1.0)
    denominator = weights.sum()
    return (
        (weights * robust).sum() / denominator
        if bool(denominator > 0.0)
        else predicted.sum() * 0.0
    )


def _hand_temporal_loss(
    q,
    times,
    evidence_strength=None,
    missing_multiplier: float = 0.0,
):
    """Penalize rapid PCA motion, more strongly where marker evidence is weak.

    ``evidence_strength`` has one value per frame and hand in [0, 1]. A fully
    observed hand retains the base temporal weights. Missing evidence scales
    those weights up to ``1 + missing_multiplier`` instead of creating a
    synthetic observation or smoothing measured marker positions themselves.
    """
    if len(times) < 2:
        zero = q.sum() * 0.0
        return zero, zero
    dt = times.diff()
    if bool((dt <= 0.0).any()):
        raise ValueError("hand fitting times must be strictly increasing")
    if evidence_strength is None:
        evidence_strength = q.new_ones(q.shape[:2])
    if evidence_strength.shape != q.shape[:2]:
        raise ValueError("temporal evidence strength must have shape (frames, hands)")
    if bool(((evidence_strength < 0.0) | (evidence_strength > 1.0)).any()):
        raise ValueError("temporal evidence strength must lie in [0, 1]")
    velocity = q.diff(dim=0) / dt[:, None, None]
    velocity_evidence = 0.5 * (
        evidence_strength[1:] + evidence_strength[:-1]
    )
    velocity_scale = 1.0 + missing_multiplier * (1.0 - velocity_evidence)
    velocity_loss = (velocity.square().mean(dim=-1) * velocity_scale).mean()
    if len(q) < 3:
        return velocity_loss, q.sum() * 0.0
    acceleration_dt = 0.5 * (dt[1:] + dt[:-1])
    acceleration = velocity.diff(dim=0) / acceleration_dt[:, None, None]
    acceleration_evidence = (
        evidence_strength[:-2]
        + evidence_strength[1:-1]
        + evidence_strength[2:]
    ) / 3.0
    acceleration_scale = 1.0 + missing_multiplier * (
        1.0 - acceleration_evidence
    )
    acceleration_loss = (
        acceleration.square().mean(dim=-1) * acceleration_scale
    ).mean()
    return velocity_loss, acceleration_loss


def _finger_rotation_temporal_loss(
    axis_angles,
    times,
    evidence_strength,
    missing_multiplier: float = 0.0,
):
    """Penalize local joint rotation changes using per-finger evidence.

    The PCA temporal term sees an average for the whole hand.  That average is
    insufficient when, for example, the pinky marker disappears while the
    other hand markers remain visible.  This SO(3) term assigns the evidence of
    each explicitly identified fingertip marker to its three finger joints.
    """
    import torch

    from smplx.lbs import batch_rodrigues

    if axis_angles.ndim != 4 or axis_angles.shape[1:] != (2, 15, 3):
        raise ValueError("hand axis angles must have shape (frames, 2, 15, 3)")
    if evidence_strength.shape != axis_angles.shape[:3]:
        raise ValueError(
            "finger temporal evidence must have shape (frames, 2, 15)"
        )
    if len(times) < 2:
        zero = axis_angles.sum() * 0.0
        return zero, zero
    dt = times.diff()
    if bool((dt <= 0.0).any()):
        raise ValueError("hand fitting times must be strictly increasing")
    rotations = batch_rodrigues(axis_angles.reshape(-1, 3)).reshape(
        len(axis_angles), 2, 15, 3, 3
    )
    # Chordal SO(3) differences are branch-invariant and remain differentiable
    # at an exactly stationary joint, unlike an angle-axis logarithm at I.
    velocity = (rotations[1:] - rotations[:-1]) / dt[:, None, None, None, None]
    velocity_evidence = 0.5 * (
        evidence_strength[1:] + evidence_strength[:-1]
    )
    velocity_scale = 1.0 + missing_multiplier * (1.0 - velocity_evidence)
    velocity_loss = (
        velocity.square().mean(dim=(-1, -2)) * velocity_scale
    ).mean()
    if len(axis_angles) < 3:
        return velocity_loss, axis_angles.sum() * 0.0
    acceleration_dt = 0.5 * (dt[1:] + dt[:-1])
    acceleration = velocity.diff(dim=0) / acceleration_dt[:, None, None, None, None]
    acceleration_evidence = (
        evidence_strength[:-2]
        + evidence_strength[1:-1]
        + evidence_strength[2:]
    ) / 3.0
    acceleration_scale = 1.0 + missing_multiplier * (
        1.0 - acceleration_evidence
    )
    acceleration_loss = (
        acceleration.square().mean(dim=(-1, -2)) * acceleration_scale
    ).mean()
    return velocity_loss, acceleration_loss


def _freeze_stationary_hand_pca(
    correction,
    source_coefficients,
    stationary_transitions,
):
    """Hold final PCA pose exactly across marked stationary transitions."""
    import torch

    if correction.shape != source_coefficients.shape:
        raise ValueError("correction/source PCA shapes differ")
    if stationary_transitions.shape != correction.shape[:2]:
        raise ValueError("stationary transitions must have shape (frames, hands)")
    pose = source_coefficients + correction
    frozen = pose.clone()
    for frame in range(1, len(frozen)):
        frozen[frame] = torch.where(
            stationary_transitions[frame, :, None],
            frozen[frame - 1],
            frozen[frame],
        )
    return frozen - source_coefficients


def _semantic_losses(
    predicted_local,
    predicted_world,
    q,
    names,
    confidence,
    object_surface,
    object_available,
    semantic_indices,
    settings: HandFitSettings,
):
    import torch

    pinch_terms = []
    open_terms = []
    contact_terms = []
    for side, prefix in enumerate(("L", "R")):
        pinch = torch.as_tensor(
            names[:, side] == "pinch", dtype=torch.bool, device=q.device
        )
        if bool(pinch.any()):
            thumb = predicted_local[:, semantic_indices[prefix + "Thumb"]]
            index = predicted_local[:, semantic_indices[prefix + "Index"]]
            middle = predicted_local[:, semantic_indices[prefix + "Middle"]]
            excess_index = torch.relu(
                torch.linalg.norm(thumb - index, dim=-1) - settings.pinch_target_m
            ) / settings.marker_scale_m
            excess_middle = torch.relu(
                torch.linalg.norm(thumb - middle, dim=-1)
                - settings.pinch_target_m
            ) / settings.marker_scale_m
            weights = confidence[:, side] * pinch
            pinch_terms.append(
                (weights * (excess_index.square() + excess_middle.square())).sum()
                / weights.sum().clamp_min(1e-8)
            )
        opened = torch.as_tensor(
            names[:, side] == "open", dtype=torch.bool, device=q.device
        )
        if bool(opened.any()):
            weights = confidence[:, side] * opened
            open_terms.append(
                (weights[:, None] * q[:, side].square()).sum()
                / (weights.sum().clamp_min(1e-8) * q.shape[-1])
            )
        grasp = torch.as_tensor(
            names[:, side] == "grasp", dtype=torch.bool, device=q.device
        ) & object_available
        for frame in torch.nonzero(grasp, as_tuple=False).flatten().tolist():
            points = object_surface[frame]
            points = points[torch.isfinite(points).all(dim=1)]
            if not len(points):
                continue
            tips = torch.stack(
                [
                    predicted_world[frame, semantic_indices[prefix + finger]]
                    for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky")
                ]
            )
            distances = torch.cdist(tips[None], points[None])[0].min(dim=1).values
            excess = torch.relu(distances - settings.contact_target_m)
            contact_terms.append(
                confidence[frame, side]
                * (excess / settings.marker_scale_m).square().mean()
            )
    zero = q.sum() * 0.0
    pinch_loss = torch.stack(pinch_terms).mean() if pinch_terms else zero
    open_loss = torch.stack(open_terms).mean() if open_terms else zero
    contact_loss = torch.stack(contact_terms).mean() if contact_terms else zero
    return pinch_loss + open_loss, contact_loss


def _source_pose_tensors(data: HandInputData, device) -> dict:
    import torch

    arrays = data.source_arrays
    frames = len(data.frame_numbers)
    jaw = np.asarray(
        arrays.get("pose_jaw", np.zeros((frames, 3))), dtype=np.float32
    )
    eyes = np.asarray(
        arrays.get("pose_eye", np.zeros((frames, 6))), dtype=np.float32
    ).reshape(frames, 2, 3)
    return {
        "root": torch.as_tensor(
            arrays["root_orient"], dtype=torch.float32, device=device
        ),
        "body": torch.as_tensor(
            arrays.get("staged_hand_pose_body", arrays["pose_body"]),
            dtype=torch.float32,
            device=device,
        ).reshape(frames, 21, 3),
        "trans": torch.as_tensor(
            arrays["trans"], dtype=torch.float32, device=device
        ),
        "betas": torch.as_tensor(
            np.asarray(arrays["betas"]).reshape(1, -1),
            dtype=torch.float32,
            device=device,
        ),
        "jaw": torch.as_tensor(jaw, dtype=torch.float32, device=device),
        "eyes": torch.as_tensor(eyes, dtype=torch.float32, device=device),
        "wrist_positions": torch.as_tensor(
            data.wrist_positions, dtype=torch.float32, device=device
        ),
        "wrist_rotations": torch.as_tensor(
            data.wrist_rotations, dtype=torch.float32, device=device
        ),
    }


def _model_confidence(
    valid: np.ndarray,
    gap_confidence: np.ndarray,
    gap_positions: np.ndarray,
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    gap_available = np.isfinite(gap_positions).all(axis=2) & ~valid
    evidence = np.full(valid.shape, 2, dtype=np.uint8)
    evidence[gap_available] = 1
    evidence[valid] = 0
    confidence = np.zeros(valid.shape, dtype=np.float64)
    confidence[valid] = 1.0
    confidence[gap_available] = gap_confidence[gap_available]
    for marker in range(valid.shape[1]):
        known = np.flatnonzero(valid[:, marker])
        unknown = np.flatnonzero(~valid[:, marker] & ~gap_available[:, marker])
        if not len(known) or not len(unknown):
            continue
        nearest_seconds = np.min(
            np.abs(times[unknown, None] - times[known][None]), axis=1
        )
        confidence[unknown, marker] = 0.25 * np.exp(-nearest_seconds / 0.25)
    return evidence, confidence


def fit_staged_hands(
    data: HandInputData,
    model_path: Path,
    settings: HandFitSettings | None = None,
    *,
    device: str = "auto",
) -> tuple[dict[str, np.ndarray], dict]:
    """Refine source hand PCA coefficients on the staged wrist trajectory."""
    import torch
    from torch import nn

    from utils.smplx.torch_fitting import select_device

    settings = settings or HandFitSettings()
    settings.validate()
    chosen = select_device(device)
    torch.manual_seed(settings.seed)
    (
        model,
        source_coefficients,
        source_projection,
        projection_report,
    ) = _make_pca_correction_model(Path(model_path), data, settings, chosen)
    fixed = _source_pose_tensors(data, chosen)
    fixed["source_hand_coefficients"] = torch.as_tensor(
        source_coefficients, dtype=torch.float32, device=chosen
    )
    observed = torch.as_tensor(
        np.nan_to_num(data.fit_observed_local), dtype=torch.float32, device=chosen
    )
    valid = torch.as_tensor(data.observed_valid, dtype=torch.bool, device=chosen)
    gap_positions = torch.as_tensor(
        np.nan_to_num(data.gap_result.positions), dtype=torch.float32, device=chosen
    )
    gap_available = torch.as_tensor(
        np.isfinite(data.gap_result.positions).all(axis=2) & ~data.observed_valid,
        dtype=torch.bool,
        device=chosen,
    )
    gap_confidence = torch.as_tensor(
        data.gap_result.confidence, dtype=torch.float32, device=chosen
    )
    target = torch.where(valid[..., None], observed, gap_positions)
    weights = valid.to(torch.float32) + (
        gap_available.to(torch.float32)
        * gap_confidence
        * settings.gap_candidate_weight
    )
    temporal_evidence = torch.zeros(
        (len(data.frame_numbers), 2), dtype=torch.float32, device=chosen
    )
    for side in range(2):
        selected = torch.as_tensor(
            data.marker_sides == side, dtype=torch.bool, device=chosen
        )
        temporal_evidence[:, side] = weights[:, selected].mean(dim=1).clamp(0.0, 1.0)
    times = torch.as_tensor(data.times, dtype=torch.float32, device=chosen)
    semantic_names = np.asarray(data.semantic_names)
    semantic_confidence = torch.as_tensor(
        data.semantic_confidence, dtype=torch.float32, device=chosen
    )
    object_surface = torch.as_tensor(
        data.object_surface, dtype=torch.float32, device=chosen
    )
    object_available = torch.as_tensor(
        data.object_surface_available, dtype=torch.bool, device=chosen
    )
    stationary_transitions = torch.as_tensor(
        data.stationary_hand_transitions, dtype=torch.bool, device=chosen
    )
    semantic_indices = {
        semantic: index for index, semantic in enumerate(data.semantic_labels)
    }
    finger_temporal_evidence = torch.ones(
        (len(data.frame_numbers), 2, 15),
        dtype=torch.float32,
        device=chosen,
    )
    finger_joint_starts = {
        "Index": 0,
        "Middle": 3,
        "Pinky": 6,
        "Ring": 9,
        "Thumb": 12,
    }
    for side, prefix in enumerate(("L", "R")):
        for finger, joint_start in finger_joint_starts.items():
            marker_index = semantic_indices[prefix + finger]
            finger_temporal_evidence[:, side, joint_start : joint_start + 3] = (
                weights[:, marker_index, None]
            )

    raw = torch.zeros(
        (len(data.frame_numbers), 2, HAND_PCA_COMPONENTS),
        dtype=torch.float32,
        device=chosen,
    )
    reports = []
    started = time.monotonic()
    step = settings.batch_size - settings.overlap

    def fixed_window(start: int, end: int) -> dict:
        return {
            key: value if key == "betas" else value[start:end]
            for key, value in fixed.items()
        }

    for start in range(0, len(raw), step):
        end = min(start + settings.batch_size, len(raw))
        print(f'Fitting staged hands {start}..{end-1}',flush=True)
        window = fixed_window(start, end)
        variable = nn.Parameter(raw[start:end].clone())
        overlap = min(settings.overlap, end - start) if start else 0
        anchor = raw[start : start + overlap].clone() if overlap else None
        optimizer = torch.optim.Adam([variable], lr=settings.learning_rate)
        best_loss = float("inf")
        best_raw = variable.detach().clone()
        history = []

        def objective(return_components: bool = False):
            (
                predicted_local,
                predicted_world,
                q,
                correction,
                hand_axis_angles,
                _,
                pca_axis_angles,
            ) = model(
                variable,
                window["source_hand_coefficients"],
                window["root"],
                window["body"],
                window["trans"],
                window["betas"],
                window["wrist_positions"],
                window["wrist_rotations"],
                window["jaw"],
                window["eyes"],
            )
            marker = _weighted_marker_loss(
                predicted_local,
                target[start:end],
                weights[start:end],
                settings.marker_scale_m,
            )
            velocity, acceleration = _hand_temporal_loss(
                q,
                times[start:end],
                temporal_evidence[start:end],
                settings.missing_temporal_multiplier,
            )
            finger_velocity, finger_acceleration = (
                _finger_rotation_temporal_loss(
                    hand_axis_angles,
                    times[start:end],
                    finger_temporal_evidence[start:end],
                    settings.missing_temporal_multiplier,
                )
            )
            source_correction = correction.square().mean()
            pca_prior = q.square().mean()
            anatomy = _anatomy_soft_loss(
                pca_axis_angles,
                model.hand_means.reshape(2, 15, 3),
                model.flexion_axes,
                model.abduction_axes,
            )
            semantic, contact = _semantic_losses(
                predicted_local,
                predicted_world,
                q,
                semantic_names[start:end],
                semantic_confidence[start:end],
                object_surface[start:end],
                object_available[start:end],
                semantic_indices,
                settings,
            )
            anchor_loss = (
                (variable[:overlap] - anchor).square().mean()
                if anchor is not None
                else variable.sum() * 0.0
            )
            total = (
                marker
                + settings.temporal_velocity_weight * velocity
                + settings.temporal_acceleration_weight * acceleration
                + settings.finger_temporal_velocity_weight * finger_velocity
                + settings.finger_temporal_acceleration_weight
                * finger_acceleration
                + settings.source_pose_weight * source_correction
                + settings.pca_prior_weight * pca_prior
                + settings.anatomy_weight * anatomy
                + settings.semantic_weight * semantic
                + settings.contact_weight * contact
                + settings.overlap_anchor_weight * anchor_loss
            )
            if return_components:
                return total, {
                    "marker": float(marker.detach()),
                    "velocity": float(velocity.detach()),
                    "acceleration": float(acceleration.detach()),
                    "finger_velocity": float(finger_velocity.detach()),
                    "finger_acceleration": float(finger_acceleration.detach()),
                    "source_correction": float(source_correction.detach()),
                    "pca_prior": float(pca_prior.detach()),
                    "anatomy": float(anatomy.detach()),
                    "semantic": float(semantic.detach()),
                    "contact": float(contact.detach()),
                    "anchor": float(anchor_loss.detach()),
                }
            return total

        for iteration in range(settings.iterations):
            optimizer.zero_grad(set_to_none=True)
            loss = objective()
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite staged hand objective")
            loss.backward()
            if variable.grad is None or not torch.isfinite(variable.grad).all():
                raise RuntimeError("nonfinite staged hand gradient")
            torch.nn.utils.clip_grad_norm_([variable], 100.0)
            optimizer.step()
            score = float(loss.detach())
            if score < best_loss:
                best_loss = score
                best_raw = variable.detach().clone()
            if iteration % 50 == 0 or iteration == settings.iterations - 1:
                history.append({"iteration": iteration, "objective": score})
                print(f'  hand {iteration+1}/{settings.iterations}: {score:.5f}',flush=True)
        with torch.no_grad():
            variable.copy_(best_raw)
        if settings.polish_iterations:
            optimizer = torch.optim.LBFGS(
                [variable],
                max_iter=settings.polish_iterations,
                line_search_fn="strong_wolfe",
                tolerance_change=1e-8,
            )

            def closure():
                optimizer.zero_grad(set_to_none=True)
                loss = objective()
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite staged hand LBFGS objective")
                loss.backward()
                return loss

            optimizer.step(closure)
        with torch.no_grad():
            final_loss, components = objective(return_components=True)
            if float(final_loss) > best_loss:
                variable.copy_(best_raw)
                final_loss, components = objective(return_components=True)
            optimized = variable.detach()
            if overlap:
                # Cross-fade independently optimized windows. The old solution
                # dominates at the overlap entrance and the new one at its exit.
                new_fraction = torch.linspace(
                    0.0,
                    1.0,
                    overlap + 2,
                    dtype=raw.dtype,
                    device=raw.device,
                )[1:-1, None, None]
                raw[start : start + overlap] = (
                    (1.0 - new_fraction) * anchor
                    + new_fraction * optimized[:overlap]
                )
                raw[start + overlap : end] = optimized[overlap:]
            else:
                raw[start:end] = optimized
        reports.append(
            {
                "start_index": start,
                "end_index": end,
                "objective": float(final_loss),
                "components": components,
                "adam_history": history,
            }
        )
        if end == len(raw):
            break

    with torch.no_grad():
        raw.copy_(
            _freeze_stationary_hand_pca(
                raw,
                fixed["source_hand_coefficients"],
                stationary_transitions,
            )
        )

    predicted_local_chunks = []
    predicted_world_chunks = []
    q_chunks = []
    correction_chunks = []
    hand_axis_angle_chunks = []
    pca_axis_angle_chunks = []
    with torch.no_grad():
        for start in range(0, len(raw), settings.batch_size):
            end = min(start + settings.batch_size, len(raw))
            window = fixed_window(start, end)
            (
                predicted_local,
                predicted_world,
                q,
                correction,
                hand_axis_angles,
                _,
                pca_axis_angles,
            ) = model(
                raw[start:end],
                window["source_hand_coefficients"],
                window["root"],
                window["body"],
                window["trans"],
                window["betas"],
                window["wrist_positions"],
                window["wrist_rotations"],
                window["jaw"],
                window["eyes"],
            )
            predicted_local_chunks.append(predicted_local.cpu().numpy())
            predicted_world_chunks.append(predicted_world.cpu().numpy())
            q_chunks.append(q.cpu().numpy())
            correction_chunks.append(correction.cpu().numpy())
            hand_axis_angle_chunks.append(hand_axis_angles.cpu().numpy())
            pca_axis_angle_chunks.append(pca_axis_angles.cpu().numpy())
    predicted_local = np.concatenate(predicted_local_chunks)
    predicted_world = np.concatenate(predicted_world_chunks)
    pca_coefficients = np.concatenate(q_chunks)
    pca_correction = np.concatenate(correction_chunks)
    pose_hand = np.concatenate(hand_axis_angle_chunks).reshape(len(raw), 90)
    pca_decoded_pose_hand = np.concatenate(pca_axis_angle_chunks).reshape(
        len(raw), 90
    )
    from scipy.spatial.transform import Rotation

    pca_decoded_rotations = Rotation.from_rotvec(
        pca_decoded_pose_hand.reshape(-1, 3)
    )
    bounded_rotations = Rotation.from_rotvec(pose_hand.reshape(-1, 3))
    anatomical_projection_angle = (
        pca_decoded_rotations.inv() * bounded_rotations
    ).magnitude().reshape(len(raw), 2, 15)
    evidence, confidence = _model_confidence(
        data.observed_valid,
        data.gap_result.confidence,
        data.gap_result.positions,
        data.times,
    )
    observed_error = error_statistics(
        predicted_local,
        data.observed_local,
        data.observed_valid,
    )
    filtered_observed_error = error_statistics(
        predicted_local,
        data.fit_observed_local,
        data.observed_valid,
    )
    gap_mask = np.isfinite(data.gap_result.positions).all(axis=2)
    gap_error = error_statistics(
        predicted_local,
        data.gap_result.positions,
        gap_mask,
    )
    unresolved_grasp = (
        (data.semantic_names == "grasp")
        & ~data.object_surface_available[:, None]
    )
    gap_candidate_world = _from_wrist_local(
        data.gap_result.positions,
        data.marker_sides,
        data.wrist_positions,
        data.wrist_rotations,
    )
    filtered_observed_world = _from_wrist_local(
        data.fit_observed_local,
        data.marker_sides,
        data.wrist_positions,
        data.wrist_rotations,
    )
    anatomical_flexion_axes = model.flexion_axes.detach().cpu().numpy()
    anatomical_abduction_axes = model.abduction_axes.detach().cpu().numpy()
    result = dict(data.source_arrays)
    result.update(
        {
            "staged_hand_pose_hand": pose_hand,
            "staged_hand_pca_decoded_pose_hand": pca_decoded_pose_hand,
            "staged_hand_pca_coefficients": pca_coefficients,
            "staged_hand_pca_correction": pca_correction,
            "staged_hand_source_pca_coefficients": source_coefficients,
            "staged_hand_source_pose_projection": source_projection,
            "staged_hand_flexion_axes": anatomical_flexion_axes,
            "staged_hand_abduction_axes": anatomical_abduction_axes,
            "staged_hand_marker_labels": np.asarray(data.marker_labels),
            "staged_hand_marker_semantics": np.asarray(data.semantic_labels),
            "staged_hand_observed_positions": data.observed_world,
            "staged_hand_observed_valid": data.observed_valid,
            "staged_hand_filtered_observed_local": data.fit_observed_local,
            "staged_hand_filtered_observed_positions": filtered_observed_world,
            "staged_hand_stationary_transition_mask": (
                data.stationary_hand_transitions
            ),
            "staged_hand_stationary_tip_filter_mask": (
                data.stationary_tip_filter_mask
            ),
            "staged_hand_gap_candidate_local": data.gap_result.positions,
            "staged_hand_gap_candidate_positions": gap_candidate_world,
            "staged_hand_gap_candidate_confidence": data.gap_result.confidence,
            "staged_hand_model_marker_positions": predicted_world,
            "staged_hand_model_marker_local": predicted_local,
            "staged_hand_input_evidence": evidence,
            "staged_hand_evidence_names": EVIDENCE_NAMES,
            "staged_hand_marker_confidence": confidence,
            "staged_hand_wrist_positions": data.wrist_positions,
            "staged_hand_wrist_rotations": data.wrist_rotations,
            "staged_hand_semantic_labels": data.semantic_names,
            "staged_hand_semantic_confidence": data.semantic_confidence,
            "staged_hand_settings_json": np.asarray(
                json.dumps(asdict(settings), sort_keys=True)
            ),
        }
    )
    if not all(
        np.isfinite(result[name]).all()
        for name in (
            "staged_hand_pose_hand",
            "staged_hand_pca_coefficients",
            "staged_hand_pca_correction",
            "staged_hand_model_marker_positions",
        )
    ):
        raise RuntimeError("nonfinite staged hand output; refusing to save")
    report = {
        **data.report,
        "settings": asdict(settings),
        "device": str(chosen),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(chosen) if chosen.type == "cuda" else None,
        "elapsed_s": time.monotonic() - started,
        "pose_windows": reports,
        "observed_marker_error": observed_error,
        "filtered_observed_marker_error": filtered_observed_error,
        "gap_candidate_residual": gap_error,
        "evidence_counts": {
            name: int(np.count_nonzero(evidence == index))
            for index, name in enumerate(EVIDENCE_NAMES)
        },
        "marker_confidence_policy": (
            "observed=1; gap candidates use the uncalibrated gap heuristic; "
            "model-only confidence is capped at 0.25 and decays with time from "
            "the nearest real observation"
        ),
        "temporal_policy": (
            "velocity and acceleration penalties operate on final hand-PCA "
            "coefficients and local SO(3) joint rotations; PCA strength follows "
            "whole-hand evidence while joint strength follows each explicitly "
            "identified fingertip marker, so one missing finger is not hidden "
            "by visible markers on the rest of the hand; adjacent pose windows "
            "are cross-faded, "
            "and final PCA pose is held exactly across stationary-palm, "
            "unchanged-label transitions"
        ),
        "unresolved_grasp_frame_hands": int(unresolved_grasp.sum()),
        "hand_parameterization": {
            "method": (
                "source pose projected exactly to the leading official "
                "SMPL-X/MANO PCA components; optimized variables are additive "
                "PCA corrections; decoded local rotations are projected into "
                "bounded anatomical ranges before SMPL-X forward kinematics"
            ),
            "per_hand_dof": HAND_PCA_COMPONENTS,
            "source_projection": projection_report,
            "maximum_absolute_correction": float(np.max(np.abs(pca_correction))),
            "correction_rms": float(np.sqrt(np.mean(pca_correction ** 2))),
            "anatomically_projected_joint_samples": int(
                np.count_nonzero(anatomical_projection_angle > 1e-6)
            ),
            "maximum_anatomical_projection_degrees": float(
                np.rad2deg(np.max(anatomical_projection_angle))
            ),
            "joint_rotation_limits_degrees": {
                "finger_MCP": FINGER_ROTATION_LIMITS_DEGREES[0],
                "finger_MCP_extension": FINGER_MCP_EXTENSION_DEGREES,
                "finger_MCP_abduction": FINGER_MCP_ABDUCTION_DEGREES,
                "finger_PIP": FINGER_ROTATION_LIMITS_DEGREES[1],
                "finger_DIP": FINGER_ROTATION_LIMITS_DEGREES[2],
                "finger_PIP_orthogonal": FINGER_PIP_ORTHOGONAL_DEGREES,
                "finger_DIP_orthogonal": FINGER_DIP_ORTHOGONAL_DEGREES,
                "finger_PIP_minimum_flexion": (
                    FINGER_HINGE_MINIMUM_FLEXION_DEGREES[0]
                ),
                "finger_DIP_minimum_flexion": (
                    FINGER_HINGE_MINIMUM_FLEXION_DEGREES[1]
                ),
                "thumb_CMC": THUMB_ROTATION_LIMITS_DEGREES[0],
                "thumb_MCP": THUMB_ROTATION_LIMITS_DEGREES[1],
                "thumb_IP": THUMB_ROTATION_LIMITS_DEGREES[2],
            },
            "anatomy_policy": (
                "principal SO(3) rotation relative to the flat rest pose; "
                "bounded decoded rotations plus 10-degree-normalized soft "
                "barriers on the latent PCA decode; shaped-hand flexion and "
                "abduction axes retain two DoF at non-thumb MCP joints and make "
                "PIP/DIP exact one-DoF hinges with small positive minimum "
                "flexion, preventing straight-pose cancellation against the "
                "learned MANO mean; "
                "DIP range < PIP range < MCP "
                "range; equivalent axis-angle branches are invariant"
            ),
        },
        "source_pose_policy": (
            "Original root/translation/betas, pose_body and pose_hand retained exactly. "
            "Derived staged_hand_pose_body contains paired wrist-flip repair and, "
            "when explicitly enabled, measured-palm shoulder/elbow/wrist IK. "
            "Torso/head and arm bone lengths remain fixed. Source pose_hand is "
            "the zero-correction baseline; staged hand pose is saved separately."
        ),
        "quality_status": (
            "experimental; gap candidates and model-only intervals are estimates, "
            "not measured hand motion"
        ),
    }
    return result, report


def run_staged_hand_reconstruction(
    body_result: Path,
    c3d: Path,
    hand_layout: Path,
    model_path: Path,
    output: Path,
    *,
    report_path: Path | None = None,
    subject_prefix: str | None,
    source_up: str = "z",
    allow_provisional_layout: bool = False,
    gap_settings: GapFillSettings | None = None,
    fit_settings: HandFitSettings | None = None,
    session_directory: Path | None = None,
    annotations_path: Path | None = None,
    object_surface_path: Path | None = None,
    device: str = "auto",
) -> dict:
    """Run and atomically save one non-overwriting staged hand experiment."""
    from utils.markers.layout_io import atomic_json_write

    output = Path(output)
    report_path = Path(report_path) if report_path else output.with_name(
        output.stem + "_report.json"
    )
    if output.exists() or report_path.exists():
        raise FileExistsError("staged hand output/report already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    data = prepare_hand_inputs(
        body_result,
        c3d,
        hand_layout,
        model_path,
        subject_prefix=subject_prefix,
        source_up=source_up,
        allow_provisional_layout=allow_provisional_layout,
        gap_settings=gap_settings,
        session_directory=session_directory,
        annotations_path=annotations_path,
        object_surface_path=object_surface_path,
    )
    started_report = {**data.report, "fit_started": True, "fit_completed": False}
    atomic_json_write(report_path, started_report)
    try:
        result, report = fit_staged_hands(
            data, model_path, fit_settings, device=device
        )
        result["staged_hand_report_json"] = np.asarray(
            json.dumps(report, sort_keys=True)
        )
        temporary = output.with_suffix(output.suffix + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **result)
        os.replace(temporary, output)
        report.update(
            {
                "fit_started": True,
                "fit_completed": True,
                "output": str(output.resolve()),
                "output_sha256": sha256_file(output),
            }
        )
        atomic_json_write(report_path, report)
        return report
    except Exception as exc:
        started_report.update(
            {
                "fit_failed": True,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        atomic_json_write(report_path, started_report)
        raise
