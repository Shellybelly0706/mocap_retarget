"""Visualization-only hand closure driven by frame-aligned semantic labels."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from utils.paths import REPOSITORY_ROOT
from utils.recording.hand_semantics import HandSemanticStore
from utils.recording.session import load_session
from utils.smplx.kinematics import (
    full_pose,
    global_joint_motion,
    shaped_template_and_joints,
)


@dataclass(frozen=True)
class HandGeometry:
    side: str
    pose_start: int
    wrist: int
    first_joints: tuple[int, ...]
    terminal_joints: dict[str, int]
    tip_vertices: dict[str, int]

    @property
    def pose_slice(self) -> slice:
        return slice(self.pose_start, self.pose_start + 15)


DEFAULT_PARAMETERS = {
    "pca_components": 24,
    "pca_coefficient_limit": 3.0,
    "pinch_target_m": 0.012,
    "pinch_canonical_m": 0.010,
    "pinch_soft_scale_m": 0.010,
    "pinch_weight": 1.0,
    "grasp_surface_target_m": 0.008,
    "grasp_soft_scale_m": 0.015,
    "grasp_weight": 1.0,
    "preservation_weight": 500.0,
    "maximum_blend": 0.35,
    "blend_search_steps": 66,
    "transition_seconds": 0.15,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reported_path(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPOSITORY_ROOT))
    except ValueError:
        return str(path)


def nearest_indices(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Map integer frame IDs to nearest sorted reference IDs; ties choose earlier."""
    reference = np.asarray(reference, dtype=np.int64)
    values = np.asarray(values, dtype=np.int64)
    if reference.ndim != 1 or len(reference) == 0 or np.any(np.diff(reference) <= 0):
        raise ValueError("reference frame IDs must be one-dimensional and increasing")
    indices = np.searchsorted(reference, values)
    indices = np.clip(indices, 0, len(reference) - 1)
    previous = np.maximum(indices - 1, 0)
    use_previous = np.abs(values - reference[previous]) <= np.abs(
        values - reference[indices]
    )
    return np.where(use_previous, previous, indices)


def _discover_hand_geometry(
    side: str,
    vertices: np.ndarray,
    joints: np.ndarray,
    weights: np.ndarray,
    parents: np.ndarray,
) -> HandGeometry:
    if side == "left":
        pose_start, wrist = 25, 20
        terminal = {"index": 27, "middle": 30, "pinky": 33, "ring": 36, "thumb": 39}
    elif side == "right":
        pose_start, wrist = 40, 21
        terminal = {"index": 42, "middle": 45, "pinky": 48, "ring": 51, "thumb": 54}
    else:
        raise ValueError(f"unknown hand side: {side}")
    first = tuple(pose_start + finger * 3 for finger in range(5))
    dominant = np.argmax(weights, axis=1)
    tips: dict[str, int] = {}
    for name, joint in terminal.items():
        parent = int(parents[joint])
        axis = joints[joint] - joints[parent]
        axis /= np.linalg.norm(axis)
        candidates = np.flatnonzero(
            (dominant == joint) | (weights[:, joint] > 0.3)
        )
        if not len(candidates):
            raise ValueError(f"SMPL-X has no fingertip candidates for {side} {name}")
        projection = (vertices[candidates] - joints[joint]) @ axis
        tips[name] = int(candidates[np.argmax(projection)])
    return HandGeometry(side, pose_start, wrist, first, terminal, tips)


def hand_fingertip_vertex_ids(
    side: str,
    vertices: np.ndarray,
    joints: np.ndarray,
    weights: np.ndarray,
    parents: np.ndarray,
) -> dict[str, int]:
    """Return the shaped-template skin vertices used as fingertip contacts."""
    return dict(
        _discover_hand_geometry(side, vertices, joints, weights, parents).tip_vertices
    )


def _hand_tip_positions(
    poses: np.ndarray,
    translations: np.ndarray,
    vertices: np.ndarray,
    joints: np.ndarray,
    weights: np.ndarray,
    parents: np.ndarray,
    geometry: HandGeometry,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    positions, rotations = global_joint_motion(poses, joints, parents, translations)
    tips: dict[str, np.ndarray] = {}
    for name, vertex_id in geometry.tip_vertices.items():
        transformed = (
            np.einsum(
                "fjik,jk->fji", rotations, vertices[vertex_id] - joints
            )
            + positions
        )
        tips[name] = np.sum(
            weights[vertex_id][None, :, None] * transformed, axis=1
        )
    palm = np.mean(
        positions[:, (geometry.wrist, *geometry.first_joints)], axis=1
    )
    return tips, palm


def _hand_metrics(
    poses: np.ndarray,
    translations: np.ndarray,
    vertices: np.ndarray,
    joints: np.ndarray,
    weights: np.ndarray,
    parents: np.ndarray,
    geometry: HandGeometry,
) -> dict[str, np.ndarray]:
    tips, palm = _hand_tip_positions(
        poses, translations, vertices, joints, weights, parents, geometry
    )
    output = {
        "thumb_index_m": np.linalg.norm(tips["thumb"] - tips["index"], axis=1),
        "thumb_middle_m": np.linalg.norm(tips["thumb"] - tips["middle"], axis=1),
        "thumb_finger_midpoint_m": np.linalg.norm(
            tips["thumb"] - 0.5 * (tips["index"] + tips["middle"]), axis=1
        ),
    }
    for name in ("index", "middle", "ring", "pinky"):
        output[f"{name}_palm_m"] = np.linalg.norm(tips[name] - palm, axis=1)
    output["maximum_fingertip_palm_m"] = np.maximum.reduce(
        [output[f"{name}_palm_m"] for name in ("index", "middle", "ring", "pinky")]
    )
    return output


def _canonical_pose(
    semantic: str,
    side: str,
    model: np.lib.npyio.NpzFile,
    vertices: np.ndarray,
    joints: np.ndarray,
    weights: np.ndarray,
    parents: np.ndarray,
    geometry: HandGeometry,
    parameters: dict[str, float | int],
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    suffix = "l" if side == "left" else "r"
    mean = np.asarray(model[f"hands_mean{suffix}"], dtype=np.float64)
    count = int(parameters["pca_components"])
    components = np.asarray(
        model[f"hands_components{suffix}"], dtype=np.float64
    )[:count]
    limit = float(parameters["pca_coefficient_limit"])
    zero_translation = np.zeros((1, 3), dtype=np.float64)

    def evaluate(coefficients: np.ndarray) -> dict[str, float]:
        pose = np.zeros((1, 55, 3), dtype=np.float64)
        pose[0, geometry.pose_slice] = (
            mean + coefficients @ components
        ).reshape(15, 3)
        metrics = _hand_metrics(
            pose,
            zero_translation,
            vertices,
            joints,
            weights,
            parents,
            geometry,
        )
        return {key: float(value[0]) for key, value in metrics.items()}

    if semantic == "pinch":
        target = float(parameters["pinch_canonical_m"])

        def objective(coefficients: np.ndarray) -> float:
            metrics = evaluate(coefficients)
            distances = np.asarray(
                (metrics["thumb_index_m"], metrics["thumb_middle_m"])
            )
            return float(np.sum(((distances - target) / 0.004) ** 2)) + 0.02 * float(
                coefficients @ coefficients
            )

    elif semantic == "grasp":
        targets = np.asarray((0.025, 0.035, 0.030, 0.030, 0.035, 0.025))

        def objective(coefficients: np.ndarray) -> float:
            metrics = evaluate(coefficients)
            distances = np.asarray(
                (
                    metrics["thumb_index_m"],
                    metrics["index_palm_m"],
                    metrics["middle_palm_m"],
                    metrics["ring_palm_m"],
                    metrics["pinky_palm_m"],
                    metrics["thumb_finger_midpoint_m"],
                )
            )
            return float(np.sum(((distances - targets) / 0.012) ** 2)) + 0.03 * float(
                coefficients @ coefficients
            )

    else:
        raise ValueError(f"no canonical hand pose for semantic {semantic!r}")

    optimized = minimize(
        objective,
        np.zeros(count, dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(-limit, limit)] * count,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not optimized.success:
        raise RuntimeError(f"Could not create {side} {semantic} pose: {optimized.message}")
    pose = (mean + optimized.x @ components).reshape(15, 3)
    metrics = evaluate(optimized.x)
    return pose, optimized.x, metrics


def _blend_hand_pose(
    original: np.ndarray, target: np.ndarray, amount: np.ndarray
) -> np.ndarray:
    """Geodesically blend local joint rotations by a per-frame amount."""
    original = np.asarray(original, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    amount = np.asarray(amount, dtype=np.float64)
    if original.ndim != 3 or original.shape[1:] != (15, 3):
        raise ValueError("original hand poses must have shape (frames, 15, 3)")
    if target.shape != (15, 3) or amount.shape != (len(original),):
        raise ValueError("target/amount shapes do not match hand poses")
    source_quaternions = Rotation.from_rotvec(
        original.reshape(-1, 3)
    ).as_quat().reshape(len(original), 15, 4)
    target_quaternions = Rotation.from_rotvec(target).as_quat()
    # Keep each source quaternion on one continuous lift of SO(3).  Within each
    # nonzero blend run, keep a fixed target sign as well; changing that sign per
    # frame is the quaternion equivalent of the 180-degree rotvec branch jump.
    for frame in range(1, len(source_quaternions)):
        flip = np.sum(
            source_quaternions[frame - 1] * source_quaternions[frame], axis=1
        ) < 0.0
        source_quaternions[frame, flip] *= -1.0

    blended = source_quaternions.copy()
    active = amount > 0.0
    edges = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    for start, stop in zip(starts, stops):
        source = source_quaternions[start:stop]
        target_run = target_quaternions.copy()
        target_run[
            np.sum(source[0] * target_run, axis=1) < 0.0
        ] *= -1.0
        dot = np.clip(np.sum(source * target_run[None], axis=2), -1.0, 1.0)
        omega = np.arccos(dot)
        sine = np.sin(omega)
        fraction = amount[start:stop, None]
        source_weight = np.empty_like(omega)
        target_weight = np.empty_like(omega)
        regular = np.abs(sine) > 1e-8
        source_weight[regular] = (
            np.sin((1.0 - fraction) * omega)[regular] / sine[regular]
        )
        target_weight[regular] = (
            np.sin(fraction * omega)[regular] / sine[regular]
        )
        linear_source = np.broadcast_to(1.0 - fraction, omega.shape)
        linear_target = np.broadcast_to(fraction, omega.shape)
        source_weight[~regular] = linear_source[~regular]
        target_weight[~regular] = linear_target[~regular]
        interpolated = (
            source_weight[:, :, None] * source
            + target_weight[:, :, None] * target_run[None]
        )
        interpolated /= np.linalg.norm(interpolated, axis=2, keepdims=True)
        blended[start:stop] = interpolated
    return Rotation.from_quat(blended.reshape(-1, 4)).as_rotvec().reshape(
        original.shape
    )


def _temporal_blend_envelope(
    amount: np.ndarray, transition_frames: int
) -> np.ndarray:
    """Add smooth ramps around per-frame blend requirements without weakening them."""
    amount = np.asarray(amount, dtype=np.float64)
    if amount.ndim != 1 or not np.all(np.isfinite(amount)):
        raise ValueError("blend amounts must be a finite one-dimensional array")
    if np.any((amount < 0.0) | (amount > 1.0)):
        raise ValueError("blend amounts must be between zero and one")
    if isinstance(transition_frames, bool) or not isinstance(
        transition_frames, (int, np.integer)
    ):
        raise ValueError("transition_frames must be an integer")
    transition_frames = int(transition_frames)
    if transition_frames < 0:
        raise ValueError("transition_frames must not be negative")
    if transition_frames == 0 or len(amount) == 0:
        return amount.copy()

    envelope = amount.copy()
    for offset in range(1, transition_frames + 1):
        phase = 1.0 - offset / transition_frames
        smoothstep = phase * phase * (3.0 - 2.0 * phase)
        if smoothstep <= 0.0:
            continue
        envelope[offset:] = np.maximum(
            envelope[offset:], amount[:-offset] * smoothstep
        )
        envelope[:-offset] = np.maximum(
            envelope[:-offset], amount[offset:] * smoothstep
        )
    return envelope


def _pinch_soft_loss(
    metrics: dict[str, np.ndarray], parameters: dict[str, float | int]
) -> np.ndarray:
    """Return a hinge loss for thumb/index and thumb/middle proximity."""
    target = float(parameters["pinch_target_m"])
    scale = float(parameters["pinch_soft_scale_m"])
    if target < 0.0 or scale <= 0.0:
        raise ValueError("pinch target/scale must be non-negative/positive")
    index = np.maximum(metrics["thumb_index_m"] - target, 0.0) / scale
    middle = np.maximum(metrics["thumb_middle_m"] - target, 0.0) / scale
    return index * index + middle * middle


def _load_object_surface_points(
    path: Path, source_frames: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Load exact-frame surface samples in the fitted SMPL-X world frame.

    Moving surfaces use ``surface_points`` shaped ``(frames, points, 3)`` and
    matching ``source_frame_numbers``.  A static surface may use ``(points, 3)``.
    NaN-padded points are allowed; frames are never interpolated.
    """
    with np.load(path, allow_pickle=False) as archive:
        required = {"surface_points", "units", "coordinate_system"}
        missing = sorted(required.difference(archive.files))
        if missing:
            raise KeyError(
                f"object surface is missing required arrays: {', '.join(missing)}"
            )
        units = str(np.asarray(archive["units"]).reshape(()))
        coordinates = str(np.asarray(archive["coordinate_system"]).reshape(()))
        if units not in {"m", "meter", "meters", "metre", "metres"}:
            raise ValueError("object surface points must use metres")
        if coordinates != "smplx_fit_world":
            raise ValueError(
                "object surface coordinate_system must be 'smplx_fit_world'"
            )
        points = np.asarray(archive["surface_points"], dtype=np.float64)
        if points.ndim == 2:
            if points.shape[1] != 3:
                raise ValueError("static surface_points must have shape (points, 3)")
            matched = np.broadcast_to(
                points, (len(source_frames), *points.shape)
            ).copy()
            available = np.full(
                len(source_frames), np.isfinite(points).all(axis=1).any()
            )
            return matched, available
        if points.ndim != 3 or points.shape[2] != 3:
            raise ValueError(
                "moving surface_points must have shape (frames, points, 3)"
            )
        if "source_frame_numbers" not in archive.files:
            raise KeyError("moving object surface requires source_frame_numbers")
        surface_frames = np.asarray(
            archive["source_frame_numbers"], dtype=np.int64
        ).reshape(-1)
        if len(surface_frames) != len(points) or len(np.unique(surface_frames)) != len(
            surface_frames
        ):
            raise ValueError("object surface frame IDs must be unique and match points")
        lookup = {int(frame): index for index, frame in enumerate(surface_frames)}
        matched = np.full(
            (len(source_frames), points.shape[1], 3), np.nan, dtype=np.float64
        )
        available = np.zeros(len(source_frames), dtype=bool)
        for output_index, frame in enumerate(source_frames):
            source_index = lookup.get(int(frame))
            if source_index is None:
                continue
            matched[output_index] = points[source_index]
            available[output_index] = (
                np.isfinite(points[source_index]).all(axis=1).any()
            )
        return matched, available


def _surface_distances(
    tips: dict[str, np.ndarray], surface_points: np.ndarray
) -> np.ndarray:
    """Return nearest sampled-surface distance for all five fingertips."""
    names = ("thumb", "index", "middle", "ring", "pinky")
    output = np.full((len(surface_points), len(names)), np.nan, dtype=np.float64)
    for frame, points in enumerate(surface_points):
        valid = points[np.isfinite(points).all(axis=1)]
        if not len(valid):
            continue
        for column, name in enumerate(names):
            output[frame, column] = np.min(
                np.linalg.norm(valid - tips[name][frame], axis=1)
            )
    return output


def _grasp_soft_loss(
    distances: np.ndarray, parameters: dict[str, float | int]
) -> np.ndarray:
    target = float(parameters["grasp_surface_target_m"])
    scale = float(parameters["grasp_soft_scale_m"])
    if target < 0.0 or scale <= 0.0:
        raise ValueError("grasp surface target/scale must be non-negative/positive")
    excess = np.maximum(distances - target, 0.0) / scale
    return np.nanmean(excess * excess, axis=1)


def _choose_soft_blend(
    losses: np.ndarray,
    blend_values: np.ndarray,
    confidence: np.ndarray,
    semantic_weight: float,
    preservation_weight: float,
) -> np.ndarray:
    """Choose the minimum-cost blend independently for each labeled frame."""
    losses = np.asarray(losses, dtype=np.float64)
    blend_values = np.asarray(blend_values, dtype=np.float64)
    confidence = np.asarray(confidence, dtype=np.float64)
    if losses.shape != (len(blend_values), len(confidence)):
        raise ValueError("soft-loss grid shape does not match blend/confidence")
    objective = (
        semantic_weight * confidence[None, :] * losses
        + preservation_weight * blend_values[:, None] ** 2
    )
    invalid = ~np.isfinite(losses)
    objective[invalid] = np.inf
    objective[0, ~np.isfinite(losses[0])] = 0.0
    return blend_values[np.argmin(objective, axis=0)]


def _metric_summary(metrics: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, object]:
    output: dict[str, object] = {"frame_count": int(np.count_nonzero(mask))}
    for name, values in metrics.items():
        selected = np.asarray(values)[mask] * 1000.0
        unit_name = name.removesuffix("_m") + "_mm"
        output[unit_name] = {
            "minimum": float(np.min(selected)),
            "median": float(np.median(selected)),
            "p95": float(np.percentile(selected, 95)),
            "maximum": float(np.max(selected)),
        }
    return output


def _surface_distance_summary(distances: np.ndarray) -> dict[str, object]:
    finite = np.asarray(distances, dtype=np.float64)
    finite = finite[np.isfinite(finite)] * 1000.0
    if not len(finite):
        return {"sample_count": 0}
    return {
        "sample_count": int(len(finite)),
        "minimum_mm": float(np.min(finite)),
        "median_mm": float(np.median(finite)),
        "p95_mm": float(np.percentile(finite, 95)),
        "maximum_mm": float(np.max(finite)),
    }


def apply_semantic_hand_completion(
    source: Path,
    session_directory: Path,
    annotations_path: Path,
    model_path: Path,
    output: Path,
    *,
    report_path: Path | None = None,
    object_surface_path: Path | None = None,
    parameters: dict[str, float | int] | None = None,
) -> tuple[Path, Path]:
    """Write a reversible soft-constraint hand-pose layer."""
    source = Path(source)
    session_directory = Path(session_directory)
    annotations_path = Path(annotations_path)
    model_path = Path(model_path)
    object_surface_path = (
        Path(object_surface_path) if object_surface_path is not None else None
    )
    output = Path(output)
    report_path = Path(report_path) if report_path else output.with_name(
        output.stem + "_report.json"
    )
    if output.resolve() == source.resolve():
        raise ValueError("semantic completion must not overwrite its source NPZ")
    if output.exists() or report_path.exists():
        raise FileExistsError("semantic completion output/report already exists")
    settings = dict(DEFAULT_PARAMETERS)
    if parameters:
        settings.update(parameters)
    transition_seconds = float(settings["transition_seconds"])
    if not np.isfinite(transition_seconds) or transition_seconds < 0.0:
        raise ValueError("transition_seconds must be finite and non-negative")
    maximum_blend = float(settings["maximum_blend"])
    blend_search_steps = int(settings["blend_search_steps"])
    if not 0.0 <= maximum_blend < 1.0 or blend_search_steps < 2:
        raise ValueError("maximum_blend must be in [0, 1) and search steps >= 2")

    session = load_session(session_directory)
    annotations = HandSemanticStore(annotations_path, session)
    aligned_source_frames = np.asarray(
        [int(row["mocap_source_frame"]) for row in session.mapping], dtype=np.int64
    )
    aligned_labels: dict[str, np.ndarray] = {}
    aligned_confidence: dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        frame_annotations = [
            annotations.at_frame(side, frame)
            for frame in range(len(session.mapping))
        ]
        aligned_labels[side] = np.asarray(
            [
                "" if item is None else str(item["semantic"])
                for item in frame_annotations
            ],
            dtype="<U9",
        )
        aligned_confidence[side] = np.asarray(
            [
                0.0 if item is None else float(item["confidence"])
                for item in frame_annotations
            ],
            dtype=np.float64,
        )

    with np.load(source, allow_pickle=True) as archive, np.load(
        model_path, allow_pickle=False
    ) as model:
        arrays = {name: archive[name] for name in archive.files}
        if "semantic_hand_completion_pose_hand" in arrays:
            raise ValueError(
                "source already contains a semantic hand layer; use its original source"
            )
        poses = full_pose(archive)
        translations = np.asarray(archive["trans"], dtype=np.float64)
        source_frames = np.asarray(archive["source_frame_numbers"], dtype=np.int64)
        frame_rate = float(np.asarray(archive["mocap_frame_rate"]).reshape(()))
        if not np.isfinite(frame_rate) or frame_rate <= 0.0:
            raise ValueError("mocap_frame_rate must be finite and positive")
        transition_frames = int(round(transition_seconds * frame_rate))
        vertices, joints = shaped_template_and_joints(archive, model)
        weights = np.asarray(model["weights"], dtype=np.float64)
        parents = np.asarray(model["kintree_table"][0], dtype=np.int64).copy()
        parents[0] = -1
        nearest = nearest_indices(aligned_source_frames, source_frames)
        source_labels = {
            side: aligned_labels[side][nearest] for side in ("left", "right")
        }
        source_confidence = {
            side: aligned_confidence[side][nearest] for side in ("left", "right")
        }
        if object_surface_path is None:
            object_surface = np.empty((len(poses), 0, 3), dtype=np.float64)
            object_surface_available = np.zeros(len(poses), dtype=bool)
        else:
            object_surface, object_surface_available = _load_object_surface_points(
                object_surface_path, source_frames
            )

        completed = poses.copy()
        blend_amount = np.zeros((len(poses), 2), dtype=np.float64)
        joint_mask = np.zeros((len(poses), 30), dtype=bool)
        reports: dict[str, object] = {}
        canonical_reports: dict[str, object] = {}

        for side_index, side in enumerate(("left", "right")):
            geometry = _discover_hand_geometry(
                side, vertices, joints, weights, parents
            )
            canonical_reports[side] = {
                "topology_derived_tip_vertices": geometry.tip_vertices
            }
            for semantic in ("pinch", "grasp"):
                semantic_mask = source_labels[side] == semantic
                if not np.any(semantic_mask):
                    continue
                target, coefficients, canonical_metrics = _canonical_pose(
                    semantic,
                    side,
                    model,
                    vertices,
                    joints,
                    weights,
                    parents,
                    geometry,
                    settings,
                )
                before_metrics = _hand_metrics(
                    completed,
                    translations,
                    vertices,
                    joints,
                    weights,
                    parents,
                    geometry,
                )
                alpha = np.zeros(len(poses), dtype=np.float64)
                constraint_mask = semantic_mask.copy()
                if semantic == "grasp":
                    constraint_mask &= object_surface_available
                frame_indices = np.flatnonzero(constraint_mask)
                before_surface_distances = np.empty((0, 5), dtype=np.float64)
                if len(frame_indices):
                    blend_values = np.linspace(
                        0.0, maximum_blend, blend_search_steps, dtype=np.float64
                    )
                    losses = np.empty(
                        (len(blend_values), len(frame_indices)), dtype=np.float64
                    )
                    for blend_index, amount in enumerate(blend_values):
                        candidate = completed[frame_indices].copy()
                        candidate[:, geometry.pose_slice] = _blend_hand_pose(
                            completed[frame_indices, geometry.pose_slice],
                            target,
                            np.full(len(frame_indices), amount, dtype=np.float64),
                        )
                        if semantic == "pinch":
                            candidate_metrics = _hand_metrics(
                                candidate,
                                translations[frame_indices],
                                vertices,
                                joints,
                                weights,
                                parents,
                                geometry,
                            )
                            losses[blend_index] = _pinch_soft_loss(
                                candidate_metrics, settings
                            )
                        else:
                            candidate_tips, _ = _hand_tip_positions(
                                candidate,
                                translations[frame_indices],
                                vertices,
                                joints,
                                weights,
                                parents,
                                geometry,
                            )
                            distances = _surface_distances(
                                candidate_tips, object_surface[frame_indices]
                            )
                            if blend_index == 0:
                                before_surface_distances = distances
                            losses[blend_index] = _grasp_soft_loss(distances, settings)
                    alpha[frame_indices] = _choose_soft_blend(
                        losses,
                        blend_values,
                        source_confidence[side][frame_indices],
                        float(settings[f"{semantic}_weight"]),
                        float(settings["preservation_weight"]),
                    )

                optimized = alpha > 0.0
                if np.any(optimized):
                    eased_alpha = _temporal_blend_envelope(
                        alpha, transition_frames
                    )
                    modified = eased_alpha > 0.0
                    modified_indices = np.flatnonzero(modified)
                    eased_pose = _blend_hand_pose(
                        completed[:, geometry.pose_slice],
                        target,
                        eased_alpha,
                    )
                    completed[modified_indices, geometry.pose_slice] = eased_pose[
                        modified_indices
                    ]
                    blend_amount[:, side_index] = np.maximum(
                        blend_amount[:, side_index], eased_alpha
                    )
                    column_start = geometry.pose_start - 25
                    joint_mask[
                        modified_indices, column_start : column_start + 15
                    ] = True
                else:
                    eased_alpha = alpha
                    modified = np.zeros(len(poses), dtype=bool)
                after_metrics = _hand_metrics(
                    completed,
                    translations,
                    vertices,
                    joints,
                    weights,
                    parents,
                    geometry,
                )
                result_report: dict[str, object] = {
                    "semantic_frame_count": int(np.count_nonzero(semantic_mask)),
                    "constraint_frame_count": int(np.count_nonzero(constraint_mask)),
                    "unresolved_frame_count": int(
                        np.count_nonzero(semantic_mask & ~constraint_mask)
                    ),
                    "optimized_frame_count": int(np.count_nonzero(optimized)),
                    "transition_only_frame_count": int(
                        np.count_nonzero(modified & ~optimized)
                    ),
                    "modified_frame_count": int(np.count_nonzero(modified)),
                    "source_frame_numbers_optimized": source_frames[optimized].tolist(),
                    "source_frame_numbers_modified": source_frames[modified].tolist(),
                    "before": _metric_summary(before_metrics, semantic_mask),
                    "after": _metric_summary(after_metrics, semantic_mask),
                    "maximum_blend": float(np.max(eased_alpha)),
                    "median_nonzero_blend": (
                        float(np.median(eased_alpha[eased_alpha > 0]))
                        if np.any(eased_alpha > 0)
                        else 0.0
                    ),
                    "canonical_pca_coefficients": coefficients.tolist(),
                    "canonical_metrics_mm": {
                        key.removesuffix("_m") + "_mm": value * 1000.0
                        for key, value in canonical_metrics.items()
                    },
                }
                if semantic == "grasp":
                    if len(frame_indices):
                        after_tips, _ = _hand_tip_positions(
                            completed[frame_indices],
                            translations[frame_indices],
                            vertices,
                            joints,
                            weights,
                            parents,
                            geometry,
                        )
                        after_surface_distances = _surface_distances(
                            after_tips, object_surface[frame_indices]
                        )
                    else:
                        after_surface_distances = np.empty((0, 5), dtype=np.float64)
                    result_report["object_surface_distance_before"] = (
                        _surface_distance_summary(before_surface_distances)
                    )
                    result_report["object_surface_distance_after"] = (
                        _surface_distance_summary(after_surface_distances)
                    )
                reports[f"{side}_{semantic}"] = result_report

    flat = completed.reshape(len(completed), -1)
    completed_hand = flat[:, 75:165]
    base_hand = np.asarray(arrays["pose_hand"], dtype=np.float64)
    base_rotations = Rotation.from_rotvec(base_hand.reshape(-1, 3))
    completed_rotations = Rotation.from_rotvec(completed_hand.reshape(-1, 3))
    delta = (base_rotations.inv() * completed_rotations).as_rotvec().reshape(
        len(completed), 30, 3
    )
    arrays["semantic_hand_completion_pose_hand"] = completed_hand
    arrays["semantic_hand_completion_delta"] = delta
    arrays["semantic_hand_completion_modified_frame_mask"] = np.any(
        joint_mask, axis=1
    )
    arrays["semantic_hand_completion_joint_mask"] = joint_mask
    arrays["semantic_hand_completion_blend"] = blend_amount
    arrays["semantic_hand_completion_aligned_frame"] = nearest
    arrays["semantic_hand_completion_labels"] = np.stack(
        (source_labels["left"], source_labels["right"]), axis=1
    )
    method = (
        "frame-aligned pinch/grasp labels; confidence-weighted soft task-space "
        "constraints with source-pose preservation and a bounded SO(3) residual "
        "layer; pinch uses thumb-index and thumb-middle proximity; grasp uses "
        "exact-frame object-surface samples; smoothstep temporal envelopes"
    )
    arrays["semantic_hand_completion_method"] = np.asarray(method)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_suffix(output.suffix + ".tmp.npz")
    np.savez_compressed(temporary_output, **arrays)
    temporary_output.replace(output)
    report = {
        "schema_version": 1,
        "kind": "semantic_hand_pose_completion",
        "method": method,
        "source": _reported_path(source),
        "source_sha256": _sha256(source),
        "annotations": _reported_path(annotations_path),
        "annotations_sha256": _sha256(annotations_path),
        "frame_alignment": _reported_path(session_directory / "frame_alignment.csv"),
        "frame_alignment_sha256": _sha256(
            session_directory / "frame_alignment.csv"
        ),
        "model": _reported_path(model_path),
        "model_sha256": _sha256(model_path),
        "object_surface": (
            None
            if object_surface_path is None
            else _reported_path(object_surface_path)
        ),
        "object_surface_sha256": (
            None if object_surface_path is None else _sha256(object_surface_path)
        ),
        "output": _reported_path(output),
        "output_sha256": _sha256(output),
        "mapping": (
            "each saved source_frame_number uses the nearest authoritative "
            "frame_alignment.csv mocap_source_frame; equal-distance ties use the "
            "earlier aligned frame; source IDs and observation arrays are unchanged"
        ),
        "parameters": settings,
        "transition_frames": transition_frames,
        "effective_frame_rate_hz": frame_rate,
        "modified_frame_count": int(np.count_nonzero(np.any(joint_mask, axis=1))),
        "modified_joint_frame_count": int(np.count_nonzero(joint_mask)),
        "canonical_poses": canonical_reports,
        "semantic_results": reports,
        "preserved_source_pose_arrays": [
            "poses",
            "root_orient",
            "pose_body",
            "pose_jaw",
            "pose_eye",
            "pose_hand",
        ],
        "preserved_observation_arrays": ["markers", "markers_obs", "labels_obs"],
        "limitations": (
            "This is a reversible visualization-oriented residual layer, not "
            "measured finger motion or an independently validated fit. Soft "
            "constraints may remain unsatisfied. Grasp requires exact-frame "
            "surface samples in the fitted SMPL-X world and measures distance to "
            "those samples, not continuous triangle distance. It does not validate "
            "anatomy, self-contact or penetration. Marker observations and all "
            "source pose arrays remain unchanged and can disagree with the layer. "
            "Temporal easing can affect frames just outside a labeled interval."
        ),
    }
    temporary_report = report_path.with_suffix(report_path.suffix + ".tmp")
    temporary_report.write_text(json.dumps(report, indent=2) + "\n")
    temporary_report.replace(report_path)
    return output, report_path
