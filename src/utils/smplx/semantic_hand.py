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
    "pinch_trigger_m": 0.020,
    "pinch_target_m": 0.012,
    "pinch_canonical_m": 0.010,
    "grasp_trigger_m": 0.050,
    "grasp_target_m": 0.040,
    "grasp_thumb_trigger_m": 0.040,
    "grasp_thumb_target_m": 0.030,
    "transition_seconds": 0.15,
    "binary_search_iterations": 14,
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


def _hand_metrics(
    poses: np.ndarray,
    translations: np.ndarray,
    vertices: np.ndarray,
    joints: np.ndarray,
    weights: np.ndarray,
    parents: np.ndarray,
    geometry: HandGeometry,
) -> dict[str, np.ndarray]:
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
    output = {
        "thumb_index_m": np.linalg.norm(tips["thumb"] - tips["index"], axis=1),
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
            distance = evaluate(coefficients)["thumb_index_m"]
            return ((distance - target) / 0.004) ** 2 + 0.02 * float(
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
    if semantic == "pinch" and metrics["thumb_index_m"] > float(
        parameters["pinch_target_m"]
    ):
        raise RuntimeError("optimized pinch pose does not meet the contact target")
    if semantic == "grasp" and (
        metrics["maximum_fingertip_palm_m"]
        > float(parameters["grasp_target_m"])
        or metrics["thumb_finger_midpoint_m"]
        > float(parameters["grasp_thumb_target_m"])
    ):
        raise RuntimeError("optimized grasp pose does not meet the closure targets")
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


def _triggered(
    semantic: str,
    metrics: dict[str, np.ndarray],
    parameters: dict[str, float | int],
) -> np.ndarray:
    if semantic == "pinch":
        return metrics["thumb_index_m"] > float(parameters["pinch_trigger_m"])
    return (
        metrics["maximum_fingertip_palm_m"]
        > float(parameters["grasp_trigger_m"])
    ) | (
        metrics["thumb_finger_midpoint_m"]
        > float(parameters["grasp_thumb_trigger_m"])
    )


def _satisfied(
    semantic: str,
    metrics: dict[str, np.ndarray],
    parameters: dict[str, float | int],
) -> np.ndarray:
    if semantic == "pinch":
        return metrics["thumb_index_m"] <= float(parameters["pinch_target_m"])
    return (
        metrics["maximum_fingertip_palm_m"]
        <= float(parameters["grasp_target_m"])
    ) & (
        metrics["thumb_finger_midpoint_m"]
        <= float(parameters["grasp_thumb_target_m"])
    )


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


def apply_semantic_hand_completion(
    source: Path,
    session_directory: Path,
    annotations_path: Path,
    model_path: Path,
    output: Path,
    *,
    report_path: Path | None = None,
    parameters: dict[str, float | int] | None = None,
) -> tuple[Path, Path]:
    """Write a derived NPZ whose labeled pinch/grasp poses close when necessary."""
    source = Path(source)
    session_directory = Path(session_directory)
    annotations_path = Path(annotations_path)
    model_path = Path(model_path)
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

    session = load_session(session_directory)
    annotations = HandSemanticStore(annotations_path, session)
    aligned_source_frames = np.asarray(
        [int(row["mocap_source_frame"]) for row in session.mapping], dtype=np.int64
    )
    aligned_labels = {
        side: np.asarray(
            [
                "" if annotations.at_frame(side, frame) is None else str(
                    annotations.at_frame(side, frame)["semantic"]
                )
                for frame in range(len(session.mapping))
            ],
            dtype="<U9",
        )
        for side in ("left", "right")
    }

    with np.load(source, allow_pickle=True) as archive, np.load(
        model_path, allow_pickle=False
    ) as model:
        arrays = {name: archive[name] for name in archive.files}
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
                trigger = semantic_mask & _triggered(
                    semantic, before_metrics, settings
                )
                alpha = np.zeros(len(poses), dtype=np.float64)
                if np.any(trigger):
                    frame_indices = np.flatnonzero(trigger)
                    low = np.zeros(len(frame_indices), dtype=np.float64)
                    high = np.ones(len(frame_indices), dtype=np.float64)
                    endpoint = completed[frame_indices].copy()
                    endpoint[:, geometry.pose_slice] = target
                    endpoint_metrics = _hand_metrics(
                        endpoint,
                        translations[frame_indices],
                        vertices,
                        joints,
                        weights,
                        parents,
                        geometry,
                    )
                    if not np.all(_satisfied(semantic, endpoint_metrics, settings)):
                        raise RuntimeError(
                            f"canonical {side} {semantic} pose failed on fitted frames"
                        )
                    for _ in range(int(settings["binary_search_iterations"])):
                        middle = 0.5 * (low + high)
                        candidate = completed[frame_indices].copy()
                        candidate[:, geometry.pose_slice] = _blend_hand_pose(
                            completed[frame_indices, geometry.pose_slice],
                            target,
                            middle,
                        )
                        candidate_metrics = _hand_metrics(
                            candidate,
                            translations[frame_indices],
                            vertices,
                            joints,
                            weights,
                            parents,
                            geometry,
                        )
                        meets_target = _satisfied(
                            semantic, candidate_metrics, settings
                        )
                        high = np.where(meets_target, middle, high)
                        low = np.where(meets_target, low, middle)
                    alpha[frame_indices] = high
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
                reports[f"{side}_{semantic}"] = {
                    "semantic_frame_count": int(np.count_nonzero(semantic_mask)),
                    "triggered_frame_count": int(np.count_nonzero(trigger)),
                    "transition_only_frame_count": int(
                        np.count_nonzero(modified & ~trigger)
                    ),
                    "modified_frame_count": int(np.count_nonzero(modified)),
                    "source_frame_numbers_triggered": source_frames[trigger].tolist(),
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

    flat = completed.reshape(len(completed), -1)
    arrays["poses"] = flat
    arrays["root_orient"] = flat[:, :3]
    arrays["pose_body"] = flat[:, 3:66]
    arrays["pose_jaw"] = flat[:, 66:69]
    arrays["pose_eye"] = flat[:, 69:75]
    arrays["pose_hand"] = flat[:, 75:165]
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
        "frame-aligned manual pinch/grasp labels; nearest authoritative aligned "
        "Motive frame ID; topology-derived SMPL-X fingertips; minimal per-frame "
        "SO(3) blend toward an official SMPL-X hand-PCA closure pose with "
        "smoothstep temporal transition envelopes"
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
        "preserved_observation_arrays": ["markers", "markers_obs", "labels_obs"],
        "limitations": (
            "This is forced visualization-oriented hand completion from manual "
            "semantic labels, not measured finger motion or an independently "
            "validated fit. It uses the official SMPL-X hand PCA space but does "
            "not validate anatomy, object contact, self-contact, penetration, or "
            "action-specific object size. Marker observations remain unchanged "
            "and can disagree with the completed pose. Temporal easing can modify "
            "frames just outside a labeled interval and can briefly mix adjacent "
            "pinch/grasp targets. Inspect interval boundaries and paired video "
            "before downstream use."
        ),
    }
    temporary_report = report_path.with_suffix(report_path.suffix + ".tmp")
    temporary_report.write_text(json.dumps(report, indent=2) + "\n")
    temporary_report.replace(report_path)
    return output, report_path
