"""Register a known tabletop from egocentric images and add interaction tracks."""

from __future__ import annotations

import copy
import json
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from utils.avatars.pose import quaternions_aligning_z
from utils.neon.model import values


@dataclass(frozen=True)
class CameraTableObservation:
    aligned_frame: int
    image_points_px: np.ndarray


@dataclass(frozen=True)
class TableRegistration:
    rotation_world_from_table: np.ndarray
    translation_world_from_table_m: np.ndarray
    camera_positions_table_m: np.ndarray
    camera_positions_world_m: np.ndarray
    position_residuals_m: np.ndarray
    pnp_rmse_px: np.ndarray
    aligned_frames: np.ndarray

    def report(self) -> dict:
        rotation = Rotation.from_matrix(self.rotation_world_from_table)
        return {
            "method": (
                "Calibrated cup-rim PnP followed by a Z-up rigid registration "
                "of PnP camera centres to fitted head-camera positions"
            ),
            "orientation_policy": (
                "table yaw and translation use camera positions only; nominal "
                "camera-to-head orientation is not treated as surveyed extrinsics"
            ),
            "aligned_frames": self.aligned_frames.tolist(),
            "rotation_world_from_table": self.rotation_world_from_table.tolist(),
            "quaternion_world_from_table_wxyz": rotation.as_quat()[[3, 0, 1, 2]].tolist(),
            "translation_world_from_table_m": self.translation_world_from_table_m.tolist(),
            "camera_positions_table_m": self.camera_positions_table_m.tolist(),
            "camera_positions_world_m": self.camera_positions_world_m.tolist(),
            "pnp_rmse_px": self.pnp_rmse_px.tolist(),
            "position_residuals_m": self.position_residuals_m.tolist(),
            "position_residual_median_m": float(np.median(self.position_residuals_m)),
            "position_residual_max_m": float(np.max(self.position_residuals_m)),
        }


@dataclass(frozen=True)
class ObjectTransfer:
    carrot: str
    source_cup: str
    target_cup: str
    pickup_aligned_frame: int
    release_aligned_frame: int
    clearance_root_z_m: float = 0.90


def fit_z_up_registration(
    points_table: np.ndarray, points_world: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit yaw plus translation while preserving the measured Z-up convention."""
    source = np.asarray(points_table, dtype=np.float64)
    target = np.asarray(points_world, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("Table and world points must have matching shape (N, 3)")
    if len(source) < 2 or not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("At least two finite camera positions are required")
    source_xy = source[:, :2] - source[:, :2].mean(axis=0)
    target_xy = target[:, :2] - target[:, :2].mean(axis=0)
    u, _, vt = np.linalg.svd(source_xy.T @ target_xy)
    rotation_2d = vt.T @ u.T
    if np.linalg.det(rotation_2d) < 0:
        vt[-1] *= -1
        rotation_2d = vt.T @ u.T
    rotation = np.eye(3, dtype=np.float64)
    rotation[:2, :2] = rotation_2d
    translation = np.mean(target - source @ rotation.T, axis=0)
    predicted = source @ rotation.T + translation
    residuals = np.linalg.norm(predicted - target, axis=1)
    return rotation, translation, residuals


def register_table_from_camera_positions(
    scene,
    calibration,
    object_points_table_m: np.ndarray,
    observations: list[CameraTableObservation],
    camera_body: str = "neon_scene_camera_optical",
) -> TableRegistration:
    """Recover a table pose without claiming a calibrated worn orientation."""
    object_points = np.asarray(object_points_table_m, dtype=np.float64)
    if object_points.ndim != 2 or object_points.shape[1] != 3 or len(object_points) < 4:
        raise ValueError("PnP object points must have shape (N>=4, 3)")
    table_camera_positions = []
    world_camera_positions = []
    pnp_errors = []
    frames = []
    for observation in observations:
        image_points = np.asarray(observation.image_points_px, dtype=np.float64)
        if image_points.shape != (len(object_points), 2):
            raise ValueError("Every PnP observation must cover all object points")
        success, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            calibration.matrix,
            calibration.distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            raise RuntimeError(f"PnP failed at aligned frame {observation.aligned_frame}")
        rotation_camera_from_table, _ = cv2.Rodrigues(rvec)
        camera_in_table = -rotation_camera_from_table.T @ tvec.reshape(3)
        projected, _ = cv2.projectPoints(
            object_points, rvec, tvec, calibration.matrix, calibration.distortion
        )
        error = projected[:, 0] - image_points
        # Per-coordinate RMSE matches the convention in the asset report.
        pnp_errors.append(float(np.sqrt(np.mean(error**2))))
        scene.set_frame(observation.aligned_frame)
        camera = scene.data.body(camera_body)
        table_camera_positions.append(camera_in_table)
        world_camera_positions.append(camera.xpos.copy())
        frames.append(int(observation.aligned_frame))
    table_camera_positions = np.asarray(table_camera_positions)
    world_camera_positions = np.asarray(world_camera_positions)
    rotation, translation, residuals = fit_z_up_registration(
        table_camera_positions, world_camera_positions
    )
    return TableRegistration(
        rotation_world_from_table=rotation,
        translation_world_from_table_m=translation,
        camera_positions_table_m=table_camera_positions,
        camera_positions_world_m=world_camera_positions,
        position_residuals_m=residuals,
        pnp_rmse_px=np.asarray(pnp_errors),
        aligned_frames=np.asarray(frames, dtype=np.int64),
    )


def _as_rotation_wxyz(quaternion: np.ndarray) -> Rotation:
    quaternion = np.asarray(quaternion, dtype=np.float64)
    return Rotation.from_quat(quaternion[[1, 2, 3, 0]])


def _wxyz(rotation: Rotation) -> np.ndarray:
    return rotation.as_quat()[[3, 0, 1, 2]]


def _motion_track(scene, body_name: str) -> tuple[np.ndarray, np.ndarray]:
    for name, positions, quaternions, timeline in scene.tracks:
        if name == body_name:
            if timeline != "motion":
                raise ValueError(f"{body_name} is not on the fitted-motion timeline")
            return np.asarray(positions), np.asarray(quaternions)
    raise KeyError(f"Motion body does not exist: {body_name}")


def build_carrot_tracks(
    scene,
    registration: TableRegistration,
    cup_points_xy_m: dict[str, tuple[float, float]],
    initial_local_poses: dict[str, tuple[np.ndarray, np.ndarray]],
    transfers: list[ObjectTransfer],
    initial_cups: dict[str, str],
) -> tuple[
    dict[str, tuple[np.ndarray, np.ndarray]],
    dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
]:
    """Create static cup poses before contact-driven motion is evaluated."""
    frame_count = len(scene.motion_times)
    table_rotation = Rotation.from_matrix(registration.rotation_world_from_table)
    table_translation = registration.translation_world_from_table_m

    def static_world_pose(carrot: str, cup: str) -> tuple[np.ndarray, Rotation]:
        local_position, local_quaternion = initial_local_poses[carrot]
        origin = np.asarray(cup_points_xy_m[initial_cups[carrot]])
        destination = np.asarray(cup_points_xy_m[cup])
        position = np.asarray(local_position, dtype=np.float64).copy()
        position[:2] += destination - origin
        world_position = table_translation + registration.rotation_world_from_table @ position
        world_rotation = table_rotation * _as_rotation_wxyz(local_quaternion)
        return world_position, world_rotation

    cup_poses = {
        carrot: {
            cup: (
                static_world_pose(carrot, cup)[0],
                _wxyz(static_world_pose(carrot, cup)[1]),
            )
            for cup in cup_points_xy_m
        }
        for carrot in initial_local_poses
    }
    tracks = {}
    for carrot in initial_local_poses:
        position, quaternion = cup_poses[carrot][initial_cups[carrot]]
        positions = np.repeat(position[None, :], frame_count, axis=0)
        quaternions = np.repeat(quaternion[None, :], frame_count, axis=0)
        tracks[carrot] = (positions, quaternions)
    return tracks, cup_poses


def load_interaction_trajectory(
    trajectory_path: Path,
    scene,
    carrot_tracks: dict[str, tuple[np.ndarray, np.ndarray]],
    registration: TableRegistration,
) -> None:
    """Load a validated schema-v2 contact trajectory into an unmerged scene."""
    path = Path(trajectory_path)
    with np.load(path, allow_pickle=False) as trajectory:
        if int(trajectory["schema_version"]) != 2:
            raise ValueError(f"Cached interaction is not schema v2: {path}")
        labels = tuple(str(value) for value in trajectory["carrot_labels"])
        expected_labels = tuple(sorted(carrot_tracks))
        if labels != expected_labels:
            raise ValueError(
                f"Cached carrot labels {labels} do not match {expected_labels}"
            )
        np.testing.assert_array_equal(
            trajectory["motion_source_frames"], scene.motion_source_frames
        )
        np.testing.assert_allclose(
            trajectory["motion_times_s"], scene.motion_times, rtol=0.0, atol=1e-9
        )
        np.testing.assert_allclose(
            trajectory["table_rotation_world_from_local"],
            registration.rotation_world_from_table,
            rtol=0.0,
            atol=1e-9,
        )
        np.testing.assert_allclose(
            trajectory["table_translation_world_from_local_m"],
            registration.translation_world_from_table_m,
            rtol=0.0,
            atol=1e-9,
        )
        positions = np.asarray(trajectory["carrot_positions_m"], dtype=np.float64)
        quaternions = np.asarray(
            trajectory["carrot_quaternions_wxyz"], dtype=np.float64
        )
        attached = np.asarray(
            trajectory["carrot_attached_to_right_palm"], dtype=bool
        )
        distances = np.asarray(
            trajectory["right_index_thumb_signed_distances_m"], dtype=np.float64
        )
    expected_frames = len(scene.motion_times)
    if positions.shape != (expected_frames, len(labels), 3):
        raise ValueError("Cached carrot positions have an incompatible shape")
    if quaternions.shape != (expected_frames, len(labels), 4):
        raise ValueError("Cached carrot quaternions have an incompatible shape")
    if attached.shape != (expected_frames, len(labels)):
        raise ValueError("Cached attachment states have an incompatible shape")
    if distances.shape != (expected_frames, len(labels), 2):
        raise ValueError("Cached hand distances have an incompatible shape")
    for index, label in enumerate(labels):
        carrot_tracks[label] = (
            positions[:, index].copy(),
            quaternions[:, index].copy(),
        )
    scene.carrot_attached = {
        label: attached[:, index].copy() for index, label in enumerate(labels)
    }
    scene.carrot_hand_distances = {
        label: distances[:, index].copy() for index, label in enumerate(labels)
    }


def _add_right_hand_contact_proxies(scene, world) -> None:
    tracks = scene.right_hand_contact_tracks
    if tracks is None:
        raise ValueError("Contact-driven carrots require a fitted SMPL-X hand")
    geom_names = {}
    # The video shows the thick marker glove around the phalanges.  Its contact
    # hull is wider than the naked SMPL-X centreline; the exact fitted skin-tip
    # sphere remains smaller and is used independently for release evidence.
    segment_radius = 0.016
    tip_radius = 0.009
    for finger in ("index", "thumb"):
        points = np.asarray(tracks[finger], dtype=np.float64)
        if points.shape != (len(scene.motion_times), 4, 3):
            raise ValueError(f"right {finger} contact track must have shape (F, 4, 3)")
        names = []
        for segment in range(3):
            vector = points[:, segment + 1] - points[:, segment]
            lengths = np.linalg.norm(vector, axis=1)
            if np.any(lengths <= 1e-8):
                raise ValueError(f"right {finger} contains a zero-length segment")
            name = f"right_{finger}_contact_segment_{segment}"
            body = scene._body(
                world,
                f"{name}_body",
                0.5 * (points[:, segment] + points[:, segment + 1]),
                quaternions_aligning_z(vector),
                timeline="motion",
            )
            ET.SubElement(
                body,
                "geom",
                name=name,
                type="capsule",
                size=f"{segment_radius} {lengths[0] / 2}",
                rgba="0 0 0 0",
                group="1",
                contype="2",
                conaffinity="1",
                friction="1.1 0.012 0.002",
            )
            scene.segment_geoms.append((name, lengths / 2, "motion"))
            names.append(name)
        tip_name = f"right_{finger}_contact_tip"
        tip = scene._body(
            world,
            f"{tip_name}_body",
            points[:, -1],
            timeline="motion",
        )
        ET.SubElement(
            tip,
            "geom",
            name=tip_name,
            type="sphere",
            size=str(tip_radius),
            rgba="0 0 0 0",
            group="1",
            contype="2",
            conaffinity="1",
            friction="1.1 0.012 0.002",
        )
        names.append(tip_name)
        geom_names[finger] = tuple(names)
    scene.right_hand_contact_geom_names = geom_names


def _finger_carrot_distance(
    scene, carrot: str, finger: str, *, tip_only: bool = False
) -> tuple[float, tuple[str, str]]:
    finger_geoms = scene.right_hand_contact_geom_names[finger]
    if tip_only:
        finger_geoms = (finger_geoms[-1],)
    carrot_geoms = (
        f"interaction_carrot_{carrot}_collision",
        f"interaction_carrot_{carrot}_leaves_collision",
    )
    best = (np.inf, ("", ""))
    fromto = np.empty(6, dtype=np.float64)
    for finger_name in finger_geoms:
        finger_id = scene.model.geom(finger_name).id
        for carrot_name in carrot_geoms:
            carrot_id = scene.model.geom(carrot_name).id
            distance = float(
                mujoco.mj_geomDistance(
                    scene.model,
                    scene.data,
                    finger_id,
                    carrot_id,
                    1.0,
                    fromto,
                )
            )
            if distance < best[0]:
                best = (distance, (finger_name, carrot_name))
    return best


def _carrot_static_penetration(scene, carrot: str) -> float:
    """Return the worst penetration into table/cups, excluding hands/carrots."""
    collision_names = {
        f"interaction_carrot_{carrot}_collision",
        f"interaction_carrot_{carrot}_leaves_collision",
    }
    worst = 0.0
    for contact in scene.data.contact:
        pair = (
            scene.model.geom(contact.geom1).name,
            scene.model.geom(contact.geom2).name,
        )
        if not collision_names.intersection(pair):
            continue
        if any(
            name
            and (name.startswith("right_") or name.startswith("smplx_collision_"))
            for name in pair
        ):
            continue
        if any(
            name
            and name.startswith("interaction_carrot_")
            and name not in collision_names
            for name in pair
        ):
            continue
        worst = min(worst, float(contact.dist))
    return worst


def resolve_carrot_static_penetrations(
    scene,
    carrot_tracks: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    penetration_tolerance_m: float = 0.0005,
    maximum_lift_m: float = 0.20,
    bisection_iterations: int = 16,
) -> list[dict]:
    """Minimally lift carrot frames that penetrate the static table or cups.

    Playback writes exact fitted/object poses into MuJoCo, so mass and friction
    cannot resolve an overlap by themselves.  This post-process preserves each
    carrot's horizontal hand-guided path and orientation while finding the
    smallest world-Z correction that satisfies the static collision geometry.
    Every native fitted-motion row is checked; no interpolated playback rows are
    invented.
    """
    if penetration_tolerance_m < 0:
        raise ValueError("penetration_tolerance_m must be nonnegative")
    if maximum_lift_m <= 0:
        raise ValueError("maximum_lift_m must be positive")
    if bisection_iterations < 1:
        raise ValueError("bisection_iterations must be positive")
    expected_frames = len(scene.motion_times)
    aligned_indices = np.asarray(scene.aligned_motion_indices, dtype=np.int64)
    if len(aligned_indices) == 0:
        raise ValueError("The scene has no aligned motion indices")
    original_frame = scene.frame
    original_motion_frame = scene.motion_frame
    reports = []
    try:
        for carrot, (positions, quaternions) in sorted(carrot_tracks.items()):
            positions = np.asarray(positions)
            quaternions = np.asarray(quaternions)
            if positions.shape != (expected_frames, 3):
                raise ValueError(
                    f"{carrot} positions must have shape {(expected_frames, 3)}"
                )
            if quaternions.shape != (expected_frames, 4):
                raise ValueError(
                    f"{carrot} quaternions must have shape {(expected_frames, 4)}"
                )
            corrected = 0
            maximum_applied_lift = 0.0
            worst_before = 0.0
            worst_after = 0.0
            pose_changed = np.zeros(expected_frames, dtype=bool)
            if expected_frames > 1:
                pose_changed[1:] = (
                    np.linalg.norm(np.diff(positions, axis=0), axis=1) > 1e-12
                ) | (
                    np.linalg.norm(np.diff(quaternions, axis=0), axis=1) > 1e-12
                )
            starts = np.flatnonzero(pose_changed)
            starts = np.concatenate(([0], starts))
            ends = np.concatenate((starts[1:], [expected_frames]))
            for run_start, run_end in zip(starts, ends):
                motion_frame = int(run_start)
                aligned_frame = int(
                    np.clip(
                        np.searchsorted(
                            aligned_indices, motion_frame, side="right"
                        )
                        - 1,
                        0,
                        len(aligned_indices) - 1,
                    )
                )
                scene.set_frame(aligned_frame, motion_frame=motion_frame)
                before = _carrot_static_penetration(scene, carrot)
                worst_before = min(worst_before, before)
                if before >= -penetration_tolerance_m:
                    continue

                base_z = float(positions[motion_frame, 2])
                lower = 0.0
                upper = max(0.002, -before + penetration_tolerance_m)
                resolved = False
                while upper <= maximum_lift_m + 1e-12:
                    positions[motion_frame, 2] = base_z + upper
                    scene.set_frame(aligned_frame, motion_frame=motion_frame)
                    if _carrot_static_penetration(scene, carrot) >= -penetration_tolerance_m:
                        resolved = True
                        break
                    upper *= 2.0
                if not resolved:
                    positions[motion_frame, 2] = base_z
                    raise ValueError(
                        f"Cannot resolve {carrot} static penetration at motion frame "
                        f"{motion_frame} with at most {maximum_lift_m*1000:.1f} mm lift"
                    )

                upper = min(upper, maximum_lift_m)
                for _ in range(bisection_iterations):
                    middle = 0.5 * (lower + upper)
                    positions[motion_frame, 2] = base_z + middle
                    scene.set_frame(aligned_frame, motion_frame=motion_frame)
                    if _carrot_static_penetration(scene, carrot) < -penetration_tolerance_m:
                        lower = middle
                    else:
                        upper = middle
                # Keep the known-feasible side of the bracket plus a small
                # numerical margin for MuJoCo contact generation.
                lift = min(maximum_lift_m, upper + 1e-5)
                positions[run_start:run_end, 2] = base_z + lift
                scene.set_frame(aligned_frame, motion_frame=motion_frame)
                after = _carrot_static_penetration(scene, carrot)
                if after < -penetration_tolerance_m:
                    raise ValueError(
                        f"{carrot} collision correction remained penetrating at "
                        f"motion frame {motion_frame}: {after*1000:.3f} mm"
                    )
                corrected += int(run_end - run_start)
                maximum_applied_lift = max(maximum_applied_lift, lift)
                worst_after = min(worst_after, after)
            reports.append(
                {
                    "carrot": carrot,
                    "checked_motion_frames": expected_frames,
                    "checked_pose_groups": int(len(starts)),
                    "corrected_motion_frames": corrected,
                    "penetration_tolerance_m": float(penetration_tolerance_m),
                    "maximum_lift_m": float(maximum_applied_lift),
                    "worst_before_m": float(worst_before),
                    "worst_after_m": float(worst_after),
                    "policy": (
                        "minimum world-Z lift with fixed horizontal position and "
                        "orientation"
                    ),
                }
            )
    finally:
        scene.set_frame(original_frame, motion_frame=original_motion_frame)
    return reports


def palm_translation_positions(
    grasp_position: np.ndarray,
    palm_positions: np.ndarray,
    pickup_frame: int,
) -> np.ndarray:
    """Translate an attached object one-to-one with the fitted palm."""
    palm_positions = np.asarray(palm_positions, dtype=np.float64)
    grasp_position = np.asarray(grasp_position, dtype=np.float64)
    if palm_positions.ndim != 2 or palm_positions.shape[1] != 3:
        raise ValueError("palm_positions must have shape (F, 3)")
    if grasp_position.shape != (3,):
        raise ValueError("grasp_position must have shape (3,)")
    if not 0 <= pickup_frame < len(palm_positions):
        raise IndexError("pickup_frame is outside palm_positions")
    return grasp_position + palm_positions - palm_positions[pickup_frame]


def apply_contact_driven_transfers(
    scene,
    carrot_tracks: dict[str, tuple[np.ndarray, np.ndarray]],
    cup_poses: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    transfers: list[ObjectTransfer],
    initial_cups: dict[str, str],
    *,
    contact_tolerance_m: float = 0.008,
    release_threshold_m: float = 0.012,
    release_search_frames: int = 35,
    static_penetration_tolerance_m: float = 0.006,
) -> list[dict]:
    """Attach on dual-finger contact, follow palm translation, then detach."""
    if contact_tolerance_m <= 0 or release_threshold_m <= contact_tolerance_m:
        raise ValueError("contact/release thresholds must define positive hysteresis")
    if release_search_frames < 1:
        raise ValueError("release_search_frames must be positive")
    palm = np.asarray(scene.right_hand_contact_tracks["palm"], dtype=np.float64)
    current_cups = dict(initial_cups)
    last_detach = {carrot: 0 for carrot in carrot_tracks}
    attached = {
        carrot: np.zeros(len(scene.motion_times), dtype=bool) for carrot in carrot_tracks
    }
    distances = {
        carrot: np.full((len(scene.motion_times), 2), np.nan, dtype=np.float64)
        for carrot in carrot_tracks
    }
    reports = []
    for event_index, transfer in enumerate(transfers, start=1):
        print(
            f"[contact {event_index}/{len(transfers)}] fitting carrot "
            f"{transfer.carrot} {transfer.source_cup}->{transfer.target_cup} "
            f"at aligned frame {transfer.pickup_aligned_frame}...",
            flush=True,
        )
        carrot = transfer.carrot
        if current_cups.get(carrot) != transfer.source_cup:
            raise ValueError(
                f"{carrot} is in {current_cups.get(carrot)}, not {transfer.source_cup}"
            )
        if not 0 <= transfer.pickup_aligned_frame < transfer.release_aligned_frame:
            raise ValueError("contact and release frames must increase")
        pickup = int(scene.aligned_motion_indices[transfer.pickup_aligned_frame])
        nominal_release = int(
            scene.aligned_motion_indices[transfer.release_aligned_frame]
        )
        if pickup <= last_detach[carrot]:
            raise ValueError("carrot transfers overlap or are out of order")
        source_position, source_quaternion = cup_poses[carrot][transfer.source_cup]
        target_position, target_quaternion = cup_poses[carrot][transfer.target_cup]
        positions, quaternions = carrot_tracks[carrot]
        search_end_aligned = min(
            transfer.release_aligned_frame + release_search_frames,
            len(scene.session.times) - 1,
        )
        search_end = int(scene.aligned_motion_indices[search_end_aligned])
        positions[last_detach[carrot] : pickup + 1] = source_position
        quaternions[last_detach[carrot] : pickup + 1] = source_quaternion
        positions[pickup] = source_position
        quaternions[pickup] = source_quaternion

        palm_delta_at_release = palm[nominal_release] - palm[pickup]
        endpoint_delta = target_position - source_position - palm_delta_at_release

        source_rotation = _as_rotation_wxyz(source_quaternion)

        def set_grasp_pose(parameters: np.ndarray) -> None:
            translation = np.asarray(parameters[:3], dtype=np.float64)
            rotation_delta = Rotation.from_rotvec(parameters[3:])
            positions[pickup] = source_position + translation
            quaternions[pickup] = _wxyz(rotation_delta * source_rotation)

        def objective(parameters, *, include_release_collision: bool = False):
            parameters = np.asarray(parameters, dtype=np.float64)
            delta = parameters[:3]
            set_grasp_pose(parameters)
            scene.set_frame(
                transfer.pickup_aligned_frame,
                motion_frame=pickup,
            )
            index_distance, _ = _finger_carrot_distance(scene, carrot, "index")
            thumb_distance, _ = _finger_carrot_distance(scene, carrot, "thumb")
            penetration_cost = max(
                0.0, -_carrot_static_penetration(scene, carrot)
            ) ** 2
            if include_release_collision:
                aligned_frame = max(
                    transfer.pickup_aligned_frame,
                    transfer.release_aligned_frame - 2,
                )
                motion_frame = int(scene.aligned_motion_indices[aligned_frame])
                positions[motion_frame] = (
                    source_position
                    + delta
                    + palm[motion_frame]
                    - palm[pickup]
                )
                quaternions[motion_frame] = quaternions[pickup]
                scene.set_frame(aligned_frame, motion_frame=motion_frame)
                penetration_cost += max(
                    0.0, -_carrot_static_penetration(scene, carrot)
                ) ** 2
            target_error = np.asarray(delta) - endpoint_delta
            return float(
                10000.0 * (index_distance**2 + thumb_distance**2)
                + 10000.0 * penetration_cost
                + np.dot(target_error, target_error)
                + 0.1 * np.dot(delta, delta)
                + 0.00005 * np.dot(parameters[3:], parameters[3:])
            )

        def candidate_distances(result) -> dict[str, float]:
            set_grasp_pose(np.asarray(result.x, dtype=np.float64))
            scene.set_frame(transfer.pickup_aligned_frame, motion_frame=pickup)
            return {
                finger: _finger_carrot_distance(scene, carrot, finger)[0]
                for finger in ("index", "thumb")
            }

        def candidate_detach_frame(result) -> int | None:
            parameters = np.asarray(result.x, dtype=np.float64)
            grasp_position_candidate = source_position + parameters[:3]
            grasp_quaternion_candidate = _wxyz(
                Rotation.from_rotvec(parameters[3:]) * source_rotation
            )
            attached_candidate = palm_translation_positions(
                grasp_position_candidate, palm, pickup
            )
            positions[pickup : search_end + 1] = attached_candidate[
                pickup : search_end + 1
            ]
            quaternions[pickup : search_end + 1] = grasp_quaternion_candidate
            consecutive = 0
            first_far = None
            for frame in range(transfer.pickup_aligned_frame, search_end_aligned + 1):
                motion_frame = int(scene.aligned_motion_indices[frame])
                scene.set_frame(frame, motion_frame=motion_frame)
                if (
                    _carrot_static_penetration(scene, carrot)
                    < -static_penetration_tolerance_m
                ):
                    return None
                if frame < transfer.release_aligned_frame:
                    continue
                sample = [
                    _finger_carrot_distance(scene, carrot, finger, tip_only=True)[0]
                    for finger in ("index", "thumb")
                ]
                if all(value > release_threshold_m for value in sample):
                    if consecutive == 0:
                        first_far = frame
                    consecutive += 1
                    if consecutive >= 2:
                        return first_far
                else:
                    consecutive = 0
                    first_far = None
            return None

        def is_feasible_candidate(result) -> bool:
            return all(
                abs(value) <= contact_tolerance_m
                for value in candidate_distances(result).values()
            ) and candidate_detach_frame(result) is not None

        # Preserve the independently estimated in-cup orientation whenever a
        # translation-only correction can reproduce both contacts.  Rotation
        # is fitted only when that stricter model has no feasible solution.
        translation_candidates = []
        for translation_start in (
            np.zeros(3),
            np.clip(endpoint_delta, -0.10, 0.10),
        ):
            result = minimize(
                lambda delta: objective(np.concatenate((delta, np.zeros(3)))),
                translation_start,
                method="Powell",
                bounds=[(-0.10, 0.10)] * 3,
                options={"xtol": 1e-5, "ftol": 1e-9, "maxiter": 180},
            )
            result.x = np.concatenate((result.x, np.zeros(3)))
            translation_candidates.append(result)
        feasible = [
            result
            for result in translation_candidates
            if is_feasible_candidate(result)
        ]
        used_rotation_fit = not feasible
        if feasible:
            optimized = min(feasible, key=lambda item: float(item.fun))
        else:
            rotation_candidates = []
            starts = (
                np.zeros(6),
                np.concatenate((np.clip(endpoint_delta, -0.10, 0.10), np.zeros(3))),
                np.deg2rad([0.0, 0.0, 0.0, 35.0, 0.0, 0.0]),
                np.deg2rad([0.0, 0.0, 0.0, -35.0, 0.0, 0.0]),
                np.deg2rad([0.0, 0.0, 0.0, 0.0, 35.0, 0.0]),
                np.deg2rad([0.0, 0.0, 0.0, 0.0, -35.0, 0.0]),
            )
            # Powell is robust to the non-smooth switch between the body and
            # leaf collision hulls.  Deterministic starts avoid choosing one
            # particular carrot part a priori.
            for initial in starts:
                result = minimize(
                    lambda parameters: objective(
                        parameters, include_release_collision=True
                    ),
                    initial,
                    method="Powell",
                    bounds=[(-0.10, 0.10)] * 3
                    + [(-np.pi / 2, np.pi / 2)] * 3,
                    options={"xtol": 1e-5, "ftol": 1e-9, "maxiter": 240},
                )
                rotation_candidates.append(result)
            feasible = [
                result
                for result in rotation_candidates
                if is_feasible_candidate(result)
            ]
            if not feasible:
                optimized = min(rotation_candidates, key=lambda item: float(item.fun))
            else:
                # Among valid contacts prefer the smallest departure from the
                # reconstructed in-cup orientation.
                optimized = min(
                    feasible,
                    key=lambda item: (
                        float(np.linalg.norm(item.x[3:])),
                        float(item.fun),
                    ),
                )
        grasp_parameters = np.asarray(optimized.x, dtype=np.float64)
        grasp_delta = grasp_parameters[:3]
        grasp_position = source_position + grasp_delta
        grasp_rotation_delta = Rotation.from_rotvec(grasp_parameters[3:])
        grasp_quaternion = _wxyz(grasp_rotation_delta * source_rotation)
        positions[pickup] = grasp_position
        quaternions[pickup] = grasp_quaternion
        scene.set_frame(transfer.pickup_aligned_frame, motion_frame=pickup)
        pickup_distances = {}
        pickup_pairs = {}
        for finger in ("index", "thumb"):
            pickup_distances[finger], pickup_pairs[finger] = _finger_carrot_distance(
                scene, carrot, finger
            )
        if any(abs(value) > contact_tolerance_m for value in pickup_distances.values()):
            raise ValueError(
                f"Could not reproduce dual-finger {carrot} contact at aligned frame "
                f"{transfer.pickup_aligned_frame}: {pickup_distances}"
            )

        attached_positions = palm_translation_positions(grasp_position, palm, pickup)
        positions[pickup : search_end + 1] = attached_positions[
            pickup : search_end + 1
        ]
        quaternions[pickup : search_end + 1] = grasp_quaternion

        detach_aligned = None
        release_samples = []
        consecutive = 0
        first_far = None
        for frame in range(transfer.release_aligned_frame, search_end_aligned + 1):
            motion_frame = int(scene.aligned_motion_indices[frame])
            scene.set_frame(frame, motion_frame=motion_frame)
            sample = {}
            for finger_index, finger in enumerate(("index", "thumb")):
                sample[finger], _ = _finger_carrot_distance(
                    scene, carrot, finger, tip_only=True
                )
                distances[carrot][motion_frame, finger_index] = sample[finger]
            release_samples.append({"aligned_frame": frame, **sample})
            if all(sample[finger] > release_threshold_m for finger in ("index", "thumb")):
                if consecutive == 0:
                    first_far = frame
                consecutive += 1
                if consecutive >= 2:
                    detach_aligned = first_far
                    break
            else:
                consecutive = 0
                first_far = None
        if detach_aligned is None:
            raise ValueError(
                f"{carrot} did not clear both fingers by {search_end_aligned}; "
                f"increase the evidence window only after reviewing the video"
            )
        detach = int(scene.aligned_motion_indices[detach_aligned])
        attached[carrot][pickup:detach] = True
        for motion_frame in range(pickup, detach):
            scene.set_frame(
                int(np.searchsorted(scene.aligned_motion_indices, motion_frame)),
                motion_frame=motion_frame,
            )
            for finger_index, finger in enumerate(("index", "thumb")):
                distances[carrot][motion_frame, finger_index], _ = (
                    _finger_carrot_distance(scene, carrot, finger, tip_only=True)
                )
        before_capture = positions[detach].copy()
        positions[detach:] = target_position
        quaternions[detach:] = target_quaternion
        current_cups[carrot] = transfer.target_cup
        last_detach[carrot] = detach
        reports.append(
            {
                **asdict(transfer),
                "motion_policy": "carrot centre inherits the right-palm translation one-to-one while dual-finger contact is active",
                "pickup_motion_frame": pickup,
                "detach_aligned_frame": detach_aligned,
                "detach_motion_frame": detach,
                "pickup_time_s": float(scene.session.times[transfer.pickup_aligned_frame]),
                "detach_time_s": float(scene.session.times[detach_aligned]),
                "pickup_motive_source_frame": int(scene.motion_source_frames[pickup]),
                "detach_motive_source_frame": int(scene.motion_source_frames[detach]),
                "pickup_signed_distances_m": pickup_distances,
                "pickup_contact_geom_pairs": pickup_pairs,
                "contact_tolerance_m": contact_tolerance_m,
                "release_threshold_m": release_threshold_m,
                "static_penetration_tolerance_m": static_penetration_tolerance_m,
                "grasp_translation_correction_m": grasp_delta.tolist(),
                "grasp_rotation_correction_rotvec_rad": grasp_parameters[3:].tolist(),
                "grasp_quaternion_world_wxyz": grasp_quaternion.tolist(),
                "used_rotation_contact_fit": used_rotation_fit,
                "cup_capture_translation_m": float(
                    np.linalg.norm(before_capture - target_position)
                ),
                "release_distance_samples": release_samples,
            }
        )
        print(
            f"[contact {event_index}/{len(transfers)}] accepted: "
            f"index={pickup_distances['index']*1000:.2f} mm, "
            f"thumb={pickup_distances['thumb']*1000:.2f} mm, "
            f"detach={detach_aligned}",
            flush=True,
        )
    scene.carrot_attached = attached
    scene.carrot_hand_distances = distances
    return reports


def add_tabletop_interaction(
    scene,
    source_scene_xml: Path,
    registration: TableRegistration,
    carrot_tracks: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Merge the reconstructed table/cups and animated carrots into a scene."""
    source_path = Path(source_scene_xml).resolve()
    source = ET.parse(source_path).getroot()
    source_assets = source.find("asset")
    target_assets = scene.xml.find("asset")
    if source_assets is None or target_assets is None:
        raise ValueError("Source and target MJCF must both contain asset sections")
    required_assets = {
        "cup_mesh",
        "carrot_root_mesh",
        "carrot_leaves_mesh",
        "table_white",
        "leg_white",
        "cup_grey",
        "carrot_root",
        "carrot_leaves",
    }
    for element in source_assets:
        if element.get("name") not in required_assets:
            continue
        copied = copy.deepcopy(element)
        if copied.tag == "mesh":
            copied.set("file", str((source_path.parent / copied.get("file")).resolve()))
        target_assets.append(copied)

    world = scene.xml.find("worldbody")
    source_world = source.find("worldbody")
    if world is None or source_world is None:
        raise ValueError("Source and target MJCF must both contain worldbody sections")
    table_rotation = Rotation.from_matrix(registration.rotation_world_from_table)
    table_root = ET.SubElement(
        world,
        "body",
        name="reconstructed_table_1210",
        pos=values(registration.translation_world_from_table_m),
        quat=values(_wxyz(table_rotation)),
    )
    for geom_name in (
        "tabletop",
        "leg_near_right",
        "leg_near_left",
        "leg_far_right",
        "leg_far_left",
    ):
        geom = source_world.find(f"geom[@name='{geom_name}']")
        if geom is None:
            raise KeyError(f"Source tabletop geom is missing: {geom_name}")
        table_root.append(copy.deepcopy(geom))
    for label in "ABCDEF":
        cup = source_world.find(f"body[@name='cup_{label}']")
        if cup is None:
            raise KeyError(f"Source cup body is missing: {label}")
        table_root.append(copy.deepcopy(cup))

    carrot_sources = {
        label: source_world.find(f"body[@name='carrot_{label}']") for label in carrot_tracks
    }
    for label, (positions, quaternions) in carrot_tracks.items():
        source_body = carrot_sources[label]
        if source_body is None:
            raise KeyError(f"Source carrot body is missing: {label}")
        body_name = f"interaction_carrot_{label}"
        joint_name = f"interaction_carrot_{label}_free"
        body = ET.SubElement(
            world,
            "body",
            name=body_name,
            pos=values(positions[0]),
            quat=values(quaternions[0]),
        )
        ET.SubElement(
            body, "joint", name=joint_name, type="free", damping="0.035"
        )
        ET.SubElement(
            body,
            "inertial",
            pos="0 0 0.0675",
            mass="0.060",
            diaginertia="0.00010 0.00010 0.00002",
        )
        scene.free_joint_tracks.append(
            (joint_name, positions, quaternions, "motion", body_name)
        )
        for geom in source_body.findall("geom"):
            copied = copy.deepcopy(geom)
            if copied.get("name"):
                copied.set("name", f"interaction_{copied.get('name')}")
            # The free body keeps the source 60 g collision mass.  set_frame
            # writes its exact trajectory qpos before collision evaluation.
            body.append(copied)

    _add_right_hand_contact_proxies(scene, world)

    floor = world.find("geom[@name='floor']")
    if floor is not None:
        floor.set("pos", values([0.0, 0.0, registration.translation_world_from_table_m[2]]))
    scene.recompile_model()
    scene.set_frame(scene.frame, motion_frame=scene.motion_frame)
    scene.table_registration = registration
    scene.carrot_tracks = carrot_tracks
    scene.label += " + table/cups/carrot interaction"


def validate_transfer_collisions(
    scene,
    transfers: list[ObjectTransfer],
    penetration_tolerance_m: float = 0.006,
    *,
    strict: bool = True,
) -> list[dict]:
    """Check every aligned transfer frame against cup/table collision proxies."""
    if penetration_tolerance_m < 0:
        raise ValueError("penetration_tolerance_m must be nonnegative")
    original_frame = scene.frame
    original_motion_frame = scene.motion_frame
    results = []
    try:
        for transfer in transfers:
            collision_names = {
                f"interaction_carrot_{transfer.carrot}_collision",
                f"interaction_carrot_{transfer.carrot}_leaves_collision",
            }
            worst_distance = 0.0
            worst_frame = None
            worst_pair = None
            for frame in range(
                transfer.pickup_aligned_frame,
                min(
                    transfer.release_aligned_frame + 21,
                    len(scene.session.times),
                ),
            ):
                scene.set_frame(frame)
                for contact in scene.data.contact:
                    pair = (
                        scene.model.geom(contact.geom1).name,
                        scene.model.geom(contact.geom2).name,
                    )
                    if any(
                        name
                        and (
                            name.startswith("right_")
                            or name.startswith("smplx_collision_")
                        )
                        for name in pair
                    ):
                        continue
                    other_carrot = any(
                        name
                        and name.startswith("interaction_carrot_")
                        and name not in collision_names
                        for name in pair
                    )
                    if other_carrot:
                        continue
                    if collision_names.intersection(pair) and contact.dist < worst_distance:
                        worst_distance = float(contact.dist)
                        worst_frame = frame
                        worst_pair = pair
            result = {
                "carrot": transfer.carrot,
                "source_cup": transfer.source_cup,
                "target_cup": transfer.target_cup,
                "worst_signed_distance_m": worst_distance,
                "worst_aligned_frame": worst_frame,
                "worst_geom_pair": worst_pair,
                "penetration_tolerance_m": float(penetration_tolerance_m),
                "passed": worst_distance >= -penetration_tolerance_m,
            }
            results.append(result)
            if strict and not result["passed"]:
                raise ValueError(
                    f"{transfer.carrot} {transfer.source_cup}->{transfer.target_cup} "
                    f"penetrates {worst_pair} by {-worst_distance*1000:.2f} mm "
                    f"at aligned frame {worst_frame}"
                )
    finally:
        scene.set_frame(original_frame, motion_frame=original_motion_frame)
    return results


def save_interaction_artifacts(
    output_directory: Path,
    scene,
    registration: TableRegistration,
    carrot_tracks: dict[str, tuple[np.ndarray, np.ndarray]],
    events: list[dict],
    collision_validation: list[dict],
    provenance: dict,
) -> tuple[Path, Path]:
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    trajectory_path = output / "interaction_trajectory_1210.npz"
    labels = tuple(sorted(carrot_tracks))
    np.savez_compressed(
        trajectory_path,
        schema_version=np.int64(2),
        coordinate_system=np.asarray("paired_motive_world"),
        carrot_labels=np.asarray(labels),
        motion_times_s=np.asarray(scene.motion_times, dtype=np.float64),
        motion_source_frames=np.asarray(scene.motion_source_frames, dtype=np.int64),
        carrot_positions_m=np.stack([carrot_tracks[label][0] for label in labels], axis=1),
        carrot_quaternions_wxyz=np.stack(
            [carrot_tracks[label][1] for label in labels], axis=1
        ),
        table_rotation_world_from_local=registration.rotation_world_from_table,
        table_translation_world_from_local_m=registration.translation_world_from_table_m,
        carrot_attached_to_right_palm=np.stack(
            [scene.carrot_attached[label] for label in labels], axis=1
        ),
        right_index_thumb_signed_distances_m=np.stack(
            [scene.carrot_hand_distances[label] for label in labels], axis=1
        ),
    )
    report = {
        "schema_version": 2,
        "purpose": "1210 SMPL-X plus reconstructed table/cups and video-timed carrot transfers",
        "provenance": provenance,
        "table_registration": registration.report(),
        "events": events,
        "collision_validation": collision_validation,
        "trajectory": str(trajectory_path.resolve()),
        "limitations": [
            "Motive/Neon clock agreement is assumed and remains independently unverified.",
            "Factory intrinsics support PnP, but the worn camera-to-head transform is not surveyed.",
            "Table registration therefore uses camera centres and a Z-up yaw model, not nominal optical orientation.",
            "Pickup/release frames are manually read from the aligned video and are not force/contact measurements.",
            "Video labels define contact/release evidence windows; MuJoCo signed geometry distances decide attachment and detachment within those windows.",
            "While attached, each carrot centre inherits right-palm translation one-to-one and retains its grasp orientation; no wrist-relative lift/lower interpolation is used.",
            "After dual-finger clearance, the known video-confirmed target cup pose captures the carrot; the reported cup-capture translation exposes disagreement between fitted hand displacement and the reconstructed cup.",
            "Cup dimensions, carrot geometry and inserted poses retain their earlier monocular uncertainty.",
        ],
    }
    report_path = output / "interaction_scene_1210_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return trajectory_path, report_path
