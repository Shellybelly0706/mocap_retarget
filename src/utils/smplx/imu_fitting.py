"""Gravity-referenced Neon head tilt on the unchanged source-marker timeline.

No head/world registration is learned from a fitted head. Only pitch/roll are
constrained; magnetic yaw and optical-head translation remain independent.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from utils.markers.layout_io import sha256_file
from utils.neon.imu import camera_to_imu, imu_pose_in_cad, sample_native_imu
from utils.optitrack.csv import load_csv_export
from utils.paths import ASSETS_DIR
from utils.smplx.fitted import register_fitted_world
from utils.smplx.models import SMPLX_TO_MUJOCO
from utils.synchronization.motive_motion import parse_motive_start_time


@dataclass(frozen=True)
class HeadImuConstraint:
    up_in_head: np.ndarray
    timestamps_ns: np.ndarray
    source_left: np.ndarray
    source_right: np.ndarray
    rotation_head_from_imu: np.ndarray
    imu_rotations: np.ndarray
    report: dict


def nominal_head_from_imu():
    """Fixed nominal worn alignment; never estimated from the fitted head.

    Head/SMPL-X bind: +X left, +Y up, +Z forward. Module: +X right,
    +Y forward, +Z up. Camera's 12-degree downward optical tilt is already
    included in the documented camera-to-IMU/CAD chain, exactly once.
    """
    camera = json.loads((ASSETS_DIR / "neon/geometry.json").read_text())["camera_reference"]
    _, rotation = imu_pose_in_cad(camera["position_cad_m"], camera["rotation_cad_from_opencv"])
    return rotation


def imu_up_in_head(imu_rotations, head_from_imu):
    up_in_imu = np.asarray(imu_rotations).transpose(0, 2, 1) @ np.array([0., 0., 1.])
    return up_in_imu @ np.asarray(head_from_imu).T


def prepare_head_imu(observations, session_directory: Path) -> HeadImuConstraint:
    """Sample native IMU at exact CSV source timestamps, verified against pairing."""
    session = Path(session_directory)
    alignment_path = session / "alignment.json"
    mapping_path = session / "frame_alignment.csv"
    alignment = json.loads(alignment_path.read_text())
    if alignment.get("clock_correction_ns") != 0:
        raise ValueError("IMU fitter requires an explicit unchanged global-time alignment")
    source = alignment["sources"]["motive_csv"]
    csv_path = Path(source["path"])
    c3d_path = Path(observations.report["source_c3d"])
    if csv_path.stem != c3d_path.stem:
        raise ValueError("IMU session belongs to a different source take; use --imu-session or --no-imu")
    if sha256_file(csv_path) != source["sha256"]:
        raise ValueError("Source Motive CSV changed after alignment")
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = [next(reader) for _ in range(7)]
        rows = [row for row in reader if row and row[0].strip()]
    metadata = dict(zip(header[0][::2], header[0][1::2]))
    start = parse_motive_start_time(metadata["Capture Start Time"], alignment["motive_timezone"])
    source_ns = start + np.array([round(float(row[1]) * 1e9) for row in rows], dtype=np.int64)
    frame_ids = np.array([int(row[0]) for row in rows], dtype=np.int64)
    if len(rows) != observations.report["source_frame_count"] or not np.array_equal(
        frame_ids[observations.rows], observations.frame_numbers
    ):
        raise ValueError("C3D and original CSV source rows/frame IDs differ")
    with mapping_path.open(newline="") as stream:
        mapping = list(csv.DictReader(stream))
    for row in mapping:
        i = int(row["mocap_source_row"])
        if source_ns[i] != int(row["mocap_timestamp_ns"]) or frame_ids[i] != int(row["mocap_source_frame"]):
            raise ValueError("Source timestamps do not reproduce the authoritative paired mapping")
    # Validate that the selected C3D and CSV observations actually describe the
    # same physical samples, rather than trusting filenames alone.
    motion = load_csv_export(csv_path)
    names, positions = motion.point_groups["Bone Marker"]
    rotation, _, median, p95 = register_fitted_world(
        observations.all_positions @ SMPLX_TO_MUJOCO.T, observations.all_labels,
        positions[observations.rows], [s.rsplit(":", 1)[-1] for s in names],
    )
    if not np.allclose(rotation @ [0., 0., 1.], [0., 0., 1.], atol=np.sin(np.deg2rad(1))):
        raise ValueError("C3D and CSV up axes disagree; cannot apply a gravity-referenced head prior")
    timestamps = source_ns[observations.rows]
    native_dir = Path(alignment["sources"]["neon_video"]["path"]).parent
    sampled = sample_native_imu(native_dir, timestamps)
    mount = nominal_head_from_imu()
    up = imu_up_in_head(sampled.rotations, mount)
    camera_to_module, _ = camera_to_imu()
    face_forward = sampled.rotations @ [0., 1., 0.]
    camera_forward = sampled.rotations @ camera_to_module[:, 2]
    report = {
        "enabled": True,
        "method": "absolute gravity tilt; fixed nominal head-from-IMU axes, no fitted tilt offset or magnetic-yaw constraint",
        "session": str(session.resolve()), "alignment_sha256": sha256_file(alignment_path),
        "mapping_sha256": sha256_file(mapping_path), "source_csv_sha256": source["sha256"],
        "clock_policy": alignment["clock_assumption"], "clock_correction_ns": 0,
        "sampling": "SLERP native module quaternions at original CSV Frame/Time timestamps; pairing unchanged",
        "sampled_imu": sampled.report,
        "rotation_head_from_imu": mount.tolist(),
        "source_registration_median_mm": median*1000, "source_registration_p95_mm": p95*1000,
        "face_elevation_deg": np.rad2deg(np.arcsin(np.clip(face_forward[:, 2], -1, 1))).tolist(),
        "camera_elevation_deg": np.rad2deg(np.arcsin(np.clip(camera_forward[:, 2], -1, 1))).tolist(),
        "limitations": "Gravity/up axes assumed aligned. IMU orientation/factory axes are used as baseline; worn head-module mount is nominal, not surveyed. No position from IMU; clock agreement remains unverified.",
    }
    return HeadImuConstraint(up, timestamps, sampled.source_left, sampled.source_right,
                             mount, sampled.rotations, report)
