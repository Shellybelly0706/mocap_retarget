"""Prepare camera and marker measurements without task-specific scene assumptions."""
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from common.camera.calibration import SceneCameraCalibration, load_recording_camera_calibration
from preprocessing.alignment.recording import file_sha256
from preprocessing.markers.mount import reconstruct_marker_poses
from preprocessing.neon.imu import sample_camera_gyro_steps, sample_native_imu
from preprocessing.optitrack.csv import load_csv_export

@dataclass(frozen=True)
class RecordingMeasurements:
    recording: Path
    session: Path
    video: Path
    frames: np.ndarray
    timestamps: np.ndarray
    raw_names: list[str]
    raw_points: np.ndarray
    measured_mount: dict
    measured_report: dict
    motive_mount: dict
    motive_report: dict
    imu_rotations: np.ndarray | None
    gyro_steps: np.ndarray | None
    calibration: SceneCameraCalibration


def _mount_points(motion, group):
    names, points = motion.point_groups[group]
    selected = [i for i, name in enumerate(names) if name.startswith('RigidBody_Neon:')]
    return points[:, selected], [names[i] for i in selected]


def prepare_recording(recording, session, *, kalman_fusion=False, comparisons=True):
    recording, session = Path(recording).resolve(), Path(session).resolve()
    if (session / 'INCOMPLETE').exists():
        raise ValueError('Incomplete global-time preprocessing')
    alignment = json.loads((session / 'alignment.json').read_text())
    video = Path(alignment['sources']['neon_video']['path']).resolve()
    if video.parent != recording:
        raise ValueError('Aligned session belongs to another Neon recording')
    for source in alignment['sources'].values():
        if file_sha256(Path(source['path'])) != source['sha256']:
            raise ValueError('Preprocessing input changed')
    with (session / 'frame_alignment.csv').open() as stream:
        mapping = list(csv.DictReader(stream))
    frames = np.array([int(row['neon_source_frame']) for row in mapping], dtype=np.int64)
    timestamps = np.array([int(row['timestamp_ns']) for row in mapping], dtype=np.int64)
    native_timestamps = np.fromfile(video.with_suffix('.time'), dtype='<i8')
    if not np.array_equal(native_timestamps[frames], timestamps):
        raise ValueError('Authoritative timestamp mapping differs from native source')

    motion = load_csv_export(session / 'mocap_aligned.csv')
    raw_names, raw_points = motion.point_groups['Marker']
    measured, measured_report, motive, motive_report = {}, {}, {}, {}
    imu = gyro = None
    if comparisons:
        # Legacy streams are diagnostic only. Never synthesize a missing sensor.
        try:
            measured_points, measured_names = _mount_points(motion, 'Marker')
            measured, measured_report = reconstruct_marker_poses(measured_points, measured_names)
            motive_points, motive_names = _mount_points(motion, 'Rigid Body Marker')
            motive, motive_report = reconstruct_marker_poses(motive_points, motive_names, point_group='Rigid Body Marker')
            if measured_report['marker_mapping'] != motive_report['marker_mapping']:
                raise ValueError('Measured and reconstructed mount identities disagree')
            imu = sample_native_imu(recording, timestamps).rotations
            if kalman_fusion:
                gyro = sample_camera_gyro_steps(recording, timestamps)
        except (FileNotFoundError, ValueError, SyntaxError) as error:
            motive_report = dict(unavailable=str(error))
            imu = gyro = None
    calibration = load_recording_camera_calibration(recording)
    return RecordingMeasurements(recording, session, video, frames, timestamps, raw_names, raw_points,
        measured, measured_report, motive, motive_report, imu, gyro, calibration)
