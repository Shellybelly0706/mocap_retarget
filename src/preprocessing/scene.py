"""Prepare aligned, geometry-checked measurements for scene reconstruction."""

import csv
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from common.camera.calibration import SceneCameraCalibration, load_recording_camera_calibration
from common.camera.projection import RectifiedView
from common.video import read_video_frame
from preprocessing.alignment.recording import file_sha256
from preprocessing.markers.mount import reconstruct_marker_poses
from preprocessing.neon.apriltag import AprilTag52Detector
from preprocessing.neon.imu import sample_camera_gyro_steps, sample_native_imu
from preprocessing.neon.rgb_tag_tracking import fuse_tag_observations
from preprocessing.neon.table_outline import observe_table
from preprocessing.optitrack.csv import load_csv_export


@dataclass(frozen=True)
class SceneMeasurements:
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
    imu_rotations: np.ndarray
    gyro_steps: np.ndarray | None
    calibration: SceneCameraCalibration
    table_outlines: np.ndarray
    decoded_tags: list
    image_tags: list
    tag_sources: np.ndarray
    tag_scores: np.ndarray


def _mount_points(motion, group):
    names, points = motion.point_groups[group]
    selected = [i for i, name in enumerate(names) if name.startswith('RigidBody_Neon:')]
    return points[:, selected], [names[i] for i in selected]


def _observe_video(video, frames, calibration):
    view = RectifiedView(calibration)
    outlines = np.full((len(frames), 4, 2), np.nan)
    decoded = []
    with AprilTag52Detector() as detector:
        capture = cv2.VideoCapture(str(video))
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frames[0]))
        state = {'index': int(frames[0]) - 1}
        try:
            for i, source in enumerate(frames):
                image = read_video_frame(capture, int(source), state)
                tags = detector.detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
                decoded.append(tags)
                cube_tags = [tag['corners'] for tag in tags if tag['id'] < 4]
                seed = view.pixels(np.concatenate(cube_tags)).mean(axis=0) if cube_tags else None
                outline = observe_table(view.image(image), seed)
                if outline.quad is not None:
                    outlines[i] = outline.quad
                if i % 100 == 0:
                    print(f'Detecting image observations {i}/{len(frames)}', flush=True)
        finally:
            capture.release()
    return decoded, outlines


def prepare_scene(recording, session, *, kalman_fusion=False):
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
    measured_points, measured_names = _mount_points(motion, 'Marker')
    measured, measured_report = reconstruct_marker_poses(measured_points, measured_names)
    motive_points, motive_names = _mount_points(motion, 'Rigid Body Marker')
    motive, motive_report = reconstruct_marker_poses(motive_points, motive_names, point_group='Rigid Body Marker')
    if measured_report['marker_mapping'] != motive_report['marker_mapping']:
        raise ValueError('Measured and Motive-reconstructed marker identity mappings disagree')
    raw_names, raw_points = motion.point_groups['Marker']
    imu = sample_native_imu(recording, timestamps)
    gyro = sample_camera_gyro_steps(recording, timestamps) if kalman_fusion else None
    calibration = load_recording_camera_calibration(recording)
    decoded, outlines = _observe_video(video, frames, calibration)
    tags, sources, scores = fuse_tag_observations(video, frames, decoded)
    return SceneMeasurements(recording, session, video, frames, timestamps, raw_names, raw_points,
        measured, measured_report, motive, motive_report, imu.rotations, gyro, calibration,
        outlines, decoded, tags, sources, scores)
