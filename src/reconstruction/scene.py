"""Build camera, glasses and cube trajectories from prepared measurements."""

from dataclasses import asdict
import json

import numpy as np
from scipy.spatial.transform import Rotation

from common.camera.mount import mount_reference
from common.camera.projection import RectifiedView, match_quad, project, table_corners
from common.scene.geometry import TABLE_REFERENCE, cube_tag_references
from preprocessing.neon.imu import camera_to_imu
from reconstruction.camera.attitude_filter import AttitudeNoise, filter_mounted_attitude
from reconstruction.camera.mounted import finalize_mounted_motion
from reconstruction.objects.cube_pose import reconstruct_cubes
from reconstruction.objects.initial_layout import known_layout_replay, seed_world_holds
from reconstruction.objects.processing import tracking_layer


def _camera_trajectories(measurements):
    measured = measurements.measured_mount
    mount = measurements.motive_mount.copy()
    motion, gaps = finalize_mounted_motion(
        mount, measured['mocap_raw_markers'], measurements.raw_names, measurements.raw_points,
        measurements.timestamps, measurements.motive_report['marker_mapping'], measured_valid=measured['mocap_pose_valid'])
    mount.update(motion)
    mount.pop('mocap_raw_markers')
    mount['mocap_reconstructed_marker_valid'] = mount.pop('mocap_marker_valid')
    camera, valid = mount['mocap_camera'], mount['mocap_pose_valid']
    imu = measurements.imu_rotations
    imu_from_camera = np.eye(4)
    imu_from_camera[:3, :3], imu_from_camera[:3, 3] = camera_to_imu()
    world_from_imu = camera @ np.linalg.inv(imu_from_camera)
    initial = np.flatnonzero(mount['mocap_pose_source_code'][:30] == 3)
    if len(initial) < 3:
        raise ValueError('Insufficient initial mounted poses for a labelled native-IMU baseline')
    registration = Rotation.from_matrix(world_from_imu[initial, :3, :3] @ imu[initial].transpose(0, 2, 1)).mean().as_matrix()
    imu_camera = np.full_like(camera, np.nan)
    imu_camera[valid] = np.eye(4)
    imu_camera[valid, :3, :3] = registration @ imu[valid] @ imu_from_camera[:3, :3]
    imu_camera[valid, :3, 3] = camera[valid, :3, 3]
    difference = np.full(len(camera), np.nan)
    difference[valid] = np.degrees(Rotation.from_matrix(camera[valid, :3, :3] @ imu_camera[valid, :3, :3].transpose(0, 2, 1)).magnitude())
    arrays = dict(**mount, world_camera=imu_camera, imu_native=imu, position_source=valid.astype(np.uint8),
        imu_mocap_angle_deg=difference, mocap_camera_measured=measured['mocap_camera'],
        mocap_glasses_measured=measured['mocap_glasses'], mocap_measured_pose_valid=measured['mocap_pose_valid'],
        mocap_measured_marker_fit_residual_m=measured['mocap_marker_fit_residual_m'],
        mocap_raw_markers=measured['mocap_raw_markers'], mocap_raw_marker_valid=measured['mocap_marker_valid'])
    reports = dict(glass_head_reconstruction=gaps, mounted_glasses=measurements.motive_report,
        measured_marker_diagnostic=measurements.measured_report,
        calibration=dict(initial_calibration_source_frame_limit=30, mount_registration_rows=initial.tolist(),
            rotation_global_from_native_imu_world=registration.tolist(),
            source='Fixed initial geometry-validated mounted-mocap registration; native quaternion baseline only'))
    if measurements.gyro_steps is not None:
        noise = AttitudeNoise()
        filtered, attitude, bias, gain = filter_mounted_attitude(camera, mount['mocap_pose_source_code'] == 3,
            measurements.gyro_steps, measurements.timestamps, noise)
        _, _, cad_camera = mount_reference()
        arrays.update(kalman_camera=filtered, kalman_glasses=filtered @ np.linalg.inv(cad_camera),
            kalman_rotation=attitude, kalman_gyro_bias_deg_s=bias, kalman_attitude_gain=gain)
        reports['kalman_fusion'] = dict(method='Multiplicative error-state Kalman attitude filter',
            measurement='Existing mounted camera orientation, including offline head-marker gap estimates',
            prediction='Native Neon gyro increments in camera axes with estimated gyro bias',
            position='Existing mounted camera translation', noise_assumptions=asdict(noise))
    return arrays, reports


def _match_table_outlines(outlines, camera, corners, matrix):
    matched = np.full_like(outlines, np.nan)
    usable = np.isfinite(outlines).all(axis=(1, 2)) & np.isfinite(camera).all(axis=(1, 2))
    for row in np.flatnonzero(usable):
        predicted = project(corners, camera[row], matrix)
        if np.isfinite(predicted).all():
            matched[row] = match_quad(outlines[row], predicted)
    return matched


def reconstruct_scene(measurements, target_layout):
    arrays, reports = _camera_trajectories(measurements)
    table = np.array(json.loads(TABLE_REFERENCE.read_text())['T_global_from_table'])
    camera = arrays['mocap_camera']
    calibration = measurements.calibration
    refs = cube_tag_references()
    edges = np.array([ref['cube_edge_m'] for ref in refs])
    prints = np.array([ref['printed_pattern_width_m'] for ref in refs])
    no_pose = np.full_like(camera, np.nan)
    points = [i for i, name in enumerate(measurements.raw_names) if name.startswith(('Skeleton_Wen:', 'RigidBody_Neon:'))]
    arrays.update(timestamp_ns=measurements.timestamps, source_video_frames=measurements.frames,
        raw_markers=measurements.raw_points[:, points], raw_marker_names=np.array([measurements.raw_names[i] for i in points]),
        table_quad=_match_table_outlines(measurements.table_outlines, camera, table_corners(table), RectifiedView(calibration).matrix))

    def estimate_cubes(tags, poses, max_hamming):
        return reconstruct_cubes(tags, poses, no_pose, calibration.matrix, calibration.distortion,
            table, edges, boundary_reference=refs, max_hamming=max_hamming)

    cube, raw, valid, _, _, _ = estimate_cubes(measurements.decoded_tags, camera, 1)
    imu_cube, imu_raw, imu_valid, _, imu_correction, _ = estimate_cubes(measurements.decoded_tags, arrays['world_camera'], 1)
    initial, layout_report = known_layout_replay(arrays, measurements.decoded_tags, calibration, table, target_layout)
    fused, fused_raw, fused_valid, _, correction, cube_report = estimate_cubes(measurements.image_tags, camera, 0)
    arrays.update(initial, world_cube=imu_cube, world_cube_raw=imu_raw, cube_valid=imu_valid,
        cube_held=~imu_valid, cube_support_correction_m=imu_correction,
        mocap_cube_decoded=cube, mocap_cube_decoded_raw=raw, mocap_cube_decoded_valid=valid,
        mocap_cube=seed_world_holds(fused, fused_valid, initial['cube_initial_pose']), mocap_cube_raw=fused_raw,
        mocap_cube_valid=fused_valid, mocap_cube_support_correction_m=correction,
        mocap_cube_rgb_sources=measurements.tag_sources, mocap_cube_rgb_scores=measurements.tag_scores)
    object_arrays, object_report = tracking_layer(arrays, measurements.image_tags, calibration, table, edges)
    arrays.update(object_arrays)
    reports.update(cube_layout_prior=layout_report, cube_edges_m=edges, cube_printed_widths_m=prints,
        marker_names=arrays['raw_marker_names'], cube_report=cube_report, mocap_cube_report=cube_report,
        object_tracking=object_report, rgb_fusion=dict(method='Fresh decodes and bidirectional RGB patch tracking before cube PnP',
            camera_pose='mocap', camera_changed=False, timestamps_changed=False,
            counts={str(k): np.sum(measurements.tag_sources == k, axis=0).tolist() for k in range(3)}))
    return arrays, reports
