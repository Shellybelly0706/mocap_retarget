"""Mounted camera, glasses and native IMU trajectories for any paired recording."""
from dataclasses import asdict
import numpy as np
from scipy.spatial.transform import Rotation
from common.camera.mount import mount_reference
from preprocessing.neon.imu import camera_to_imu
from reconstruction.camera.attitude_filter import AttitudeNoise, filter_mounted_attitude
from reconstruction.camera.mounted import finalize_mounted_motion

def reconstruct_camera(measurements):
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


