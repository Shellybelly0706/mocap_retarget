"""Vision-calibrated camera trajectory and optional offline sensor diagnostics."""
from dataclasses import asdict
import numpy as np
from scipy.spatial.transform import Rotation
from common.camera.mount import mount_reference
from preprocessing.neon.imu import camera_to_imu
from reconstruction.camera.attitude_filter import AttitudeNoise, filter_from_reference
from reconstruction.camera.mounted import finalize_mounted_motion
from preprocessing.head_markers import HEAD, head_tracks, mount_candidates


def reference_frames(measurements, direct):
    """Apply the mount consistency checks before selecting a chronological reference."""
    measured = measurements.measured_mount
    labels = {name.rsplit(':', 1)[-1] for name in measurements.raw_names}
    head = None
    if labels.intersection(HEAD):
        head = head_tracks(measurements.raw_names, measurements.raw_points)
        head, accepted = mount_candidates(head, measured)
    else:
        # A mount-only camera capture has no way to check the cluster against the head.
        accepted = measured['mocap_marker_fit_residual_m'].max(axis=1) <= .0015
    trusted = direct & accepted
    selected = np.flatnonzero(trusted)[:30]
    if len(selected) < 3:
        raise ValueError('Need at least three reliable direct glasses and IMU reference frames')
    return head, trusted, selected


def reconstruct_camera(measurements, profile):
    """Build the primary head-driven trajectory independently of optional comparisons."""
    from preprocessing.vision_calibration import bind_vision_calibration

    arrays = dict(timestamp_ns=measurements.timestamps, source_video_frames=measurements.frames)
    reports = {}
    bind_vision_calibration(measurements, arrays, reports, profile)
    if measurements.imu_rotations is None:
        reports['comparisons_unavailable'] = measurements.motive_report.get('unavailable', 'No IMU or mount')
    else:
        try:
            extra, diagnostics = sensor_diagnostics(measurements)
        except ValueError as error:
            reports['comparisons_unavailable'] = str(error)
        else:
            arrays.update(extra)
            reports.update(diagnostics)
    return arrays, reports


def sensor_diagnostics(measurements):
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
    direct = mount['mocap_pose_source_code'] == 3
    head, trusted, initial = reference_frames(measurements, direct)
    selected = np.zeros(len(camera), dtype=bool)
    selected[initial] = True
    registration = Rotation.from_matrix(world_from_imu[initial, :3, :3] @ imu[initial].transpose(0, 2, 1)).mean().as_matrix()
    imu_camera = np.full_like(camera, np.nan)
    imu_camera[valid] = np.eye(4)
    imu_camera[valid, :3, :3] = registration @ imu[valid] @ imu_from_camera[:3, :3]
    imu_camera[valid, :3, 3] = camera[valid, :3, 3]
    difference = np.full(len(camera), np.nan)
    difference[valid] = np.degrees(Rotation.from_matrix(camera[valid, :3, :3] @ imu_camera[valid, :3, :3].transpose(0, 2, 1)).magnitude())
    arrays = dict(**mount, world_camera=imu_camera, mount_reference_valid=trusted, imu_reference_used=selected,
        imu_native=imu, position_source=valid.astype(np.uint8),
        imu_mocap_angle_deg=difference, mocap_camera_measured=measured['mocap_camera'],
        mocap_glasses_measured=measured['mocap_glasses'], mocap_measured_pose_valid=measured['mocap_pose_valid'],
        mocap_measured_marker_fit_residual_m=measured['mocap_marker_fit_residual_m'],
        mocap_raw_markers=measured['mocap_raw_markers'], mocap_raw_marker_valid=measured['mocap_marker_valid'])
    reports = dict(glass_head_reconstruction=gaps, mounted_glasses=measurements.motive_report,
        measured_marker_diagnostic=measurements.measured_report,
        calibration=dict(reference_frame_limit=30, mount_registration_rows=initial.tolist(),
            mount_registration_source_frames=measurements.frames[initial].tolist(),
            head_consistency_checked=head is not None, reliable_direct_count=int(trusted.sum()),
            rejected_direct_count=int((direct & ~trusted).sum()),
            rotation_global_from_native_imu_world=registration.tolist(),
            source='Earliest reliable direct mount observations over the full take. Fixed native IMU world registration.'))
    if measurements.gyro_steps is not None:
        noise = AttitudeNoise()
        _, _, cad_camera = mount_reference()
        observations = camera.copy()
        bridge_report = None
        if head is not None and not trusted.all():
            # Carry a fixed lever arm in head coordinates through dropouts. Extrapolating
            # one noisy world-space correction around the world origin amplifies position error.
            local = np.linalg.inv(head[trusted]) @ mount['motive_glasses_original'][trusted]
            lever = np.eye(4)
            lever[:3, :3] = Rotation.from_matrix(local[:, :3, :3]).mean().as_matrix()
            lever[:3, 3] = np.median(local[:, :3, 3], axis=0)
            observations[~trusted] = head[~trusted] @ lever @ cad_camera
            bridge_report = dict(method='Fixed mount in the head frame from all reliable direct poses',
                                 T_head_from_glasses=lever, reference_count=int(trusted.sum()))
        else:
            observations[~trusted, :3, :3] = np.nan
        filtered, attitude, bias, gain = filter_from_reference(
            observations, trusted, measurements.gyro_steps, measurements.timestamps, noise)
        arrays.update(kalman_head_estimate=(~trusted & np.isfinite(observations[:, :3, :3]).all(axis=(1, 2))),
            kalman_camera=filtered, kalman_glasses=filtered @ np.linalg.inv(cad_camera),
            kalman_rotation=attitude, kalman_gyro_bias_deg_s=bias, kalman_attitude_gain=gain)
        reports['kalman_fusion'] = dict(method='Multiplicative error-state Kalman attitude filter',
            measurement='Screened direct poses and lower-weight head estimates on unsupported rows',
            initialization_row=int(initial[0]), initialization_source_frame=int(measurements.frames[initial[0]]),
            reverse_prefix_rows=int(initial[0]), head_bridge=bridge_report,
            prediction='Native Neon gyro increments in camera axes with estimated gyro bias',
            position='Direct camera centres on reliable frames, head bridge on rejected rows where available', noise_assumptions=asdict(noise))
    return arrays, reports


