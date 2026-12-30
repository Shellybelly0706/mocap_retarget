"""Multiplicative error-state attitude filtering in the fixed scene-camera axes."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class AttitudeNoise:
    # Effective per-axis noise, including synchronization and mounting uncertainties.
    mount_std_deg: float = 1.0
    head_bridge_std_deg: float = 1.5
    gyro_std_deg_per_sqrt_s: float = 2.0
    initial_bias_std_deg_s: float = 0.5
    bias_walk_deg_s_per_sqrt_s: float = 0.03


def _skew(vector):
    x, y, z = vector
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def filter_mounted_attitude(camera, mount_tracked, gyro_steps, timestamps_ns, noise=AttitudeNoise()):
    """Use the final mount+head attitude as one measurement and the gyro as prediction.

    Nominal orientation maps camera to world and gyro increments are local.
    The covariance spans three local attitude errors and three gyro bias errors.
    The existing head-bridged attitude is observed with a larger covariance.
    A gyro gap restarts from the next available pose while retaining the bias estimate.
    """
    count = len(camera)
    stamps = np.asarray(timestamps_ns, dtype=np.int64)
    if stamps.shape != (count,) or np.any(np.diff(stamps) <= 0):
        raise ValueError('Attitude filtering requires one increasing timestamp per pose')
    observed = np.isfinite(camera[:, :3, :3]).all(axis=(1, 2))
    gyro_valid = np.isfinite(gyro_steps).all(axis=(1, 2))
    measurement_variance = np.deg2rad(np.where(mount_tracked, noise.mount_std_deg, noise.head_bridge_std_deg)) ** 2
    gyro_variance = np.deg2rad(noise.gyro_std_deg_per_sqrt_s) ** 2
    bias_walk_variance = np.deg2rad(noise.bias_walk_deg_s_per_sqrt_s) ** 2
    eye3, eye6 = np.eye(3), np.eye(6)
    tracked_rotation = None
    bias = np.zeros(3)
    covariance = eye6 * np.deg2rad(noise.initial_bias_std_deg_s) ** 2
    rotation = np.full((count, 3, 3), np.nan)
    bias_deg_s = np.full((count, 3), np.nan)
    gain = np.full(count, np.nan)

    for row in range(count):
        if tracked_rotation is None or not gyro_valid[row]:
            tracked_rotation = None
            if not observed[row]:
                continue
            tracked_rotation = Rotation.from_matrix(camera[row, :3, :3])
            covariance[:3, :3] = eye3 * measurement_variance[row]
            covariance[:3, 3:] = 0.
            covariance[3:, :3] = 0.
            gain[row] = 1.
        else:
            dt = (stamps[row] - stamps[row - 1]) * 1e-9
            delta = Rotation.from_matrix(gyro_steps[row]) * Rotation.from_rotvec(-bias * dt)
            tracked_rotation = tracked_rotation * delta
            transition = eye6.copy()
            transition[:3, :3] = delta.as_matrix().T
            transition[:3, 3:] = -eye3 * dt
            process = eye6 * (bias_walk_variance * dt)
            process[:3, :3] = eye3 * (gyro_variance * dt)
            covariance = transition @ covariance @ transition.T + process

            if observed[row]:
                residual = (tracked_rotation.inv() * Rotation.from_matrix(camera[row, :3, :3])).as_rotvec()
                measurement = eye3 * measurement_variance[row]
                innovation = covariance[:3, :3] + measurement
                kalman_gain = np.linalg.solve(innovation, covariance[:3]).T
                update = kalman_gain @ residual
                tracked_rotation = tracked_rotation * Rotation.from_rotvec(update[:3])
                bias += update[3:]
                gain[row] = np.trace(kalman_gain[:3]) / 3.
                joseph = eye6.copy()
                joseph[:, :3] -= kalman_gain
                covariance = joseph @ covariance @ joseph.T + kalman_gain @ measurement @ kalman_gain.T
                reset = eye6.copy()
                reset[:3, :3] -= .5 * _skew(update[:3])
                covariance = reset @ covariance @ reset.T
                covariance = .5 * (covariance + covariance.T)
            else:
                gain[row] = 0.

        rotation[row] = tracked_rotation.as_matrix()
        bias_deg_s[row] = np.rad2deg(bias)

    poses = camera.copy()
    position_valid = np.isfinite(camera[:, :3, 3]).all(axis=1)
    valid = position_valid & np.isfinite(rotation).all(axis=(1, 2))
    poses[~valid] = np.nan
    poses[valid, :3, :3] = rotation[valid]
    return poses, rotation, bias_deg_s, gain


def filter_from_reference(camera, trusted, gyro_steps, timestamps_ns, noise=AttitudeNoise()):
    """Anchor once at the first screened measurement. Filter the prefix in reverse time."""
    anchors = np.flatnonzero(trusted)
    if not len(anchors):
        raise ValueError('No reliable mount pose to initialize Kalman fusion')
    start = int(anchors[0])
    if not start:
        return filter_mounted_attitude(camera, trusted, gyro_steps, timestamps_ns, noise)
    forward = filter_mounted_attitude(camera[start:], trusted[start:], gyro_steps[start:],
                                      timestamps_ns[start:], noise)
    # Row i stores the relative rotation from i-1 to i. Reverse the order and invert.
    steps = np.full_like(gyro_steps[:start+1], np.nan)
    steps[1:] = gyro_steps[start:0:-1].transpose(0, 2, 1)
    reverse = filter_mounted_attitude(camera[start::-1], trusted[start::-1], steps,
                                     timestamps_ns[start] - timestamps_ns[start::-1], noise)
    reverse[2][:] *= -1  # gyro bias is a rate in the reverse-time pass
    return tuple(np.concatenate((early[:0:-1], late)) for early, late in zip(reverse, forward))
