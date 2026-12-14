"""Fixed-confidence, causal fusion of glasses mocap, head mocap, and Neon gyro."""

import numpy as np
from scipy.spatial.transform import Rotation

from utils.neon.marker_pose import rigid_pose

SOURCES = ('glasses', 'head', 'imu')
TRUST = np.array([6., 2., 2.])


def head_camera_poses(mount_camera, mount_valid, raw_names, raw_points, *, max_residual_m=.003):
    """Use a fixed camera-relative head template from the initial common frames."""
    columns = []
    for label in ('HeadTop', 'HeadFront', 'HeadSide'):
        candidates = [i for i, name in enumerate(raw_names) if name.rsplit(':', 1)[-1] == label]
        if len(candidates) != 1:
            raise ValueError(f'Sensor fusion requires one unambiguous {label} track')
        columns.append(candidates[0])
    head = raw_points[:, columns]
    complete = np.isfinite(head).all(axis=(1, 2))
    initial = np.flatnonzero(mount_valid[:30] & complete[:30])
    if len(initial) < 3:
        raise ValueError('Sensor fusion requires three initial frames with valid glasses and head markers')
    initial_camera = mount_camera[initial]
    local = np.einsum('nji,nmj->nmi', initial_camera[:, :3, :3], head[initial] - initial_camera[:, None, :3, 3])
    reference = np.median(local, axis=0)
    if np.linalg.svd(reference - reference.mean(axis=0), compute_uv=False)[1] < .005:
        raise ValueError('Sensor fusion head marker template is degenerate')
    poses = np.full_like(mount_camera, np.nan)
    for row in np.flatnonzero(complete):
        pose, residual = rigid_pose(reference, head[row])
        if residual.max() <= max_residual_m:
            poses[row] = pose
    return poses, initial


def fuse_camera_poses(mount_camera, mount_valid, head_camera, gyro_steps):
    """Fuse absolute mount pose with head world motion and camera-local gyro steps.

    Head and gyro predictions start at the previous fused pose. A first or
    reacquired head pose can use its fixed initial registration. Row i's gyro
    rotation maps camera i axes into camera i-1 axes. The gyro supplies only
    rotation. A missing position leaves the world pose unavailable to rendering.
    """
    count = len(mount_camera)
    orientation = np.full((count, 3, 3), np.nan)
    position = np.full((count, 3), np.nan)
    rotation_weights = np.zeros((count, 3))
    position_weights = np.zeros((count, 3))
    head_valid = np.isfinite(head_camera).all(axis=(1, 2))
    gyro_valid = np.isfinite(gyro_steps).all(axis=(1, 2))
    previous_rotation = None
    previous_position = None
    for row in range(count):
        rotations = [mount_camera[row, :3, :3], head_camera[row, :3, :3], np.full((3, 3), np.nan)]
        positions = [mount_camera[row, :3, 3], head_camera[row, :3, 3]]
        if row and head_valid[row] and head_valid[row - 1]:
            previous_head = head_camera[row - 1]
            if previous_rotation is not None:
                head_step = head_camera[row, :3, :3] @ previous_head[:3, :3].T
                rotations[1] = head_step @ previous_rotation
            if previous_position is not None:
                positions[1] = previous_position + head_camera[row, :3, 3] - previous_head[:3, 3]
        gyro_available = row > 0 and previous_rotation is not None and gyro_valid[row]
        if gyro_available:
            rotations[2] = previous_rotation @ gyro_steps[row]

        available = np.array([mount_valid[row], head_valid[row], gyro_available])
        previous_rotation = None
        if available.any():
            weights = TRUST[available] / TRUST[available].sum()
            rotation_weights[row, available] = weights
            previous_rotation = Rotation.from_matrix(np.asarray(rotations)[available]).mean(weights=weights).as_matrix()
            orientation[row] = previous_rotation
        previous_position = None
        position_available = available[:2]
        if position_available.any():
            weights = TRUST[:2][position_available] / TRUST[:2][position_available].sum()
            position_weights[row, np.flatnonzero(position_available)] = weights
            previous_position = weights @ np.asarray(positions)[position_available]
            position[row] = previous_position

    valid = np.isfinite(position).all(axis=1) & np.isfinite(orientation).all(axis=(1, 2))
    poses = np.full_like(mount_camera, np.nan)
    poses[valid] = np.eye(4)
    poses[valid, :3, :3] = orientation[valid]
    poses[valid, :3, 3] = position[valid]
    return poses, orientation, rotation_weights, position_weights
