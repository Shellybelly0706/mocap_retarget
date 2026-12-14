"""Shared SMPL-X forward kinematics for hand and arm fitting."""

import numpy as np
from scipy.spatial.transform import Rotation


def axis_angle_to_matrix(rotvecs: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues conversion for arrays ending in three values."""
    vectors = np.asarray(rotvecs, dtype=np.float64)
    original_shape = vectors.shape[:-1]
    flat = vectors.reshape(-1, 3)
    angles = np.linalg.norm(flat, axis=1)
    matrices = np.repeat(np.eye(3, dtype=np.float64)[None], len(flat), axis=0)

    active = angles > 1e-12
    if np.any(active):
        axes = flat[active] / angles[active, None]
        x, y, z = axes.T
        zeros = np.zeros_like(x)
        skew = np.stack((zeros, -z, y, z, zeros, -x, -y, x, zeros), axis=1).reshape(
            -1, 3, 3
        )
        sine = np.sin(angles[active])[:, None, None]
        cosine = np.cos(angles[active])[:, None, None]
        identity = np.eye(3, dtype=np.float64)[None]
        matrices[active] = identity + sine * skew + (1.0 - cosine) * (skew @ skew)

    return matrices.reshape(*original_shape, 3, 3)


def shaped_template_and_joints(
    result: np.lib.npyio.NpzFile, model: np.lib.npyio.NpzFile
) -> tuple[np.ndarray, np.ndarray]:
    betas = np.asarray(result["betas"], dtype=np.float64).reshape(-1)
    shapedirs = np.asarray(model["shapedirs"], dtype=np.float64)
    if len(betas) > shapedirs.shape[2]:
        raise ValueError(
            f"Result has {len(betas)} betas, but model only has "
            f"{shapedirs.shape[2]} shape directions"
        )
    vertices = np.asarray(model["v_template"], dtype=np.float64).copy()
    vertices += np.einsum("vcn,n->vc", shapedirs[:, :, : len(betas)], betas)
    regressor = np.asarray(model["J_regressor"], dtype=np.float64)
    joints = regressor @ vertices
    return vertices, joints


def global_joint_motion(
    poses: np.ndarray,
    rest_joints: np.ndarray,
    parents: np.ndarray,
    translations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return global joint positions and rotations in SMPL-X coordinates."""
    local_rotations = axis_angle_to_matrix(poses)
    frames, joint_count = local_rotations.shape[:2]
    if len(rest_joints) != joint_count or len(parents) != joint_count:
        raise ValueError(
            f"Pose/model joint mismatch: pose={joint_count}, "
            f"joints={len(rest_joints)}, parents={len(parents)}"
        )

    rotations = np.empty_like(local_rotations)
    positions = np.empty((frames, joint_count, 3), dtype=np.float64)
    rotations[:, 0] = local_rotations[:, 0]
    positions[:, 0] = rest_joints[0]

    for joint in range(1, joint_count):
        parent = int(parents[joint])
        if parent < 0 or parent >= joint:
            raise ValueError(f"Invalid parent {parent} for joint {joint}")
        rotations[:, joint] = rotations[:, parent] @ local_rotations[:, joint]
        rest_offset = rest_joints[joint] - rest_joints[parent]
        positions[:, joint] = positions[:, parent] + np.einsum(
            "fij,j->fi", rotations[:, parent], rest_offset
        )

    positions += translations[:, None, :]
    return positions, rotations


def _rotations_aligning_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return minimal rotations mapping matching unit vectors source to target."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("source and target must have matching shape (frames, 3)")
    output = np.empty((len(source), 3, 3), dtype=np.float64)
    identity = np.eye(3, dtype=np.float64)
    for frame, (first, last) in enumerate(zip(source, target, strict=True)):
        dot = float(np.clip(first @ last, -1.0, 1.0))
        if dot > 1.0 - 1e-12:
            output[frame] = identity
            continue
        if dot < -1.0 + 1e-12:
            basis = np.eye(3)[np.argmin(np.abs(first))]
            axis = np.cross(first, basis)
            axis /= np.linalg.norm(axis)
            output[frame] = Rotation.from_rotvec(np.pi * axis).as_matrix()
            continue
        quaternion = np.r_[np.cross(first, last), 1.0 + dot]
        quaternion /= np.linalg.norm(quaternion)
        output[frame] = Rotation.from_quat(quaternion).as_matrix()
    return output
