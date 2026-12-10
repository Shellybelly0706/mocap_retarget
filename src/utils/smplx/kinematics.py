"""Reusable smplx kinematics helpers."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from utils.smplx.models import (
    SMPLX_TO_MUJOCO,
)


def require_keys(data: np.lib.npyio.NpzFile, keys: tuple[str, ...], name: str) -> None:
    missing = [key for key in keys if key not in data.files]
    if missing:
        raise KeyError(f"{name} is missing required arrays: {', '.join(missing)}")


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


def matrices_to_quaternions(matrices: np.ndarray) -> np.ndarray:
    """Convert rotation matrices to MuJoCo quaternions in w, x, y, z order."""
    import mujoco

    matrices = np.asarray(matrices, dtype=np.float64)
    quaternions = np.empty((*matrices.shape[:-2], 4), dtype=np.float64)
    flat_matrices = matrices.reshape(-1, 3, 3)
    flat_quaternions = quaternions.reshape(-1, 4)
    for matrix, quaternion in zip(flat_matrices, flat_quaternions, strict=True):
        mujoco.mju_mat2Quat(quaternion, matrix.reshape(9))
    return quaternions


def pose_blend_features(poses: np.ndarray) -> np.ndarray:
    """SMPL pose-corrective features: local (R-I), excluding root rotation."""
    rotations = axis_angle_to_matrix(poses)
    return (rotations[..., 1:, :, :] - np.eye(3)).reshape(
        *rotations.shape[:-3], -1
    )


def quaternion_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    import mujoco

    matrix = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(matrix, np.asarray(quaternion, dtype=np.float64))
    return matrix.reshape(3, 3)


def skinned_vertices_at_frame(
    vertices: np.ndarray,
    bind_positions: np.ndarray,
    weights: np.ndarray,
    joint_positions: np.ndarray,
    joint_quaternions: np.ndarray,
    frame: int,
) -> np.ndarray:
    """Evaluate the same linear-blend skin used by MuJoCo for one frame."""
    output = np.zeros_like(vertices, dtype=np.float64)
    for joint in range(len(bind_positions)):
        active = weights[:, joint] > 1e-8
        if not np.any(active):
            continue
        rotation = quaternion_to_matrix(joint_quaternions[frame, joint])
        transformed = (
            vertices[active] - bind_positions[joint]
        ) @ rotation.T + joint_positions[frame, joint]
        output[active] += weights[active, joint, None] * transformed
    return output


def full_pose(result: np.lib.npyio.NpzFile) -> np.ndarray:
    """Assemble poses in the same 55-joint order used by BodyModel.

    Staged reconstruction and semantic completion are stored as reversible
    layers.  The source ``pose_hand`` array remains untouched.  Semantic
    completion, when present, is the final display layer; otherwise staged hand
    reconstruction takes precedence over the source pose.
    """
    frames = len(result["trans"])

    def value(name: str, width: int) -> np.ndarray:
        if name not in result.files:
            return np.zeros((frames, width), dtype=np.float64)
        array = np.asarray(result[name], dtype=np.float64)
        if array.shape != (frames, width):
            raise ValueError(
                f"{name} must have shape {(frames, width)}, got {array.shape}"
            )
        return array

    body_name = (
        "staged_hand_pose_body"
        if "staged_hand_pose_body" in result.files
        else "pose_body"
    )
    if "semantic_hand_completion_pose_hand" in result.files:
        hand_name = "semantic_hand_completion_pose_hand"
    elif "staged_hand_pose_hand" in result.files:
        hand_name = "staged_hand_pose_hand"
    else:
        hand_name = "pose_hand"
    pose = np.concatenate(
        (
            value("root_orient", 3),
            value(body_name, 63),
            value("pose_jaw", 3),
            value("pose_eye", 6),
            value(hand_name, 90),
        ),
        axis=1,
    )
    return pose.reshape(frames, 55, 3)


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


def anatomical_hand_skinning_pose(
    poses: np.ndarray,
    positions: np.ndarray,
    rest_joints: np.ndarray,
    parents: np.ndarray,
    neutral_hand_pose: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build display-only hand rotations from fitted bone directions.

    The skeleton centreline cannot observe rotation around a finger's own long
    axis. Plausible fitted fingers, including pinch and grasp poses, pass
    through exactly. Correction blends in only when a PIP turn exceeds 110
    degrees, roll differs from the transported MANO mean by more than 45
    degrees, or the unobserved terminal rotation differs by more than 100
    degrees. At full correction, deviations from the mean are capped at 60
    degrees for MCP joints and 45 degrees for PIP joints. Returned hand
    positions are display-only and retain fixed SMPL-X phalanx lengths; the
    input skeleton remains unchanged.
    """
    poses = np.asarray(poses, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)
    rest_joints = np.asarray(rest_joints, dtype=np.float64)
    parents = np.asarray(parents, dtype=np.int64)
    neutral = np.asarray(neutral_hand_pose, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (55, 3):
        raise ValueError("anatomical hand skinning requires poses (frames, 55, 3)")
    if positions.shape != (len(poses), 55, 3):
        raise ValueError("positions must have shape (frames, 55, 3)")
    if rest_joints.shape != (55, 3) or parents.shape != (55,):
        raise ValueError("rest_joints and parents must describe 55 joints")
    if neutral.shape != (30, 3):
        raise ValueError("neutral_hand_pose must have shape (30, 3)")

    original_local = axis_angle_to_matrix(poses)
    original_global = np.empty_like(original_local)
    original_global[:, 0] = original_local[:, 0]
    for joint in range(1, 55):
        original_global[:, joint] = (
            original_global[:, int(parents[joint])] @ original_local[:, joint]
        )

    children: dict[int, list[int]] = {joint: [] for joint in range(55)}
    for joint in range(1, 55):
        children[int(parents[joint])].append(joint)
    neutral_matrices = axis_angle_to_matrix(neutral)
    skin_poses = poses.copy()
    skin_global = original_global.copy()
    skin_positions = positions.copy()

    roots = [
        joint
        for joint in range(25, 55)
        if int(parents[joint]) < 25
        and any(25 <= child < 55 for child in children[joint])
    ]
    for root in roots:
        chain = [root]
        while True:
            hand_children = [
                child for child in children[chain[-1]] if 25 <= child < 55
            ]
            if not hand_children:
                break
            if len(hand_children) != 1:
                raise ValueError(f"hand joint {chain[-1]} has multiple children")
            chain.append(hand_children[0])
        if len(chain) != 3:
            raise ValueError(f"expected a three-joint finger chain, got {chain}")

        candidate_global = original_global.copy()
        candidate_positions = positions.copy()
        for joint_index, joint in enumerate(chain):
            parent = int(parents[joint])
            base = candidate_global[:, parent] @ neutral_matrices[joint - 25]
            if joint_index < 2:
                child = chain[joint_index + 1]
                rest_axis = rest_joints[child] - rest_joints[joint]
                length = float(np.linalg.norm(rest_axis))
                if length <= 1e-12:
                    raise ValueError(
                        f"hand joint {joint} has a zero-length child bone"
                    )
                rest_axis /= length
                base_direction = np.einsum("fij,j->fi", base, rest_axis)
                target_direction = positions[:, child] - positions[:, joint]
                target_lengths = np.linalg.norm(
                    target_direction, axis=1, keepdims=True
                )
                if np.any(target_lengths <= 1e-12):
                    raise ValueError(
                        f"hand joint {joint} has a zero-length fitted bone"
                    )
                target_direction /= target_lengths
                correction = _rotations_aligning_vectors(
                    base_direction, target_direction
                )
                correction_vectors = Rotation.from_matrix(correction).as_rotvec()
                correction_angles = np.linalg.norm(
                    correction_vectors, axis=1, keepdims=True
                )
                limit = np.deg2rad(60.0 if joint_index == 0 else 45.0)
                correction_vectors *= np.minimum(
                    1.0, limit / np.maximum(correction_angles, 1e-12)
                )
                correction = Rotation.from_rotvec(correction_vectors).as_matrix()
                candidate_global[:, joint] = correction @ base
                rest_offset = rest_joints[child] - rest_joints[joint]
                candidate_positions[:, child] = (
                    candidate_positions[:, joint]
                    + np.einsum(
                        "fij,j->fi", candidate_global[:, joint], rest_offset
                    )
                )
            else:
                candidate_global[:, joint] = base

        first = positions[:, chain[1]] - positions[:, chain[0]]
        second = positions[:, chain[2]] - positions[:, chain[1]]
        first /= np.linalg.norm(first, axis=1, keepdims=True)
        second /= np.linalg.norm(second, axis=1, keepdims=True)
        bend_degrees = np.rad2deg(
            np.arccos(np.clip(np.sum(first * second, axis=1), -1.0, 1.0))
        )
        bend_blend = np.clip((bend_degrees - 110.0) / 30.0, 0.0, 1.0)

        roll_angles = []
        for joint in chain[:2]:
            relative = np.einsum(
                "fji,fjk->fik",
                original_global[:, joint],
                candidate_global[:, joint],
            )
            roll_angles.append(
                np.rad2deg(
                    np.linalg.norm(
                        Rotation.from_matrix(relative).as_rotvec(), axis=1
                    )
                )
            )
        roll_blend = np.clip(
            (np.maximum.reduce(roll_angles) - 45.0) / 30.0, 0.0, 1.0
        )
        terminal = chain[2]
        terminal_relative = np.einsum(
            "fji,fjk->fik",
            original_global[:, terminal],
            candidate_global[:, terminal],
        )
        terminal_degrees = np.rad2deg(
            np.linalg.norm(
                Rotation.from_matrix(terminal_relative).as_rotvec(), axis=1
            )
        )
        terminal_blend = np.clip(
            (terminal_degrees - 100.0) / 30.0, 0.0, 1.0
        )
        blend = np.maximum.reduce((bend_blend, roll_blend, terminal_blend))

        for joint in chain:
            original_rotation = Rotation.from_matrix(original_global[:, joint])
            candidate_rotation = Rotation.from_matrix(candidate_global[:, joint])
            delta = (original_rotation.inv() * candidate_rotation).as_rotvec()
            skin_global[:, joint] = (
                original_rotation * Rotation.from_rotvec(delta * blend[:, None])
            ).as_matrix()
            skin_positions[:, joint] = (
                positions[:, joint]
                + blend[:, None]
                * (candidate_positions[:, joint] - positions[:, joint])
            )
            parent = int(parents[joint])
            local = np.einsum(
                "fji,fjk->fik", skin_global[:, parent], skin_global[:, joint]
            )
            skin_poses[:, joint] = Rotation.from_matrix(local).as_rotvec()

    return skin_poses, skin_global, skin_positions


def prepare_motion(
    result: np.lib.npyio.NpzFile,
    model_data: np.lib.npyio.NpzFile,
    keep_world_position: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vertices, rest_joints = shaped_template_and_joints(result, model_data)
    parents = np.asarray(model_data["kintree_table"][0], dtype=np.int64).copy()
    parents[0] = -1
    translations = np.asarray(result["trans"], dtype=np.float64)
    if translations.ndim != 2 or translations.shape[1] != 3:
        raise ValueError(f"trans must have shape (frames, 3), got {translations.shape}")

    positions, rotations = global_joint_motion(
        full_pose(result), rest_joints, parents, translations
    )

    vertices_mj = vertices @ SMPLX_TO_MUJOCO.T
    rest_joints_mj = rest_joints @ SMPLX_TO_MUJOCO.T
    positions_mj = positions @ SMPLX_TO_MUJOCO.T
    rotations_mj = np.einsum(
        "ab,fjbc,cd->fjad",
        SMPLX_TO_MUJOCO,
        rotations,
        SMPLX_TO_MUJOCO.T,
    )

    if not keep_world_position:
        horizontal_offset = np.array(
            [-positions_mj[0, 0, 0], -positions_mj[0, 0, 1], 0.0]
        )
        positions_mj += horizontal_offset[None, None, :]

    quaternions_mj = matrices_to_quaternions(rotations_mj)
    return vertices_mj, rest_joints_mj, positions_mj, quaternions_mj
