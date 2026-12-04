"""Load a local neutral SMPL-X model and visually retarget solved Motive bones.

This uses neutral shape and linear blend skinning, without optimizing marker-based shape/pose.
Untracked legs and face retain their neutral pose relative to their parent.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from utils.avatars.pose import anatomical_frames, limb_frames
from utils.smplx.models import SMPLX_TO_MUJOCO

# Official SMPL-X landmarks: https://github.com/vchoutas/smplx/blob/main/smplx/vertex_ids.py
NOSE_VERTEX = 9120
EYE_VERTICES = (9448, 9929)


def estimate_glasses_bridge(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Estimate the CAD brow-bar anchor in native SMPL-X axes (metres).

    Place the bridge above the eye line and in front of the nasal surface.
    The 14 mm standoff accounts for the CAD bar being forward of its nose pads;
    it is a visual fit, not a measured camera/head transform. Using the actual
    nasal surface avoids placing the brow bar near the nose tip and cheeks.
    """
    eye_midpoint = np.mean(vertices[list(EYE_VERTICES)], axis=0)
    xy = eye_midpoint[:2] + [0, 0.008]
    triangles = vertices[faces]
    a = triangles[:, 0, :2]
    u = triangles[:, 1, :2] - a
    v = triangles[:, 2, :2] - a
    delta = xy - a
    determinant = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    valid = np.abs(determinant) > 1e-12
    triangles, u, v, delta, determinant = (
        item[valid] for item in (triangles, u, v, delta, determinant)
    )
    b = (delta[:, 0] * v[:, 1] - delta[:, 1] * v[:, 0]) / determinant
    c = (u[:, 0] * delta[:, 1] - u[:, 1] * delta[:, 0]) / determinant
    inside = (b >= -1e-8) & (c >= -1e-8) & (b + c <= 1 + 1e-8)
    if not np.any(inside):
        raise ValueError("Cannot locate the nasal surface above the SMPL-X eye line")
    depth = (
        (1 - b - c) * triangles[:, 0, 2]
        + b * triangles[:, 1, 2]
        + c * triangles[:, 2, 2]
    )
    return np.array([*xy, np.max(depth[inside]) + 0.014])


@dataclass
class NeutralAvatar:
    vertices: np.ndarray
    faces: np.ndarray
    weights: np.ndarray
    joints: np.ndarray
    parents: np.ndarray
    nose_bridge: np.ndarray


def load_neutral_model(path: Path) -> NeutralAvatar:
    """Read a licensed NPZ model with NumPy only; no model data is distributed."""
    if Path(path).suffix.lower() != ".npz":
        raise ValueError(
            "Use the official SMPLX_NEUTRAL.npz model (pickle is not loaded)"
        )
    with np.load(path, allow_pickle=False) as model:
        if (
            "gender" in model
            and str(np.asarray(model["gender"]).item()).lower() != "neutral"
        ):
            raise ValueError("This viewer expects a neutral-gender SMPL-X model")
        vertices = np.asarray(model["v_template"], dtype=float)
        faces = np.asarray(model["f"], dtype=int)
        weights = np.asarray(model["weights"], dtype=float)
        regressor = np.asarray(model["J_regressor"], dtype=float)
        parents = np.asarray(model["kintree_table"][0], dtype=np.int64).copy()
    if (
        vertices.shape != (10475, 3)
        or weights.shape != (10475, 55)
        or regressor.shape != (55, 10475)
    ):
        raise ValueError("Expected the standard 10475-vertex, 55-joint SMPL-X topology")
    if not np.isfinite(vertices).all() or not np.isfinite(weights).all():
        raise ValueError("Model contains nonfinite data")
    if not np.allclose(weights.sum(axis=1), 1, atol=2e-5):
        raise ValueError("SMPL-X skin weights do not sum to one")
    joints = regressor @ vertices
    parents[0] = -1
    for index, parent in enumerate(parents[1:], 1):
        if not 0 <= parent < index:
            raise ValueError("SMPL-X joint parents are not in topological order")
    bridge = estimate_glasses_bridge(vertices, faces)
    transform = SMPLX_TO_MUJOCO.T
    return NeutralAvatar(
        vertices @ transform,
        faces,
        weights,
        joints @ transform,
        parents,
        bridge @ transform,
    )


def retarget_neutral(
    avatar: NeutralAvatar,
    bones: dict[str, np.ndarray],
    head_top: np.ndarray,
    head_front: np.ndarray,
    reference: int,
    *,
    hand_mode: str = 'tracked',
    head_rotations_world: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return joint positions, global deformation matrices, and body scale."""
    if not 0 <= reference < len(head_top):
        raise ValueError("Retarget reference is outside the recording")
    if hand_mode not in {'tracked', 'neutral'}:
        raise ValueError('Hand mode must be tracked or neutral')
    if head_rotations_world is not None:
        head_rotations_world=np.asarray(head_rotations_world,dtype=float)
        if (head_rotations_world.shape!=(len(head_top),3,3) or
                not np.isfinite(head_rotations_world).all() or
                not np.allclose(head_rotations_world@head_rotations_world.transpose(0,2,1),np.eye(3),atol=1e-6) or
                not np.allclose(np.linalg.det(head_rotations_world),1.,atol=1e-6)):
            raise ValueError('External head orientation must be finite proper rotations')
    mapping = {
        0: next(iter(bones)),
        3: "Ab",
        6: "Ab",
        9: "Chest",
        12: "Neck",
        13: "LShoulder",
        14: "RShoulder",
        15: "Head",
        16: "LUArm",
        17: "RUArm",
        18: "LFArm",
        19: "RFArm",
        20: "LHand",
        21: "RHand",
    }
    for start, side in ((25, "L"), (40, "R")):
        if hand_mode == 'neutral':
            continue
        for finger_index, finger in enumerate(
            ("Index", "Middle", "Pinky", "Ring", "Thumb")
        ):
            for segment in range(3):
                mapping[start + finger_index * 3 + segment] = (
                    f"{side}{finger}{segment + 1}"
                )
    missing = sorted(set(mapping.values()).difference(bones))
    if missing:
        raise ValueError(f"Missing solved bones for SMPL-X retargeting: {missing}")
    source = avatar.joints
    target = {index: bones[name][:, 4:7] for index, name in mapping.items()}
    rest_up = source[15] - source[0]
    up = target[15] - target[0]
    source_body = anatomical_frames(source[13] - source[14], rest_up)[0]
    target_body = anatomical_frames(target[13] - target[14], up)
    alignment = {index: target_body[reference] @ source_body.T for index in mapping}
    if head_rotations_world is None:
        alignment[15] = (
            anatomical_frames(
                target[13][reference] - target[14][reference],
                head_top[reference] - target[15][reference],
                head_front[reference] - target[15][reference]
            )[0]
            @ source_body.T
        )
    for parent, child in ((13, 16), (14, 17), (16, 18), (17, 19), (18, 20), (19, 21)):
        rest_frame = limb_frames(source[child] - source[parent], rest_up)[0]
        target_frame = limb_frames(target[child] - target[parent], up)[reference]
        alignment[parent] = target_frame @ rest_frame.T
    for start, wrist in ((25, 20), (40, 21)):
        if hand_mode == 'neutral':
            # The palm follows the solved wrist; finger joints inherit its
            # rotation, preserving the model's rest shape without finger tracks.
            alignment[wrist] = alignment[18 if wrist == 20 else 19]
            continue
        for finger in range(5):
            first = start + finger * 3
            for segment in range(3):
                joint = first + segment
                a, b = (joint, joint + 1) if segment < 2 else (joint - 1, joint)
                rest_frame = limb_frames(source[b] - source[a], rest_up)[0]
                target_frame = limb_frames(target[b] - target[a], up)[reference]
                alignment[joint] = target_frame @ rest_frame.T
        rest_frame = limb_frames(source[start + 3] - source[wrist], rest_up)[0]
        target_frame = limb_frames(target[start + 3] - target[wrist], up)[reference]
        alignment[wrist] = target_frame @ rest_frame.T
    frames = len(head_top)
    rotations = np.empty((frames, 55, 3, 3))
    for joint in range(55):
        if joint==15 and head_rotations_world is not None:
            rotations[:,joint]=head_rotations_world
        elif joint in mapping:
            solved = Rotation.from_quat(bones[mapping[joint]][:, :4]).as_matrix()
            rotations[:, joint] = solved @ solved[reference].T @ alignment[joint]
        else:
            rotations[:, joint] = rotations[:, avatar.parents[joint]]
    height = float(avatar.vertices[:, 2].max() - source[0, 2])
    observed_heights=np.linalg.norm(head_top-target[0],axis=1)
    observed_heights=observed_heights[np.isfinite(observed_heights)]
    if not len(observed_heights):raise ValueError('No observed head-top samples for avatar scale')
    scale = float(
        np.clip(
            np.median(observed_heights) / height, 0.6, 1.4
        )
    )
    positions = np.empty((frames, 55, 3))
    positions[:, 0] = target[0]
    for joint in range(1, 55):
        parent = avatar.parents[joint]
        positions[:, joint] = positions[:, parent] + np.einsum(
            "fij,j->fi", rotations[:, parent], scale * (source[joint] - source[parent])
        )
    return positions, rotations, scale
