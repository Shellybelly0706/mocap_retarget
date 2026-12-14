"""SMPL-X visibility masks for upper-body capture playback."""

import numpy as np

# SMPL-X: hips, knees, ankles, feet. Pelvis/root and spine joints remain visible.
LOWER_BODY_JOINTS = (1, 2, 4, 5, 7, 8, 10, 11)


def upper_body_faces(vertices, faces, joints, weights=None):
    """Cut at the bind-pose pelvis; retain whole arms/hands even below it."""
    vertices, faces, joints = map(np.asarray, (vertices, faces, joints))
    keep_vertex = vertices[:, 2] >= joints[0, 2] - 1e-8
    if weights is not None:
        weights = np.asarray(weights)
        arms = (13, 14, 16, 17, 18, 19, 20, 21, *range(25, 55))
        keep_vertex &= weights[:, LOWER_BODY_JOINTS].sum(axis=1) < .5
        keep_vertex |= weights[:, arms].sum(axis=1) > .5
    return faces[np.all(keep_vertex[faces], axis=1)]


def neutral_upper_body_faces(faces):
    """Use canonical neutral topology, never a world-height cut on moving skin."""
    from common.paths import SMPLX_ASSETS_DIR
    from reconstruction.smplx.models import SMPLX_TO_MUJOCO
    with np.load(SMPLX_ASSETS_DIR/'SMPLX_NEUTRAL.npz') as model:
        vertices = model['v_template'] @ SMPLX_TO_MUJOCO.T
        joints = model['J_regressor'] @ vertices
        return upper_body_faces(vertices, faces, joints, model['weights'])
