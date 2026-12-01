"""SMPL-X visibility masks for upper-body capture playback."""

import numpy as np

# SMPL-X: hips, knees, ankles, feet. Pelvis/root and spine joints remain visible.
LOWER_BODY_JOINTS = (1, 2, 4, 5, 7, 8, 10, 11)


def upper_body_faces(vertices, faces, joints):
    """Keep faces above the shaped pelvis in the Z-up bind model."""
    vertices, faces, joints = map(np.asarray, (vertices, faces, joints))
    keep_vertex = vertices[:, 2] >= joints[0, 2] - 1e-8
    return faces[np.all(keep_vertex[faces], axis=1)]
