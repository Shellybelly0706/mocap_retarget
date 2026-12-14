"""Coordinate convention shared by SMPL-X fitting and export."""

import numpy as np

# SMPL-X is Y-up.  MuJoCo scenes conventionally use Z-up.  For row vectors,
# points are converted with p_mj = p_smplx @ SMPLX_TO_MUJOCO.T.
SMPLX_TO_MUJOCO = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)
