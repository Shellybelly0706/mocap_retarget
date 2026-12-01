"""Check that the display cuts the lower-body skin without changing the model."""

import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from utils.smplx.anatomy import (
    upper_body_faces,
)


class UpperBodyTests(unittest.TestCase):
    def test_skin_cut_uses_shaped_pelvis_and_removes_crossing_faces(self):
        vertices = np.array([[0, 0, 1.1], [1, 0, 1.1], [0, 1, 1.1],
                             [0, 0, .9], [1, 0, .9], [0, 1, .9]])
        faces = np.array([[0, 1, 2], [0, 1, 3], [3, 4, 5]])
        joints = np.array([[0, 0, 1.]])
        np.testing.assert_array_equal(upper_body_faces(vertices, faces, joints), [[0, 1, 2]])
        np.testing.assert_array_equal(
            upper_body_faces(vertices + [0, 0, 3], faces, joints + [0, 0, 3]), [[0, 1, 2]]
        )


if __name__ == '__main__':
    unittest.main()
