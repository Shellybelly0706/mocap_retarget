import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from utils.recording.tabletop import fit_z_up_registration


class TabletopRegistrationTests(unittest.TestCase):
    def test_recovers_yaw_and_translation_without_tilting_z(self):
        points = np.array(
            [
                [-0.4, -0.2, 1.3],
                [0.2, -0.6, 1.4],
                [0.8, 0.1, 1.2],
                [-0.1, 0.7, 1.5],
            ],
            dtype=float,
        )
        expected_rotation = Rotation.from_euler("z", -73.0, degrees=True).as_matrix()
        expected_translation = np.array([0.3, -0.8, 0.17])
        world = points @ expected_rotation.T + expected_translation

        rotation, translation, residuals = fit_z_up_registration(points, world)

        np.testing.assert_allclose(rotation, expected_rotation, atol=1e-12)
        np.testing.assert_allclose(translation, expected_translation, atol=1e-12)
        np.testing.assert_allclose(residuals, 0.0, atol=1e-12)
        np.testing.assert_allclose(rotation[:, 2], [0.0, 0.0, 1.0], atol=1e-12)

    def test_rejects_a_single_position(self):
        with self.assertRaisesRegex(ValueError, "At least two"):
            fit_z_up_registration(np.zeros((1, 3)), np.zeros((1, 3)))


if __name__ == "__main__":
    unittest.main()
