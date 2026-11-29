"""Check exact source-frame mapping for fitted SMPL-X paired playback."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from utils.smplx.fitted import match_source_frames, register_fitted_world
from utils.smplx.kinematics import pose_blend_features, skinned_vertices_at_frame


class FittedSmplxTests(unittest.TestCase):
    def test_pose_correctives_exclude_root_and_use_local_rotation_order(self):
        poses = np.zeros((2, 3, 3))
        poses[1, 0] = [0.4, -0.2, 0.1]
        poses[:, 1, 2] = np.pi / 2
        expected = np.array([[-1, -1, 0], [1, -1, 0], [0, 0, 0]])
        features = pose_blend_features(poses)
        np.testing.assert_allclose(features[:, :9], np.tile(expected.ravel(), (2, 1)), atol=1e-12)
        np.testing.assert_array_equal(features[:, 9:], 0)

    def test_pose_corrective_is_applied_before_joint_skinning(self):
        poses = np.array([[[0, 0, 0], [0, 0, np.pi / 2]]])
        directions = np.zeros((1, 3, 9))
        directions[0, 0, 0] = -0.1
        vertices = np.array([[1.0, 0, 0]])
        corrected = vertices + np.einsum("vcp,p->vc", directions, pose_blend_features(poses)[0])
        output = skinned_vertices_at_frame(
            corrected,
            np.zeros((2, 3)),
            np.array([[0.0, 1.0]]),
            np.array([[[0, 0, 0], [2, 0, 0]]]),
            np.array([[[1, 0, 0, 0], [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]]]),
            0,
        )
        np.testing.assert_allclose(output, [[2, 1.1, 0]], atol=1e-12)

    def test_exact_source_frames_preserve_requested_order_and_repeats(self):
        indices = match_source_frames(
            np.array([1, 5, 9, 13]), np.array([1, 9, 9, 13])
        )
        np.testing.assert_array_equal(indices, [0, 2, 2, 3])

    def test_missing_source_frames_are_not_silently_interpolated(self):
        with self.assertRaisesRegex(ValueError, r"5.*1 missing"):
            match_source_frames(np.array([1, 9]), np.array([1, 5, 9]))

    def test_duplicate_fitted_source_frames_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicates"):
            match_source_frames(np.array([1, 5, 5]), np.array([1, 5]))

    def test_world_registration_recovers_export_axis_rotation(self):
        fitted = np.array(
            [
                [[-0.6, -2.5, 1.2], [-0.9, -2.4, 1.6], [-0.7, -2.7, 1.0]],
                [[-0.5, -2.4, 1.3], [-0.8, -2.3, 1.7], [-0.6, -2.6, 1.1]],
            ]
            * 5
        )
        expected_rotation = np.diag([-1.0, -1.0, 1.0])
        expected_translation = np.array([0.01, -0.02, 0.03])
        reference = fitted @ expected_rotation.T + expected_translation
        rotation, translation, median, p95 = register_fitted_world(
            fitted,
            np.array(["A", "B", "C"]),
            reference,
            ["A", "B", "C"],
        )
        np.testing.assert_allclose(rotation, expected_rotation, atol=1e-12)
        np.testing.assert_allclose(translation, expected_translation, atol=1e-12)
        self.assertLess(median, 1e-12)
        self.assertLess(p95, 1e-12)


if __name__ == "__main__":
    unittest.main()
