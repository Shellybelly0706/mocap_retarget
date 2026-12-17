"""Check exact source-frame mapping for fitted SMPL-X paired playback."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from utils.recording.scene import front_camera_azimuth, smplx_collision_radius
from utils.smplx.fitted import (
    match_source_frames,
    native_rate_timeline,
    register_fitted_world,
)
from utils.smplx.kinematics import (
    anatomical_hand_skinning_pose,
    global_joint_motion,
    pose_blend_features,
    skinned_vertices_at_frame,
)


class FittedSmplxTests(unittest.TestCase):
    def test_smplx_collision_radii_cover_body_without_face_duplicates(self):
        self.assertGreater(smplx_collision_radius(0), smplx_collision_radius(20))
        self.assertGreater(smplx_collision_radius(15), smplx_collision_radius(25))
        self.assertEqual(smplx_collision_radius(22), 0.0)
        with self.assertRaises(IndexError):
            smplx_collision_radius(55)

    def test_front_camera_azimuth_uses_shoulders_and_torso(self):
        # Canonical SMPL-X/MuJoCo axes: +X is left and +Z is up, so the
        # participant faces -Y and the front camera must sit at -Y.
        azimuth = front_camera_azimuth(
            np.array([1.0, 0.0, 1.5]),
            np.array([-1.0, 0.0, 1.5]),
            np.array([0.0, 0.0, 2.0]),
            np.array([0.0, 0.0, 0.0]),
        )
        self.assertAlmostEqual(azimuth, 90.0)

    def test_anatomical_hand_skin_removes_unobservable_twist(self):
        poses = np.zeros((2, 55, 3), dtype=np.float64)
        rest_joints = np.zeros((55, 3), dtype=np.float64)
        parents = np.zeros(55, dtype=np.int64)
        parents[0] = -1
        parents[25], parents[26], parents[27] = 20, 25, 26
        rest_joints[25] = [1.0, 0.0, 0.0]
        rest_joints[26] = [2.0, 0.0, 0.0]
        rest_joints[27] = [3.0, 0.0, 0.0]
        swing = Rotation.from_euler("z", 30, degrees=True)
        twist = Rotation.from_euler("x", 120, degrees=True)
        poses[1, 25] = (swing * twist).as_rotvec()
        positions, original_global = global_joint_motion(
            poses, rest_joints, parents, np.zeros((2, 3))
        )

        skin_poses, skin_global, skin_positions = anatomical_hand_skinning_pose(
            poses,
            positions,
            rest_joints,
            parents,
            np.zeros((30, 3)),
        )

        bind_axis = np.array([1.0, 0.0, 0.0])
        np.testing.assert_allclose(
            skin_global[:, 25] @ bind_axis,
            original_global[:, 25] @ bind_axis,
            atol=1e-12,
        )
        np.testing.assert_allclose(skin_poses[1, 25], swing.as_rotvec(), atol=1e-12)
        np.testing.assert_allclose(skin_poses[:, 27], 0.0, atol=1e-12)
        np.testing.assert_allclose(skin_positions[:, 25:28], positions[:, 25:28])

    def test_anatomical_hand_skin_caps_impossible_pip_reversal(self):
        poses = np.zeros((1, 55, 3), dtype=np.float64)
        rest_joints = np.zeros((55, 3), dtype=np.float64)
        parents = np.zeros(55, dtype=np.int64)
        parents[0] = -1
        parents[49], parents[50], parents[51] = 21, 49, 50
        rest_joints[49] = [1.0, 0.0, 0.0]
        rest_joints[50] = [2.0, 0.0, 0.0]
        rest_joints[51] = [3.0, 0.0, 0.0]
        poses[0, 50] = Rotation.from_euler("z", 170, degrees=True).as_rotvec()
        positions, _ = global_joint_motion(
            poses, rest_joints, parents, np.zeros((1, 3))
        )

        _, _, skin_positions = anatomical_hand_skinning_pose(
            poses,
            positions,
            rest_joints,
            parents,
            np.zeros((30, 3)),
        )

        first = skin_positions[0, 50] - skin_positions[0, 49]
        second = skin_positions[0, 51] - skin_positions[0, 50]
        turn = np.rad2deg(
            np.arccos(
                np.clip(
                    first @ second
                    / (np.linalg.norm(first) * np.linalg.norm(second)),
                    -1.0,
                    1.0,
                )
            )
        )
        self.assertAlmostEqual(turn, 45.0)
        # The source skeleton remains the original near-reversal.
        original_first = positions[0, 50] - positions[0, 49]
        original_second = positions[0, 51] - positions[0, 50]
        original_turn = np.rad2deg(
            np.arccos(
                np.clip(
                    original_first @ original_second
                    / (
                        np.linalg.norm(original_first)
                        * np.linalg.norm(original_second)
                    ),
                    -1.0,
                    1.0,
                )
            )
        )
        self.assertAlmostEqual(original_turn, 170.0)

    def test_anatomical_hand_skin_preserves_plausible_pinch_chain(self):
        poses = np.zeros((1, 55, 3), dtype=np.float64)
        rest_joints = np.zeros((55, 3), dtype=np.float64)
        parents = np.zeros(55, dtype=np.int64)
        parents[0] = -1
        parents[25], parents[26], parents[27] = 20, 25, 26
        rest_joints[25] = [1.0, 0.0, 0.0]
        rest_joints[26] = [2.0, 0.0, 0.0]
        rest_joints[27] = [3.0, 0.0, 0.0]
        poses[0, 25] = Rotation.from_euler("z", 50, degrees=True).as_rotvec()
        poses[0, 26] = Rotation.from_euler("z", 80, degrees=True).as_rotvec()
        poses[0, 27] = Rotation.from_euler("z", 60, degrees=True).as_rotvec()
        positions, original_global = global_joint_motion(
            poses, rest_joints, parents, np.zeros((1, 3))
        )

        skin_poses, skin_global, skin_positions = anatomical_hand_skinning_pose(
            poses,
            positions,
            rest_joints,
            parents,
            np.zeros((30, 3)),
        )

        np.testing.assert_allclose(skin_poses, poses, atol=1e-12)
        np.testing.assert_allclose(skin_global, original_global, atol=1e-12)
        np.testing.assert_allclose(skin_positions, positions, atol=1e-12)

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

    def test_native_rate_timeline_retains_saved_rows_without_pose_interpolation(self):
        native, times, aligned = native_rate_timeline(
            np.arange(10),
            np.array([1, 5, 9]),
            np.array([0.0, 1.0 / 30.0, 2.0 / 30.0]),
        )
        np.testing.assert_array_equal(native, np.arange(1, 10))
        np.testing.assert_array_equal(aligned, [0, 4, 8])
        np.testing.assert_allclose(times[[0, 4, 8]], [0.0, 1 / 30, 2 / 30])
        self.assertEqual(len(times), 9)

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
