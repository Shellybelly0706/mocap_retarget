import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from utils.smplx.semantic_hand import (
    _blend_hand_pose,
    _choose_soft_blend,
    _grasp_soft_loss,
    _load_object_surface_points,
    _pinch_soft_loss,
    _temporal_blend_envelope,
    nearest_indices,
)
from utils.smplx.kinematics import full_pose


class SemanticHandTests(unittest.TestCase):
    def test_nearest_mapping_preserves_ids_and_chooses_earlier_ties(self):
        reference = np.array([1, 5, 9], dtype=np.int64)
        values = np.array([0, 1, 3, 4, 6, 9, 12], dtype=np.int64)
        np.testing.assert_array_equal(
            nearest_indices(reference, values),
            np.array([0, 0, 0, 1, 1, 2, 2]),
        )

    def test_hand_blend_has_exact_rotation_endpoints(self):
        original = np.zeros((2, 15, 3), dtype=np.float64)
        target = np.zeros((15, 3), dtype=np.float64)
        target[:, 1] = np.deg2rad(80.0)
        result = _blend_hand_pose(original, target, np.array([0.0, 1.0]))
        np.testing.assert_allclose(
            Rotation.from_rotvec(result[0]).as_matrix(),
            Rotation.from_rotvec(original[0]).as_matrix(),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            Rotation.from_rotvec(result[1]).as_matrix(),
            Rotation.from_rotvec(target).as_matrix(),
            atol=1e-12,
        )

    def test_hand_blend_stays_continuous_across_rotation_log_branch(self):
        original = np.zeros((5, 15, 3), dtype=np.float64)
        original[:, :, 0] = np.deg2rad(
            np.array([-178.0, -179.0, -180.0, -181.0, -182.0])[:, None]
        )
        target = np.zeros((15, 3), dtype=np.float64)
        result = _blend_hand_pose(original, target, np.full(5, 0.5))
        rotations = Rotation.from_rotvec(result[:, 0]).as_matrix()
        relative = np.einsum("fji,fjk->fik", rotations[:-1], rotations[1:])
        steps = np.rad2deg(Rotation.from_matrix(relative).magnitude())
        np.testing.assert_allclose(steps, 0.5, atol=1e-10)

    def test_temporal_envelope_eases_both_sides_without_reducing_required_blend(self):
        amount = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
        result = _temporal_blend_envelope(amount, transition_frames=3)
        np.testing.assert_allclose(
            result,
            np.array(
                [
                    7.0 / 27.0,
                    20.0 / 27.0,
                    1.0,
                    1.0,
                    20.0 / 27.0,
                    7.0 / 27.0,
                ]
            ),
        )
        self.assertTrue(np.all(result >= amount))

    def test_temporal_envelope_can_be_disabled(self):
        amount = np.array([0.0, 0.75, 0.0])
        result = _temporal_blend_envelope(amount, transition_frames=0)
        np.testing.assert_array_equal(result, amount)
        self.assertIsNot(result, amount)

    def test_pinch_soft_loss_uses_index_and_middle(self):
        settings = {"pinch_target_m": 0.01, "pinch_soft_scale_m": 0.01}
        loss = _pinch_soft_loss(
            {
                "thumb_index_m": np.array([0.01, 0.03]),
                "thumb_middle_m": np.array([0.03, 0.01]),
            },
            settings,
        )
        np.testing.assert_allclose(loss, [4.0, 4.0])

    def test_soft_blend_preserves_source_for_zero_confidence(self):
        blend = np.array([0.0, 0.25, 0.5])
        losses = np.array([[4.0, 4.0], [1.0, 1.0], [0.0, 0.0]])
        selected = _choose_soft_blend(
            losses,
            blend,
            np.array([1.0, 0.0]),
            semantic_weight=1.0,
            preservation_weight=8.0,
        )
        np.testing.assert_allclose(selected, [0.25, 0.0])

    def test_grasp_loss_is_distance_to_surface_samples(self):
        loss = _grasp_soft_loss(
            np.array([[0.005] * 5, [0.025] * 5]),
            {"grasp_surface_target_m": 0.005, "grasp_soft_scale_m": 0.01},
        )
        np.testing.assert_allclose(loss, [0.0, 4.0])

    def test_moving_object_surface_uses_exact_frame_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "surface.npz"
            np.savez(
                path,
                surface_points=np.array([[[1.0, 0.0, 0.0]], [[3.0, 0.0, 0.0]]]),
                source_frame_numbers=np.array([1, 3]),
                units=np.asarray("m"),
                coordinate_system=np.asarray("smplx_fit_world"),
            )
            points, available = _load_object_surface_points(path, np.array([1, 2, 3]))
            np.testing.assert_array_equal(available, [True, False, True])
            self.assertTrue(np.isnan(points[1]).all())

    def test_full_pose_applies_layer_without_replacing_base_hand(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "motion.npz"
            base = np.zeros((2, 90), dtype=np.float64)
            layer = np.ones((2, 90), dtype=np.float64) * 0.2
            np.savez(
                path,
                trans=np.zeros((2, 3)),
                root_orient=np.zeros((2, 3)),
                pose_body=np.zeros((2, 63)),
                pose_hand=base,
                semantic_hand_completion_pose_hand=layer,
            )
            with np.load(path) as result:
                pose = full_pose(result)
                np.testing.assert_array_equal(result["pose_hand"], base)
            np.testing.assert_allclose(pose[:, 25:].reshape(2, 90), layer)

    def test_semantic_layer_precedes_staged_hand_layer(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "motion.npz"
            base = np.zeros((1, 90), dtype=np.float64)
            staged = np.ones((1, 90), dtype=np.float64) * 0.1
            semantic = np.ones((1, 90), dtype=np.float64) * 0.2
            np.savez(
                path,
                trans=np.zeros((1, 3)),
                root_orient=np.zeros((1, 3)),
                pose_body=np.zeros((1, 63)),
                pose_hand=base,
                staged_hand_pose_hand=staged,
                semantic_hand_completion_pose_hand=semantic,
            )
            with np.load(path) as result:
                pose = full_pose(result)
                np.testing.assert_array_equal(result["pose_hand"], base)
                np.testing.assert_array_equal(result["staged_hand_pose_hand"], staged)
            np.testing.assert_allclose(pose[:, 25:].reshape(1, 90), semantic)

    def test_full_pose_selects_staged_layer_without_changing_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "motion.npz"
            base = np.zeros((1, 90), dtype=np.float64)
            staged = np.ones((1, 90), dtype=np.float64) * 0.1
            np.savez(
                path,
                trans=np.zeros((1, 3)),
                root_orient=np.zeros((1, 3)),
                pose_body=np.zeros((1, 63)),
                pose_hand=base,
                staged_hand_pose_hand=staged,
            )
            with np.load(path) as result:
                pose = full_pose(result)
                np.testing.assert_array_equal(result["pose_hand"], base)
            np.testing.assert_allclose(pose[:, 25:].reshape(1, 90), staged)

    def test_full_pose_selects_repaired_body_layer_without_changing_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "motion.npz"
            source_body = np.zeros((1, 63), dtype=np.float64)
            staged_body = np.ones((1, 63), dtype=np.float64) * 0.1
            np.savez(
                path,
                trans=np.zeros((1, 3)),
                root_orient=np.zeros((1, 3)),
                pose_body=source_body,
                staged_hand_pose_body=staged_body,
                pose_hand=np.zeros((1, 90)),
            )
            with np.load(path) as result:
                pose = full_pose(result)
                np.testing.assert_array_equal(result["pose_body"], source_body)
            np.testing.assert_allclose(pose[:, 1:22].reshape(1, 63), staged_body)


if __name__ == "__main__":
    unittest.main()
