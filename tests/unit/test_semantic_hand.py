import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from utils.smplx.semantic_hand import (
    _blend_hand_pose,
    _temporal_blend_envelope,
    nearest_indices,
)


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


if __name__ == "__main__":
    unittest.main()
