import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from utils.smplx.cleanup import _filtered_finger_pose_outliers, clean_motion_arrays


class SmplxCleanupTests(unittest.TestCase):
    @staticmethod
    def _smplx_test_model(frame_count):
        poses = np.zeros((frame_count, 55, 3), dtype=np.float64)
        translations = np.zeros((frame_count, 3), dtype=np.float64)
        rest_joints = np.zeros((55, 3), dtype=np.float64)
        parents = np.concatenate(([-1], np.zeros(54, dtype=np.int64)))
        return poses, translations, rest_joints, parents

    def test_short_missing_finger_interval_uses_slerp(self):
        poses, translations, rest_joints, parents = self._smplx_test_model(10)
        poses[6:, 25, 2] = 0.6
        reliability = {
            finger: np.ones(10, dtype=bool) for finger in (
                "LIndex", "LMiddle", "LPinky", "LRing", "LThumb",
                "RIndex", "RMiddle", "RPinky", "RRing", "RThumb",
            )
        }
        reliability["LIndex"][4:6] = False

        result = clean_motion_arrays(
            poses,
            translations,
            rest_joints,
            parents,
            sample_rate_hz=10.0,
            finger_reliability=reliability,
            neutral_hand_pose=np.zeros((30, 3)),
            finger_short_gap_seconds=0.25,
        )

        np.testing.assert_allclose(result.poses[4:6, 25, 2], [0.2, 0.4])
        self.assertTrue(np.all(result.finger_imputed_mask[4:6, 0:3]))
        self.assertFalse(np.any(result.finger_imputed_mask[:, 3:]))

    def test_long_missing_finger_interval_returns_to_hand_mean(self):
        poses, translations, rest_joints, parents = self._smplx_test_model(20)
        poses[:, 25:28, 2] = 1.0
        reliability = {
            finger: np.ones(20, dtype=bool) for finger in (
                "LIndex", "LMiddle", "LPinky", "LRing", "LThumb",
                "RIndex", "RMiddle", "RPinky", "RRing", "RThumb",
            )
        }
        reliability["LIndex"][5:15] = False

        result = clean_motion_arrays(
            poses,
            translations,
            rest_joints,
            parents,
            sample_rate_hz=10.0,
            finger_reliability=reliability,
            neutral_hand_pose=np.zeros((30, 3)),
            finger_short_gap_seconds=0.25,
            finger_neutral_blend_seconds=0.2,
        )

        np.testing.assert_allclose(result.poses[7:13, 25:28], 0.0, atol=1e-12)
        np.testing.assert_allclose(result.poses[[4, 15], 25:28, 2], 1.0)
        self.assertEqual(result.report["finger_imputed_frame_count"], 10)

    def test_filtered_pose_burst_gets_per_finger_guard_interval(self):
        poses = np.zeros((50, 55, 3), dtype=np.float64)
        poses[25:, 25, 2] = 0.3

        reliability, mask, report = _filtered_finger_pose_outliers(
            poses,
            threshold_degrees=12.0,
            padding_frames=2,
        )

        self.assertEqual(np.flatnonzero(~reliability["LIndex"]).tolist(), list(range(22, 28)))
        self.assertTrue(np.all(mask[22:28, 0:3]))
        self.assertFalse(np.any(mask[:, 3:]))
        self.assertEqual(
            report["fingers"]["LIndex"]["transition_indices"], [24]
        )

    def test_hand_prior_limits_original_pca_coefficients(self):
        poses, translations, rest_joints, parents = self._smplx_test_model(20)
        components = np.zeros((24, 45), dtype=np.float64)
        components[:, :24] = np.eye(24)
        poses[:, 25, 0] = 6.0
        prior = {
            "componentsl": components,
            "componentsr": components,
            "hands_meanl": np.zeros(45),
            "hands_meanr": np.zeros(45),
        }

        result = clean_motion_arrays(
            poses,
            translations,
            rest_joints,
            parents,
            hand_pose_prior=prior,
            hand_prior_coefficient_limit=3.5,
        )

        np.testing.assert_allclose(result.poses[:, 25, 0], 3.5)
        self.assertTrue(np.all(result.hand_prior_constrained_mask[:, :15]))
        self.assertFalse(np.any(result.hand_prior_constrained_mask[:, 15:]))
        self.assertEqual(
            result.report["hand_prior_constraint"]["left"][
                "clipped_coefficient_count"
            ],
            20,
        )

    def test_zero_phase_lowpass_rejects_high_frequency_translation(self):
        sample_rate = 120.0
        time = np.arange(600, dtype=np.float64) / sample_rate
        low_frequency = 0.1 * np.sin(2.0 * np.pi * 2.0 * time)
        high_frequency = 0.01 * np.sin(2.0 * np.pi * 30.0 * time)
        translations = np.zeros((len(time), 3), dtype=np.float64)
        translations[:, 0] = low_frequency + high_frequency
        poses = np.zeros((len(time), 1, 3), dtype=np.float64)

        result = clean_motion_arrays(
            poses,
            translations,
            np.zeros((1, 3), dtype=np.float64),
            np.array([-1]),
            sample_rate_hz=sample_rate,
            lowpass_cutoff_hz=10.0,
            lowpass_order=4,
        )

        interior = slice(60, -60)
        before_error = np.sqrt(
            np.mean((translations[interior, 0] - low_frequency[interior]) ** 2)
        )
        after_error = np.sqrt(
            np.mean(
                (result.translations[interior, 0] - low_frequency[interior]) ** 2
            )
        )
        self.assertLess(after_error, 0.05 * before_error)
        self.assertEqual(result.report["parameters"]["lowpass_cutoff_hz"], 10.0)
        self.assertGreater(result.report["lowpass_modified_frame_count"], 0)

    def test_hand_cutoff_does_not_change_body_cutoff(self):
        sample_rate = 120.0
        time = np.arange(600, dtype=np.float64) / sample_rate
        poses = np.zeros((len(time), 55, 3), dtype=np.float64)
        signal = 0.2 * np.sin(2.0 * np.pi * 8.0 * time)
        poses[:, 1, 2] = signal
        poses[:, 25, 2] = signal

        result = clean_motion_arrays(
            poses,
            np.zeros((len(time), 3), dtype=np.float64),
            np.zeros((55, 3), dtype=np.float64),
            np.concatenate(([-1], np.zeros(54, dtype=np.int64))),
            sample_rate_hz=sample_rate,
            lowpass_cutoff_hz=10.0,
            hand_lowpass_cutoff_hz=6.0,
            lowpass_order=4,
        )

        interior = slice(60, -60)
        body_amplitude = np.std(result.poses[interior, 1, 2])
        hand_amplitude = np.std(result.poses[interior, 25, 2])
        self.assertLess(hand_amplitude, 0.2 * body_amplitude)
        self.assertEqual(
            result.report["parameters"]["hand_lowpass_cutoff_hz"], 6.0
        )

    def test_short_rotation_excursion_is_interpolated(self):
        poses = np.zeros((20, 2, 3), dtype=np.float64)
        poses[10, 0, 2] = np.pi / 2.0
        translations = np.zeros((20, 3), dtype=np.float64)
        rest_joints = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        parents = np.array([-1, 0])

        result = clean_motion_arrays(
            poses,
            translations,
            rest_joints,
            parents,
            jump_floor_m=0.05,
            rotation_floor_degrees=45.0,
            max_excursion_frames=5,
        )

        self.assertEqual(np.flatnonzero(result.modified_mask).tolist(), [10])
        np.testing.assert_allclose(result.poses, 0.0, atol=1e-12)
        self.assertGreater(result.report["before"]["position_jump_entries"], 0)
        self.assertEqual(result.report["after"]["position_jump_entries"], 0)

    def test_long_motion_segment_is_preserved(self):
        poses = np.zeros((20, 2, 3), dtype=np.float64)
        poses[5:13, 0, 2] = np.pi / 2.0
        translations = np.zeros((20, 3), dtype=np.float64)
        rest_joints = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        parents = np.array([-1, 0])

        result = clean_motion_arrays(
            poses,
            translations,
            rest_joints,
            parents,
            max_excursion_frames=5,
        )

        self.assertFalse(np.any(result.modified_mask))
        np.testing.assert_array_equal(result.poses, poses)


if __name__ == "__main__":
    unittest.main()
