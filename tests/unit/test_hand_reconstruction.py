import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.markers.gap_filling import GapFillSettings, propose_short_gap_positions
from reconstruction.smplx.hand_reconstruction import (
    HandFitSettings,
    _anatomy_soft_loss,
    _bounded_anatomical_pose,
    _from_wrist_local,
    _freeze_stationary_hand_pca,
    _finger_rotation_temporal_loss,
    _hand_temporal_loss,
    _layout_status,
    _semantic_losses,
    _to_wrist_local,
    filter_stationary_fingertip_motion,
    project_hand_pose_to_pca,
    repair_short_wrist_flips,
)


class GapProposalTests(unittest.TestCase):
    @staticmethod
    def _rigid_markers(frame_count=60):
        time = np.arange(frame_count, dtype=np.float64) / 120.0
        translation = np.stack(
            (0.2 * time, 0.02 * np.sin(2 * np.pi * time), np.zeros_like(time)),
            axis=1,
        )
        offsets = np.array(
            [[0.0, 0.0, 0.0], [0.04, 0.0, 0.0], [0.0, 0.05, 0.0]]
        )
        return time, translation[:, None] + offsets[None]

    def test_short_internal_gap_produces_separate_confident_candidates(self):
        time, positions = self._rigid_markers()
        original = positions.copy()
        valid = np.ones(positions.shape[:2], dtype=bool)
        valid[25:30, 0] = False
        positions[~valid] = np.nan
        result = propose_short_gap_positions(
            positions,
            valid,
            time,
            GapFillSettings(
                maximum_gap_frames=8,
                minimum_auxiliaries=2,
                minimum_pair_samples=20,
                maximum_distance_std_m=0.002,
            ),
        )

        self.assertTrue(np.isfinite(result.positions[25:30, 0]).all())
        self.assertTrue(np.all(result.confidence[25:30, 0] > 0.0))
        np.testing.assert_allclose(
            result.positions[25:30, 0], original[25:30, 0], atol=0.01
        )
        self.assertTrue(np.isnan(positions[25:30, 0]).all())
        self.assertTrue(np.isnan(result.positions[valid]).all())

    def test_long_and_boundary_gaps_remain_without_candidates(self):
        time, positions = self._rigid_markers()
        valid = np.ones(positions.shape[:2], dtype=bool)
        valid[:3, 0] = False
        valid[20:35, 1] = False
        positions[~valid] = np.nan
        result = propose_short_gap_positions(
            positions,
            valid,
            time,
            GapFillSettings(
                maximum_gap_frames=8,
                minimum_auxiliaries=1,
                minimum_pair_samples=20,
                maximum_distance_std_m=0.002,
            ),
        )

        self.assertTrue(np.isnan(result.positions[:3, 0]).all())
        self.assertTrue(np.isnan(result.positions[20:35, 1]).all())
        self.assertFalse(result.confidence.any())


class PcaParameterizationTests(unittest.TestCase):
    def test_stationary_palm_filters_tip_motion_until_label_changes(self):
        frames = 5
        local = np.zeros((frames, 2, 3), dtype=np.float64)
        local[:, :, 0] = np.arange(frames)[:, None] * 0.01
        valid = np.ones((frames, 2), dtype=bool)
        wrist_positions = np.zeros((frames, 2, 3), dtype=np.float64)
        wrist_rotations = np.repeat(
            np.eye(3)[None, None], frames * 2, axis=0
        ).reshape(frames, 2, 3, 3)
        labels = np.full((frames, 2), "", dtype="<U9")
        labels[:3, 1] = "grasp"
        labels[3:, 1] = "pinch"
        confidence = (labels != "").astype(np.float64)

        filtered, stationary, replaced, report = (
            filter_stationary_fingertip_motion(
                local,
                valid,
                ("RIndex", "RHandIn"),
                np.array([1, 1]),
                wrist_positions,
                wrist_rotations,
                labels,
                confidence,
            )
        )

        np.testing.assert_allclose(filtered[:, 0, 0], [0.0, 0.0, 0.0, 0.03, 0.03])
        np.testing.assert_allclose(filtered[:, 1], local[:, 1])
        np.testing.assert_array_equal(
            stationary[:, 1], [False, True, True, False, True]
        )
        np.testing.assert_array_equal(
            replaced[:, 0], [False, True, True, False, True]
        )
        self.assertEqual(report["filtered_sample_count"], 3)

    def test_final_pca_pose_is_exactly_frozen_on_stationary_transitions(self):
        import torch

        source = torch.zeros((4, 2, 24))
        source[:, :, 0] = torch.tensor([0.0, 1.0, 2.0, 3.0])[:, None]
        correction = torch.zeros_like(source)
        stationary = torch.tensor(
            [[False, False], [True, False], [True, False], [False, False]]
        )

        result = _freeze_stationary_hand_pca(
            correction, source, stationary
        )
        final_pose = source + result

        torch.testing.assert_close(final_pose[:, 0, 0], torch.tensor([0.0, 0.0, 0.0, 3.0]))
        torch.testing.assert_close(final_pose[:, 1, 0], torch.tensor([0.0, 1.0, 2.0, 3.0]))

    def test_slow_palm_drift_does_not_accumulate_as_one_stationary_run(self):
        frames = 5
        wrist_positions = np.zeros((frames, 2, 3), dtype=np.float64)
        wrist_positions[:, 1, 0] = np.arange(frames) * 0.0006
        wrist_rotations = np.broadcast_to(
            np.eye(3), (frames, 2, 3, 3)
        ).copy()
        labels = np.full((frames, 2), "", dtype="<U9")
        labels[:, 1] = "open"

        _, stationary, _, _ = filter_stationary_fingertip_motion(
            np.zeros((frames, 1, 3)),
            np.ones((frames, 1), dtype=bool),
            ("RIndex",),
            np.array([1]),
            wrist_positions,
            wrist_rotations,
            labels,
            (labels != "").astype(np.float64),
        )

        np.testing.assert_array_equal(
            stationary[:, 1], [False, True, False, True, False]
        )

    def test_short_paired_wrist_flip_is_repaired_without_changing_source(self):
        from scipy.spatial.transform import Rotation

        pose = np.zeros((20, 63), dtype=np.float64)
        body = pose.reshape(20, 21, 3)
        body[7:12, 18, 1] = np.deg2rad(60.0)
        body[7:12, 20, 0] = np.deg2rad(150.0)
        original = pose.copy()

        repaired, mask, report = repair_short_wrist_flips(
            pose, np.arange(100, 120)
        )
        rotations = Rotation.from_rotvec(
            repaired.reshape(20, 21, 3)[:, 20]
        )
        elbow_rotations = Rotation.from_rotvec(
            repaired.reshape(20, 21, 3)[:, 18]
        )
        steps = np.rad2deg((rotations[:-1].inv() * rotations[1:]).magnitude())
        elbow_steps = np.rad2deg(
            (elbow_rotations[:-1].inv() * elbow_rotations[1:]).magnitude()
        )

        np.testing.assert_array_equal(pose, original)
        self.assertTrue(mask[7:12, 1].all())
        self.assertFalse(mask[:, 0].any())
        self.assertLess(float(steps.max()), 1e-10)
        self.assertLess(float(elbow_steps.max()), 1e-10)
        self.assertEqual(report["intervals"][0]["first_repaired_source_frame"], 107)
        self.assertEqual(report["intervals"][0]["last_repaired_source_frame"], 111)
        self.assertEqual(
            report["intervals"][0]["repaired_body_joints"],
            ["right_elbow", "right_wrist"],
        )

    def test_isolated_large_wrist_motion_is_not_silently_repaired(self):
        pose = np.zeros((20, 63), dtype=np.float64)
        pose.reshape(20, 21, 3)[10:, 20, 0] = np.deg2rad(120.0)

        repaired, mask, report = repair_short_wrist_flips(pose)

        np.testing.assert_array_equal(repaired, pose)
        self.assertFalse(mask.any())
        self.assertEqual(len(report["unmatched_large_steps"]), 1)

    def test_missing_evidence_increases_temporal_smoothing_penalty(self):
        import torch

        times = torch.tensor([0.0, 0.1, 0.2, 0.3])
        q = torch.zeros((4, 2, 24))
        q[2:, :, 0] = 1.0
        observed = torch.ones((4, 2))
        missing = observed.clone()
        missing[1:3, 0] = 0.0

        base_velocity, base_acceleration = _hand_temporal_loss(
            q, times, observed, missing_multiplier=6.0
        )
        smooth_velocity, smooth_acceleration = _hand_temporal_loss(
            q, times, missing, missing_multiplier=6.0
        )

        self.assertGreater(float(smooth_velocity), float(base_velocity))
        self.assertGreater(float(smooth_acceleration), float(base_acceleration))

    def test_missing_single_finger_increases_its_rotation_penalty(self):
        import torch

        times = torch.tensor([0.0, 0.1, 0.2, 0.3])
        pose = torch.zeros((4, 2, 15, 3))
        pose[2:, 1, 7, 0] = 0.5
        observed = torch.ones((4, 2, 15))
        pinky_missing = observed.clone()
        pinky_missing[1:3, 1, 6:9] = 0.0

        base_velocity, base_acceleration = _finger_rotation_temporal_loss(
            pose, times, observed, missing_multiplier=10.0
        )
        missing_velocity, missing_acceleration = _finger_rotation_temporal_loss(
            pose, times, pinky_missing, missing_multiplier=10.0
        )

        self.assertGreater(float(missing_velocity), float(base_velocity))
        self.assertGreater(float(missing_acceleration), float(base_acceleration))

    def test_grasp_without_object_surface_is_skipped(self):
        import torch

        frames = 3
        semantics = [
            "LThumb", "LIndex", "LMiddle", "LRing", "LPinky",
            "RThumb", "RIndex", "RMiddle", "RRing", "RPinky",
        ]
        semantic_indices = {
            semantic: index for index, semantic in enumerate(semantics)
        }
        names = np.full((frames, 2), "grasp", dtype="<U9")
        predicted = torch.zeros((frames, len(semantics), 3))
        q = torch.zeros((frames, 2, 24))
        confidence = torch.ones((frames, 2))
        object_surface = torch.empty((frames, 0, 3))
        object_available = torch.zeros(frames, dtype=torch.bool)

        semantic_loss, contact_loss = _semantic_losses(
            predicted,
            predicted,
            q,
            names,
            confidence,
            object_surface,
            object_available,
            semantic_indices,
            HandFitSettings(),
        )

        self.assertEqual(float(semantic_loss), 0.0)
        self.assertEqual(float(contact_loss), 0.0)

    def test_wrist_local_transform_round_trip_preserves_both_hands(self):
        angle = np.pi / 4.0
        rotation = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        wrist_rotations = np.stack((np.stack((rotation, rotation.T)),) * 2)
        wrist_positions = np.array(
            [[[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]]] * 2
        )
        marker_sides = np.array([0, 1])
        world = np.array(
            [
                [[1.1, 2.2, 3.3], [-0.8, 0.6, 2.4]],
                [[0.9, 2.4, 3.1], [-1.2, 0.7, 1.8]],
            ]
        )
        local = _to_wrist_local(
            world, marker_sides, wrist_positions, wrist_rotations
        )
        recovered = _from_wrist_local(
            local, marker_sides, wrist_positions, wrist_rotations
        )
        np.testing.assert_allclose(recovered, world, atol=1e-12)

    def test_provisional_layout_requires_explicit_experiment_opt_in(self):
        layout = {"layout_metadata": {"status": "trajectory-inferred; inspect"}}
        with self.assertRaisesRegex(ValueError, "provisional"):
            _layout_status(layout, False)
        self.assertEqual(_layout_status(layout, True), "trajectory-inferred; inspect")

    def test_source_pose_projects_exactly_to_its_24_dimensional_pca_space(self):
        rng = np.random.default_rng(42)
        means = rng.normal(scale=0.1, size=(2, 45))
        components = np.stack((np.eye(45)[:24], np.eye(45)[::-1][:24]))
        expected = rng.normal(size=(8, 2, 24))
        hand = means[None] + np.einsum("fsc,scj->fsj", expected, components)
        source = hand.reshape(8, 90)
        original = source.copy()

        coefficients, reconstruction, report = project_hand_pose_to_pca(
            source, means, components
        )

        np.testing.assert_allclose(coefficients, expected, atol=1e-12)
        np.testing.assert_allclose(reconstruction, source, atol=1e-12)
        np.testing.assert_array_equal(source, original)
        self.assertLess(report["left"]["maximum_axis_angle_vector_error"], 1e-12)

    def test_anatomy_penalty_is_soft_and_detects_off_axis_finger_twist(self):
        import torch

        means = torch.zeros((2, 15, 3))
        neutral = torch.zeros((4, 2, 15, 3))
        self.assertEqual(
            float(_anatomy_soft_loss(neutral, means)),
            0.0,
        )

        twisted = neutral.clone()
        twisted[:, :, 1, 2] = np.deg2rad(100.0)
        penalty = _anatomy_soft_loss(twisted, means)
        self.assertGreater(float(penalty), 0.0)

    def test_anatomy_penalty_allows_tolerance_but_rejects_joint_reversal(self):
        import torch

        means = torch.zeros((2, 15, 3))
        plausible = torch.zeros((1, 2, 15, 3))
        plausible[:, :, 1, 0] = np.deg2rad(60.0)
        plausible[:, :, 2, 0] = np.deg2rad(45.0)
        plausible_loss = _anatomy_soft_loss(plausible, means)

        reversed_joint = plausible.clone()
        reversed_joint[:, :, 1, 0] = np.deg2rad(170.0)
        reversed_loss = _anatomy_soft_loss(reversed_joint, means)

        self.assertEqual(float(plausible_loss), 0.0)
        self.assertGreater(float(reversed_loss), float(plausible_loss) + 1.0)

    def test_bounded_pose_orders_dip_pip_mcp_ranges_and_caps_twist(self):
        import torch

        means = torch.zeros((2, 15, 3))
        pose = torch.zeros((1, 2, 15, 3))
        pose[:, :, 0] = torch.tensor(
            [np.deg2rad(170.0), np.deg2rad(70.0), np.deg2rad(50.0)]
        )
        pose[:, :, 1, 0] = np.deg2rad(170.0)
        pose[:, :, 2, 0] = np.deg2rad(170.0)

        bounded = _bounded_anatomical_pose(pose, means)

        self.assertAlmostEqual(
            float(torch.rad2deg(torch.linalg.norm(bounded[0, 0, 0]))),
            75.0,
            places=3,
        )
        self.assertAlmostEqual(
            float(torch.rad2deg(torch.linalg.norm(bounded[0, 0, 1]))),
            60.0,
            places=3,
        )
        self.assertAlmostEqual(
            float(torch.rad2deg(torch.linalg.norm(bounded[0, 0, 2]))),
            45.0,
            places=3,
        )

    def test_bounded_pose_treats_full_turn_as_identity(self):
        import torch

        means = torch.zeros((2, 15, 3))
        pose = torch.zeros((1, 2, 15, 3))
        pose[:, :, 0, 0] = 2.0 * np.pi

        bounded = _bounded_anatomical_pose(pose, means)

        self.assertAlmostEqual(
            float(torch.linalg.norm(bounded[0, 0, 0])), 0.0, places=5
        )

    def test_pip_and_dip_are_projected_to_directional_hinges(self):
        import torch

        means = torch.zeros((2, 15, 3))
        axes = torch.zeros((2, 15, 3))
        axes[..., 0] = 1.0
        pose = torch.zeros((1, 2, 15, 3))
        pose[:, :, 1] = torch.tensor(
            [np.deg2rad(30.0), np.deg2rad(20.0), 0.0]
        )
        pose[:, :, 2] = torch.tensor(
            [np.deg2rad(50.0), 0.0, np.deg2rad(20.0)]
        )
        pose[:, :, 4, 0] = np.deg2rad(-30.0)

        bounded = _bounded_anatomical_pose(pose, means, axes)

        np.testing.assert_allclose(
            np.rad2deg(bounded[0, 0, 1].numpy()),
            [30.0, 0.0, 0.0],
            atol=1e-3,
        )
        np.testing.assert_allclose(
            np.rad2deg(bounded[0, 0, 2].numpy()),
            [45.0, 0.0, 0.0],
            atol=1e-3,
        )
        self.assertAlmostEqual(
            float(torch.rad2deg(bounded[0, 0, 4, 0])),
            5.0,
            places=3,
        )

    def test_hinge_limits_are_absolute_not_relative_to_mano_mean(self):
        import torch

        means = torch.zeros((2, 15, 3))
        means[:, 1, 0] = np.deg2rad(40.0)
        means[:, 2, 0] = np.deg2rad(20.0)
        axes = torch.zeros((2, 15, 3))
        axes[..., 0] = 1.0
        pose = torch.zeros((1, 2, 15, 3))
        pose[:, :, 1, 0] = np.deg2rad(-10.0)
        pose[:, :, 2, 0] = np.deg2rad(-15.0)

        bounded = _bounded_anatomical_pose(pose, means, axes)

        self.assertAlmostEqual(
            float(torch.rad2deg(bounded[0, 0, 1, 0])), 5.0, places=3
        )
        self.assertAlmostEqual(
            float(torch.rad2deg(bounded[0, 0, 2, 0])), 3.0, places=3
        )

    def test_mcp_retains_flexion_and_abduction_but_removes_twist(self):
        import torch

        means = torch.zeros((2, 15, 3))
        flexion = torch.zeros((2, 15, 3))
        flexion[..., 0] = 1.0
        abduction = torch.zeros((2, 5, 3))
        abduction[..., 1] = 1.0
        pose = torch.zeros((1, 2, 15, 3))
        pose[:, :, 6] = torch.tensor(
            [np.deg2rad(40.0), np.deg2rad(35.0), np.deg2rad(30.0)]
        )

        bounded = _bounded_anatomical_pose(
            pose, means, flexion, abduction
        )

        np.testing.assert_allclose(
            np.rad2deg(bounded[0, 0, 6].numpy()),
            [40.0, 20.0, 0.0],
            atol=1e-3,
        )

    def test_directional_anatomy_loss_detects_small_pip_twist(self):
        import torch

        means = torch.zeros((2, 15, 3))
        axes = torch.zeros((2, 15, 3))
        axes[..., 0] = 1.0
        pose = torch.zeros((1, 2, 15, 3))
        pose[:, :, 1, 1] = np.deg2rad(20.0)

        magnitude_only = _anatomy_soft_loss(pose, means)
        directional = _anatomy_soft_loss(pose, means, axes)

        self.assertEqual(float(magnitude_only), 0.0)
        self.assertGreater(float(directional), 0.0)


if __name__ == "__main__":
    unittest.main()
