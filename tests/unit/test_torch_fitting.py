"""Numerical and provenance checks for the experimental GPU marker fitter."""

import importlib.util
import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from utils.optitrack.c3d import load_c3d_module
from utils.paths import MOSHPP_DIR
from utils.smplx.torch_data import fit_triangle_attachment, prepare_observations, rigid_initialization


class MarkerDataTests(unittest.TestCase):
    def test_surface_attachment_recovers_one_barycentric_point_across_poses(self):
        triangles = np.array([[[[0, 0, 0], [1, 0, 0], [0, 1, 0]]],
                              [[[0, 0, 1], [0, 1, 1], [-1, 0, 1]]]], dtype=float)
        weights = np.array([0.2, 0.3, 0.5])
        target = (triangles[:, 0] * weights[:, None]).sum(axis=1)
        face, recovered, error = fit_triangle_attachment(triangles, target)
        self.assertEqual(face, 0)
        np.testing.assert_allclose(recovered, weights, atol=1e-12)
        self.assertLess(error, 1e-20)

    def test_forehead_attachment_stays_on_anatomical_midline_after_head_rotation(self):
        from utils.smplx.head_constraints import fit_midline_attachment
        triangle = np.array([[[-1., 0, 0], [1., 0, 0], [0, 1, 1]]])
        rotation = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        posed = np.stack((triangle, triangle @ rotation.T + [2, 3, 4]))
        desired = np.array([0., 0.3, 0.3])
        target = np.stack((desired, desired @ rotation.T + [2, 3, 4]))
        face, weights, error = fit_midline_attachment(posed, target, triangle)
        point = (triangle[face] * weights[:, None]).sum(axis=0)
        np.testing.assert_allclose(point, desired, atol=1e-10)
        self.assertAlmostEqual(point[0], 0, places=10)
        self.assertTrue(np.all(weights >= 0))
        self.assertLess(error, 1e-20)
        # A lateral target cannot move a calibrated forehead attachment off-plane.
        _, weights, _ = fit_midline_attachment(posed[:1], target[:1]+[0.4,0,0], triangle)
        self.assertAlmostEqual(float((triangle[0]*weights[:,None]).sum(axis=0)[0]), 0, places=10)

    def test_midline_constraint_fails_when_no_candidate_surface_crosses_it(self):
        from utils.smplx.head_constraints import fit_midline_attachment
        triangle = np.array([[[1., 0, 0], [2., 0, 0], [1, 1, 1]]])
        with self.assertRaisesRegex(ValueError, "sagittal"):
            fit_midline_attachment(triangle[None], np.zeros((1,3)), triangle)

    def test_attachment_stays_on_surface_when_target_is_outside_triangle(self):
        triangle = np.array([[[[0, 0, 0], [1, 0, 0], [0, 1, 0]]]], dtype=float)
        _, weights, _ = fit_triangle_attachment(triangle, np.array([[2, 0.5, 0.01]]), offset=0.01)
        self.assertTrue(np.all(weights >= 0))
        self.assertAlmostEqual(weights.sum(), 1)
        np.testing.assert_allclose(weights, [0, 1, 0])

    def test_kabsch_initialization_and_missing_frames(self):
        template = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        rotation = np.diag([-1., -1., 1.])
        target = np.tile(template @ rotation.T + [2, 3, 4], (3, 1, 1))
        valid = np.ones((3, 4), dtype=bool)
        valid[0] = False
        target[0] = np.nan
        roots, translations = rigid_initialization(template, target, valid)
        np.testing.assert_allclose(translations, np.tile([2, 3, 4], (3, 1)), atol=1e-12)
        self.assertTrue(np.isfinite(roots).all())
        self.assertTrue(np.isnan(target[0]).all())

    def test_source_rows_units_missing_observations_and_exclusions_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            capture, layout = folder / "capture.c3d", folder / "layout.json"
            c3d = load_c3d_module(MOSHPP_DIR / "src/moshpp/tools/c3d.py")
            frames = []
            for index in range(10):
                points = np.array([[100, 200, 1000, 0, 1], [200, 200, 1000, 0, 1],
                                   [100, 300, 1000, 0, 1], [50, 50, 50, 0, 1]], dtype=float)
                if index == 4:
                    points[:3, 3:] = -1
                frames.append((points, np.empty((0, 0))))
            writer = c3d.Writer(point_rate=120, point_units="mm")
            writer.add_frames(frames)
            with warnings.catch_warnings(), capture.open("wb") as stream:
                warnings.simplefilter("ignore")
                writer.write(stream, ["Body:A", "Body:B", "Body:C", "Body:CustomMarker1"])
            layout.write_text(json.dumps({"surface_model_type": "smplx", "markersets": [
                {"type": "body", "distance_from_skin": 0, "indices": {"A": 0, "B": 1, "C": 2}}]}))
            original = capture.read_bytes(), layout.read_bytes()
            data = prepare_observations(capture, layout, subject_prefix="Body", start_frame=2,
                                         frame_count=6, sample_step=2, source_up="z")
            np.testing.assert_array_equal(data.rows, [2, 4, 6])
            np.testing.assert_array_equal(data.frame_numbers, [3, 5, 7])
            np.testing.assert_allclose(data.times, np.array([2, 4, 6]) / 120)
            np.testing.assert_allclose(data.positions[0, 0], [0.1, 1.0, -0.2])
            self.assertTrue(np.isnan(data.positions[1]).all())
            self.assertFalse(data.valid[1].any())
            self.assertEqual(data.report["excluded_capture_markers"], ["Body:CustomMarker1"])
            self.assertEqual(original, (capture.read_bytes(), layout.read_bytes()))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional in data-only environments")
class TorchLossTests(unittest.TestCase):
    def test_nan_markers_do_not_pollute_loss_or_gradients(self):
        import torch
        from utils.smplx.torch_fitting import masked_marker_loss

        predicted = torch.tensor([[[1., 0, 0], [2., 0, 0]]], requires_grad=True)
        observed = torch.tensor([[[0., 0, 0], [float("nan"), 0, 0]]])
        loss = masked_marker_loss(predicted, observed, torch.tensor([[True, False]]), 0.01)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(predicted.grad).all())
        torch.testing.assert_close(predicted.grad[0, 1], torch.zeros(3))

    def test_temporal_regularization_respects_source_time_steps(self):
        import torch
        from utils.smplx.torch_fitting import temporal_loss

        body = torch.eye(3).reshape(1, 1, 3, 3).repeat(2, 21, 1, 1)
        trans = torch.tensor([[0., 0, 0], [1., 0, 0]])
        hands = torch.zeros(2, 90)
        fast = temporal_loss(body, trans, hands, torch.tensor([0., 0.1]))
        slow = temporal_loss(body, trans, hands, torch.tensor([0., 0.2]))
        torch.testing.assert_close(fast, 4 * slow)

    def test_completed_fit_provenance_is_not_overwritten_on_rerun(self):
        from utils.smplx.torch_fitting import FitSettings
        from utils.smplx.torch_pipeline import run_torch_fit

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            saved = folder / "fitting_report.json"
            preflight = folder / "preflight_report.json"
            saved.write_text('{"fit_completed": true}')
            preflight.write_text('{"source": "original capture"}')
            before = {p.name: p.read_bytes() for p in (saved, preflight)}
            with patch("utils.smplx.torch_pipeline.preflight", return_value=(None, {"ready": True})):
                with self.assertRaises(FileExistsError):
                    run_torch_fit(Path("other.c3d"), Path("layout.json"), folder,
                                  model_path=Path("model.npz"), vposer_dir=Path("prior"),
                                  settings=FitSettings(), device="cpu")
            self.assertEqual(before, {p.name: p.read_bytes() for p in (saved, preflight)})

    def test_explicit_cuda_request_never_silently_falls_back_to_cpu(self):
        from utils.smplx.torch_fitting import select_device

        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA requested"):
                select_device("cuda")

    def test_missing_vposer_weights_do_not_fall_back_to_random_network(self):
        from utils.smplx.vposer import find_vposer_files

        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                find_vposer_files(Path(temporary))

    def test_official_multi_checkpoint_archive_selects_highest_epoch(self):
        from utils.smplx.vposer import find_vposer_files

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "V02_05.yaml").touch()
            (folder / "snapshots").mkdir()
            for epoch in (8, 13):
                (folder / f"snapshots/V02_05_epoch={epoch:02d}_val_loss=0.03.ckpt").touch()
            _, selected = find_vposer_files(folder)
            self.assertIn("epoch=13", selected.name)

@unittest.skipUnless(importlib.util.find_spec('smplx') and
                     (ROOT / 'assets/avatar/smplx/SMPLX_NEUTRAL.npz').is_file(),
                     'Requires the optional PyTorch SMPL-X package and licensed model')
class RealModelExportTests(unittest.TestCase):
    def test_saved_pose_skin_and_frozen_legs_match_the_pytorch_forward_model(self):
        import torch
        from scipy.spatial.transform import Rotation
        from types import SimpleNamespace
        from utils.smplx.torch_fitting import FitSettings, SurfaceMarkerModel
        from utils.smplx.kinematics import full_pose, prepare_motion, pose_blend_features, skinned_vertices_at_frame
        from utils.smplx.models import SMPLX_TO_MUJOCO
        from utils.smplx.anatomy import LOWER_BODY_JOINTS

        class TestPrior(torch.nn.Module):
            latent_size = 3
            def forward(self, latent):
                from smplx.lbs import batch_rodrigues
                return batch_rodrigues(latent[:, None].expand(-1, 21, -1).reshape(-1, 3)).reshape(-1, 21, 3, 3)

        data = SimpleNamespace(vertex_ids=np.array([8994, 2262, 583]),
                               skin_offsets=np.zeros(3), marker_types=('body', 'body', 'body'),
                               labels=('HeadFront', 'HeadSide', 'HeadTop'),
                               anatomical_constraints={'HeadFront': {'region': 'forehead_midline_hairline', 'midline_x_m': 0.0},
                                  'HeadSide': {'region': 'right_scalp'}, 'HeadTop': {'region': 'crown'}})
        model_path = ROOT / 'assets/avatar/smplx/SMPLX_NEUTRAL.npz'
        model = SurfaceMarkerModel(model_path, TestPrior(), data, FitSettings(), torch.device('cpu'))
        with torch.no_grad():
            _, rotations, hand, output = model(torch.tensor([[0.1, -0.05, 0.02]]),
                torch.tensor([[0.1, 0.2, -0.3]]), torch.tensor([[1., 2., 3.]]),
                torch.full((1, 16), 0.1), torch.ones(1, 2, 45),
                torch.tensor([[[0.02, -0.01, 0.03], [-0.03, 0.04, -0.02]]]))
        self.assertTrue(model.head_refinement_active)
        base = TestPrior()(torch.tensor([[0.1, -0.05, 0.02]])).numpy()
        self.assertFalse(np.allclose(rotations.numpy()[0, 11], base[0, 11]))
        self.assertFalse(np.allclose(rotations.numpy()[0, 14], base[0, 14]))
        np.testing.assert_array_equal(rotations.numpy()[0, np.array(LOWER_BODY_JOINTS)-1],
                                      np.tile(np.eye(3), (8, 1, 1)))
        # Unmapped fingers stay at their mean even when a caller supplies deltas.
        torch.testing.assert_close(hand.reshape(2, 45), model.hand_mean)
        pose_body = Rotation.from_matrix(rotations.numpy().reshape(-1, 3, 3)).as_rotvec().reshape(1, 63)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'result.npz'
            np.savez(path, trans=[[1, 2, 3]], root_orient=[[0.1, 0.2, -0.3]],
                     pose_body=pose_body, pose_hand=hand.numpy(), betas=np.full(16, 0.1))
            with np.load(path, allow_pickle=False) as result, np.load(model_path, allow_pickle=False) as body:
                vertices, joints, positions, quaternions = prepare_motion(result, body, True)
                features = pose_blend_features(full_pose(result))[0]
                corrections = np.einsum('vcp,p->vc', body['posedirs'], features) @ SMPLX_TO_MUJOCO.T
                reconstructed = skinned_vertices_at_frame(vertices+corrections, joints, body['weights'], positions, quaternions, 0)
        expected = output.vertices.numpy()[0] @ SMPLX_TO_MUJOCO.T
        np.testing.assert_allclose(reconstructed, expected, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
