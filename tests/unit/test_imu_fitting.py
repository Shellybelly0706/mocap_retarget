"""Independent gravity tilt, yaw invariance and high-forehead constraints."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from utils.smplx.imu_fitting import imu_up_in_head, nominal_head_from_imu, prepare_head_imu
from utils.smplx.models import SMPLX_TO_MUJOCO


class ImuBaselineTests(unittest.TestCase):
    def test_nominal_axes_do_not_learn_a_pitch_offset_from_the_fitted_head(self):
        np.testing.assert_allclose(nominal_head_from_imu(),
            [[-1, 0, 0], [0, 0, 1], [0, 1, 0]], atol=1e-10)

    def test_absolute_downward_tilt_is_invariant_to_magnetic_world_heading(self):
        head = Rotation.from_euler("x", [21., 10., -4.], degrees=True).as_matrix()
        mount = nominal_head_from_imu()
        imu = SMPLX_TO_MUJOCO @ head @ mount
        up = imu_up_in_head(imu, mount)
        expected = head.transpose(0, 2, 1) @ [0., 1., 0.]
        np.testing.assert_allclose(up, expected, atol=1e-10)
        heading = Rotation.from_euler("z", 147, degrees=True).as_matrix()
        np.testing.assert_allclose(imu_up_in_head(heading @ imu, mount), expected, atol=1e-10)

    def test_imu_session_cannot_be_applied_to_another_marker_take(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "alignment.json").write_text(json.dumps({
                "clock_correction_ns": 0,
                "sources": {"motive_csv": {"path": str(folder / "one.csv")}}
            }))
            observations = SimpleNamespace(report={"source_c3d": str(folder / "two.c3d")})
            with self.assertRaisesRegex(ValueError, "different source take"):
                prepare_head_imu(observations, folder)

    @unittest.skipUnless((ROOT / "assets/avatar/smplx/SMPLX_NEUTRAL.npz").is_file(), "Licensed model unavailable")
    def test_hairline_search_excludes_the_previous_low_forehead_region(self):
        from utils.smplx.head_constraints import head_region_mask
        with np.load(ROOT / "assets/avatar/smplx/SMPLX_NEUTRAL.npz", allow_pickle=False) as model:
            vertices, weights = model["v_template"], model["weights"]
        mask = head_region_mask(vertices, weights, "forehead_midline_hairline")
        eye = vertices[[9448, 9929], 1].mean()
        crown = vertices[weights[:, 15] > 0.5, 1].max()
        self.assertTrue(mask.any())
        self.assertGreaterEqual(vertices[mask, 1].min(), eye + 0.5 * (crown-eye) - 1e-8)
        self.assertFalse(mask[8994])  # Previous seed was below the hairline band.


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
class ImuLossTests(unittest.TestCase):
    def test_upward_fitting_error_gets_a_gradient_toward_measured_downward_tilt(self):
        import torch
        from utils.smplx.torch_fitting import head_tilt_loss

        angle = torch.tensor(np.deg2rad(-8.), dtype=torch.float64, requires_grad=True)
        c, s = angle.cos(), angle.sin()
        zero, one = angle*0, angle*0+1
        matrix = torch.stack((one, zero, zero, zero, c, -s, zero, s, c)).reshape(1, 3, 3)
        target = Rotation.from_euler("x", 21, degrees=True).as_matrix().T @ [0., 1., 0.]
        loss = head_tilt_loss(matrix, torch.tensor(target[None], dtype=torch.float64), 5)
        loss.backward()
        self.assertLess(float(angle.grad), 0)  # Gradient descent increases x-rotation: looks down.
        correct = torch.tensor(Rotation.from_euler("x", 21, degrees=True).as_matrix()[None])
        self.assertLess(float(head_tilt_loss(correct, torch.tensor(target[None]), 5)), 1e-12)


if __name__ == "__main__":
    unittest.main()
