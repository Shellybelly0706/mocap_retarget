"""Check solver gradients against the actual SMPL-X forward model."""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "assets/avatar/smplx/SMPLX_NEUTRAL_moshpp.pkl"
PRIOR = ROOT / "assets/avatar/smplx/moshpp_support/pose_hand_prior.npz"
try:
    from moshpp.models.smpl_fast_derivatives import load_surface_model
except (ImportError, OSError):
    load_surface_model = None


def dense(value):
    return value.toarray() if hasattr(value, "toarray") else np.asarray(value)


@unittest.skipUnless(
    load_surface_model is not None and MODEL.is_file() and MODEL.stat().st_size > 1000,
    "Requires the licensed model and native solver in moshpp",
)
class SmplxDerivativeTests(unittest.TestCase):
    def setUp(self):
        self.model = load_surface_model(
            str(MODEL), pose_hand_prior_fname=str(PRIOR), use_hands_mean=True,
            dof_per_hand=24, body_parms={"betas": np.linspace(-0.1, 0.15, 16)},
        )

    def finite_difference(self, variable, component, step):
        original = float(variable.r[component])
        try:
            variable[component] = original + step
            plus = self.model.r.copy()
            variable[component] = original - step
            minus = self.model.r.copy()
        finally:
            variable[component] = original
        return ((plus - minus) / (2 * step)).ravel()

    def test_shape_gradient_matches_forward_model_with_root_and_joint_rotations(self):
        for root in ([0., 0., 0.], [0.3, -0.25, 0.4]):
            self.model.pose[:3] = root
            self.model.pose[6] = 0.15
            self.model.pose[48] = 0.2
            jacobian = dense(self.model.dr_wrt(self.model.betas))
            for component in range(16):
                observed = self.finite_difference(self.model.betas, component, 1e-5)
                relative = np.linalg.norm(jacobian[:, component] - observed) / np.linalg.norm(observed)
                with self.subTest(root=root, beta=component):
                    self.assertLess(relative, 1e-5)

    def test_limiting_active_shape_basis_preserves_full_model_geometry(self):
        from moshpp.models.bodymodel_loader import load_moshpp_models
        options = dict(
            surface_model_fname=str(MODEL), surface_model_type="smplx",
            pose_hand_prior_fname=str(PRIOR), use_hands_mean=True,
            dof_per_hand=24, num_beta_shared_models=1,
        )
        full, full_frames = load_moshpp_models(**options)
        reduced, reduced_frames = load_moshpp_models(num_betas=16, **options)
        values = np.linspace(-0.2, 0.3, 16)
        full.betas[:16] = values
        reduced.betas[:] = values
        self.assertEqual(reduced.betas.size, 16)
        self.assertIs(reduced_frames[0].betas, reduced.betas)
        for original, limited in ((full, reduced), (full_frames[0], reduced_frames[0])):
            original.pose[:3] = limited.pose[:3] = [0.3, -0.25, 0.4]
            original.pose[48] = limited.pose[48] = 0.2
            np.testing.assert_allclose(original.r, limited.r, rtol=0, atol=1e-12)
        expressive, _ = load_moshpp_models(num_betas=16, optimize_face=True, **options)
        self.assertEqual(expressive.betas.size, full.betas.size)

    def test_native_pose_gradient_matches_root_body_and_hand_parameters(self):
        self.model.pose[:3] = [0.3, -0.25, 0.4]
        self.model.pose[48] = 0.2
        jacobian = dense(self.model.dr_wrt(self.model.pose))
        for component in (0, 3, 48, 76):
            observed = self.finite_difference(self.model.pose, component, 1e-6)
            relative = np.linalg.norm(jacobian[:, component] - observed) / np.linalg.norm(observed)
            with self.subTest(pose_component=component):
                self.assertLess(relative, 1e-5)


if __name__ == "__main__":
    unittest.main()
