"""Regression checks for the GPU-only entry points and independent data IO."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from c3d_fixtures import write_capture
from utils.markers.layout import initialize_layout, make_initial_layout
from utils.markers.layout_io import load_c3d_labels, load_smplx_mesh
from utils.optitrack.c3d import load_c3d


class IndependentDataTests(unittest.TestCase):
    def test_native_zero_and_nonzero_frame_ids_units_and_gaps_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "capture.c3d"
            points = np.array([[[1., 2, 3, 0], [4, 5, 6, 0]],
                               [[2., 3, 4, 0], [4, 5, 6, -1]]])
            for units, scale in (("m", 1), ("cm", .01), ("mm", .001)):
                for first in (0, 321):
                    with self.subTest(units=units, first=first):
                        write_capture(path, ["Body:A", "Body:B"], points,
                                      units=units, first_frame=first)
                        motion = load_c3d(path)
                        np.testing.assert_array_equal(motion.frame_numbers, [first, first+1])
                        np.testing.assert_allclose(motion.positions[:, 0], points[:, 0, :3]*scale)
                        np.testing.assert_array_equal(motion.valid, [[True, True], [True, False]])
                        self.assertTrue(np.isnan(motion.positions[1, 1]).all())
                        self.assertEqual(motion.frame_rate, 120)
                        self.assertEqual(load_c3d_labels(path, marker_prefix="Body"), ("A", "B"))
            write_capture(path, ["A", "B"], points, units="in")
            with self.assertRaisesRegex(ValueError, "UNITS"):
                load_c3d(path)

    def test_layout_draft_only_transfers_explicit_reference_matches(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            reference = folder / "reference.json"
            reference.write_text(json.dumps({"surface_model_type": "smplx", "markersets": [
                {"type": "body", "indices": {"Known": 42}, "distance_from_skin": 0}]}))
            labels = ("Known", "CustomMarker1", "LFHD")
            blank, matches = make_initial_layout(labels, folder / "capture.c3d")
            self.assertEqual(matches, {})
            self.assertEqual(list(blank["markersets"][0]["indices"].values()), [None]*3)
            path = folder / "layout.json"
            layout, matches, _ = initialize_layout(path, labels, folder / "capture.c3d", reference)
            self.assertEqual(matches, {"Known": 42})
            self.assertIsNone(layout["markersets"][0]["indices"]["CustomMarker1"])
            before = path.read_bytes()
            initialize_layout(path, ("Different",), folder / "other.c3d")
            self.assertEqual(path.read_bytes(), before)

    def test_template_geometry_loading_does_not_unpickle_model_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.npz"
            np.savez(path, v_template=np.eye(3), f=[[0, 1, 2]], unrelated_object={"ignored": True})
            mesh = load_smplx_mesh(path)
            np.testing.assert_array_equal(mesh.faces, [[0, 1, 2]])
            np.testing.assert_allclose(mesh.vertices, np.eye(3))


class PublicEntryPointTests(unittest.TestCase):
    def test_fitting_and_viewer_import_with_retired_dependencies_blocked(self):
        code = """
import importlib, importlib.abc, sys
class BlockRetired(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('moshpp', 'psbody', 'chumpy', 'body_visualizer'):
            raise ImportError('Retired fitting dependency requested: ' + fullname)
sys.meta_path.insert(0, BlockRetired())
for name in ('utils.smplx.torch_pipeline', 'utils.smplx.torch_fitting',
             'utils.smplx.torch_runtime', 'utils.smplx.vposer',
             'utils.recording.scene', 'utils.markers.layout_io'):
    importlib.import_module(name)
from human_body_prior.models.vposer_model import VPoser
"""
        result = subprocess.run([sys.executable, "-c",
            f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r})\n" + code],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_public_help_describes_only_the_supported_fitter(self):
        for script in ("fit_smplx.py", "setup_environment.py", "visualize_recording.py"):
            with self.subTest(script=script):
                result = subprocess.run([sys.executable, str(ROOT / "tests" / script), "--help"],
                                        cwd="/tmp", capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                for retired in ("--backend", "--legacy-fitting", "--smpl-archive", "MoSh++", "Stage II"):
                    self.assertNotIn(retired, result.stdout)


if __name__ == "__main__":
    unittest.main()
