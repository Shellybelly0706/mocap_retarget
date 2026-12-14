"""CAD marker identity, global rigid poses, missing masks and scale rejection."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from common.camera.mount import mount_reference
from preprocessing.markers.mount import reconstruct_marker_poses


class MarkerPoseTests(unittest.TestCase):
    def observations(self):
        ids, reference, camera = mount_reference()
        poses = np.repeat(np.eye(4)[None], 5, axis=0)
        poses[:, :3, :3] = Rotation.from_euler('xyz', [[0, 0, 0], [20, 40, 90], [170, -10, 5], [-30, 65, 80], [5, 0, 180]], degrees=True).as_matrix()
        poses[:, :3, 3] = [[0, 0, 1.5], [.1, -.4, 1.4], [-1, 0, 1.6], [0, 1, 1.3], [0, 0, 1.5]]
        observed = np.einsum('nij,mj->nmi', poses[:, :3, :3], reference[[2, 0, 1]])+poses[:, None, :3, 3]
        return poses, observed, camera

    def test_marker_ids_are_geometric_and_camera_uses_same_global_frame(self):
        poses, observed, camera = self.observations()
        result, report = reconstruct_marker_poses(observed, ['M1', 'M2', 'M3'])
        self.assertEqual(report['marker_mapping'], {'M1': 4, 'M2': 1, 'M3': 2})
        np.testing.assert_allclose(result['mocap_glasses'], poses, atol=1e-13)
        np.testing.assert_allclose(result['mocap_camera'], poses @ camera, atol=1e-13)
        np.testing.assert_array_equal(result['mocap_raw_markers'], observed)

    def test_missing_and_deformed_constellations_are_not_filled(self):
        poses, observed, camera = self.observations()
        observed[1, 0] = np.nan
        observed[4, 0] += [.05, .03, .02]
        result, report = reconstruct_marker_poses(observed, ['M1', 'M2', 'M3'])
        self.assertTrue(np.isnan(result['mocap_camera'][1]).all())
        self.assertTrue(np.isnan(result['mocap_camera'][4]).all())
        self.assertFalse(result['mocap_marker_valid'][1, 0])
        np.testing.assert_array_equal(result['mocap_raw_markers'], observed)
        self.assertEqual(report['missing_marker_frames'], 1)

    def test_wrong_mount_scale_is_rejected(self):
        _, observed, _ = self.observations()
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            reconstruct_marker_poses(observed*1.25, ['M1', 'M2', 'M3'])


if __name__ == '__main__':
    unittest.main()
