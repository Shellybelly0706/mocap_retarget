"""Check gyro bias estimation and missing measurements in mounted attitude filtering."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from reconstruction.camera.attitude_filter import AttitudeNoise, filter_mounted_attitude, filter_from_reference


class MountedAttitudeTests(unittest.TestCase):
    def test_bias_is_estimated_and_position_keeps_original_values(self):
        n = 900
        timestamps = np.arange(n, dtype=np.int64) * 33_333_333
        camera = np.tile(np.eye(4), (n, 1, 1))
        camera[:, 0, 3] = np.arange(n) * .001
        gyro = np.tile(Rotation.from_euler('z', .1, degrees=True).as_matrix(), (n, 1, 1))
        gyro[0] = np.nan
        direct = np.ones(n, bool)
        direct[650:700] = False
        camera[750:780] = np.nan
        original = camera.copy()
        noise = AttitudeNoise(initial_bias_std_deg_s=2.)
        poses, attitude, bias, gain = filter_mounted_attitude(camera, direct, gyro, timestamps, noise)
        np.testing.assert_array_equal(original, camera)
        self.assertAlmostEqual(bias[-1, 2], 3.0, delta=.2)
        np.testing.assert_array_equal(poses[:, :3, 3], original[:, :3, 3])
        self.assertTrue(np.isnan(poses[750:780]).all())
        self.assertLess(float(np.rad2deg(Rotation.from_matrix(attitude[779]).magnitude())), .3)
        self.assertLess(gain[670], gain[640])
        np.testing.assert_array_equal(gain[750:780], 0.)

    def test_backward_prefix_uses_inverse_increments_and_respects_gyro_gaps(self):
        n = 12
        t = np.arange(n, dtype=np.int64)*33333333
        poses = np.tile(np.eye(4), (n, 1, 1))
        true = Rotation.from_euler('xyz', np.c_[np.arange(n)**2, np.arange(n)*4., np.arange(n)], degrees=True).as_matrix()
        poses[:, :3, :3] = true
        poses[:7, :3, :3] = np.nan
        gyro = np.full_like(true, np.nan)
        gyro[1:] = true[:-1].transpose(0, 2, 1) @ true[1:]
        mask = np.arange(n) >= 7
        recovered = filter_from_reference(poses, mask, gyro, t)
        np.testing.assert_allclose(recovered[1], true, atol=1e-12)
        self.assertEqual(recovered[3][7], 1.)
        np.testing.assert_array_equal(recovered[3][:7], 0.)
        gyro[3] = np.nan
        partial = filter_from_reference(poses, mask, gyro, t)
        self.assertTrue(np.isnan(partial[1][:3]).all())
        np.testing.assert_allclose(partial[1][3:], true[3:], atol=1e-12)

    def test_gyro_continues_fast_motion_and_lowers_the_effect_of_one_pose_spike(self):
        timestamps = np.arange(60, dtype=np.int64) * 33_333_333
        true_rotation = Rotation.from_euler('z', np.arange(len(timestamps)) * 4., degrees=True)
        camera = np.tile(np.eye(4), (len(timestamps), 1, 1))
        camera[:, :3, :3] = true_rotation.as_matrix()
        camera[30, :3, :3] = Rotation.from_euler('z', 142., degrees=True).as_matrix()
        gyro = np.full((len(timestamps), 3, 3), np.nan)
        gyro[1:] = (true_rotation[:-1].inv() * true_rotation[1:]).as_matrix()
        _, estimated, _, _ = filter_mounted_attitude(camera, np.ones(len(timestamps), bool), gyro, timestamps)
        np.testing.assert_allclose(estimated[:30], true_rotation[:30].as_matrix(), atol=1e-14)
        error = true_rotation.inv() * Rotation.from_matrix(estimated)
        self.assertLess(float(np.rad2deg(error[30].magnitude())), 8.)
        self.assertLess(float(np.rad2deg(error[-1].magnitude())), .5)


if __name__ == '__main__':
    unittest.main()
