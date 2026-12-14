"""Check confidence weights, gyro axes and missing support in pose fusion."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from utils.neon.imu import camera_to_imu, sample_camera_gyro_steps
from utils.neon.sensor_fusion import fuse_camera_poses


class SensorFusionTests(unittest.TestCase):
    def test_weights_wrap_and_gyro_only_translation_is_missing(self):
        poses = np.repeat(np.eye(4)[None], 5, axis=0)
        truth = Rotation.from_euler('z', [178, 179, 181, 183, 185], degrees=True)
        poses[:, :3, :3] = truth.as_matrix()
        poses[:, 0, 3] = np.arange(5) * .001
        head = poses.copy()
        head[4] = np.nan
        gyro = np.full((len(poses), 3, 3), np.nan)
        gyro[1:] = (truth[:-1].inv() * truth[1:]).as_matrix()
        fused, orientation, rotation_weights, position_weights = fuse_camera_poses(
            poses, np.array([True, True, False, False, False]), head, gyro)
        np.testing.assert_allclose(fused[:4], poses[:4], atol=1e-14)
        np.testing.assert_allclose(orientation, poses[:, :3, :3], atol=1e-14)
        np.testing.assert_allclose(rotation_weights, [[.75,.25,0],[.6,.2,.2],[0,.5,.5],[0,.5,.5],[0,0,1]])
        np.testing.assert_allclose(position_weights, [[.75,.25,0],[.75,.25,0],[0,1,0],[0,1,0],[0,0,0]])
        self.assertTrue(np.isnan(fused[-1]).all())

    def test_native_gyro_steps_respect_cad_axes_and_reject_long_gap(self):
        dtype = [('timestamp_ns','<i8'),('gyro_x','<f4'),('gyro_y','<f4'),('gyro_z','<f4')]
        native = np.zeros(5, dtype=dtype)
        native['timestamp_ns'] = 1_700_000_000_000_000_000 + np.array([0,10,20,90,100])*1_000_000
        native['gyro_z'] = 100
        video_times = native['timestamp_ns'][0] + np.array([5,15,95,100])*1_000_000
        with tempfile.TemporaryDirectory() as output:
            recording = Path(output)
            (recording/'imu.dtype').write_text(repr(dtype))
            native.tofile(recording/'imu ps1.raw')
            steps = sample_camera_gyro_steps(recording, video_times)
        extrinsic, _ = camera_to_imu()
        expected = extrinsic.T @ Rotation.from_euler('z',[1,.5],degrees=True).as_matrix() @ extrinsic
        np.testing.assert_allclose(steps[[1,3]], expected, atol=1e-14)
        self.assertTrue(np.isnan(steps[[0,2]]).all())


if __name__ == '__main__':
    unittest.main()
