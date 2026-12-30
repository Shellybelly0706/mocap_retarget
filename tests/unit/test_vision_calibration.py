"""A rigid per-take solve independent of the glasses mount, IMU and scene."""
import copy

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import tempfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from common.camera.calibration import SceneCameraCalibration
from common.camera.mount import mount_reference
from preprocessing.vision_calibration import solve, reconstruct, observation_path
from reconstruction.camera.trajectories import reconstruct_camera
from postprocessing.player.vision import attach_profile


def examples():
    matrix = np.array([[830., 0, 800], [0, 840, 600], [0, 0, 1]])
    c = SceneCameraCalibration('test', matrix, np.array([-.11, .04, .002, -.001, 0., .03, -.01, 0.]))
    H = np.tile(np.eye(4), (7, 1, 1))
    H[:, :3, :3] = Rotation.from_euler('z', np.linspace(-1, 1, 7)).as_matrix()
    H[:, :3, 3] = np.linspace([0., .2, 1.], [1., .1, 1.3], 7)
    F = np.eye(4)
    F[:3, :3] = Rotation.from_euler('xyz', [.45, .2, -.3]).as_matrix()
    F[:3, 3] = [.13, .01, .03]
    cameras = H @ F @ mount_reference()[2]
    base = np.array([[0., 0, 0], [.12, 0, 0], [0, .14, 0]])
    head = base @ H[:, :3, :3].transpose(0, 2, 1) + H[:, None, :3, 3]
    local = np.array([[-.23, .1, .6], [.15, .16, .5], [.2, -.18, .45],
                      [.1, .23, .75], [-.2, -.2, .8], [.05, .01, .52]])
    glove = local @ cameras[:, :3, :3].transpose(0, 2, 1) + cameras[:, None, :3, 3]
    names = [f'Subject:P{i}' for i in range(len(local))]
    uv = cv2.projectPoints(local, np.zeros(3), np.zeros(3), c.matrix, c.distortion)[0][:, 0]
    m = SimpleNamespace(raw_names=['HeadTop', 'HeadFront', 'HeadSide'] + names,
                        raw_points=np.concatenate((head, glove), axis=1), frames=np.arange(7)+100,
                        calibration=c, timestamps=np.arange(7)*33333333, imu_rotations=None, motive_report={})
    obs = dict(frames=[dict(split=split, source_frame=i, points=dict(zip(names, uv.tolist())))
                       for i,split in [(100,'fit'),(102,'fit'),(106,'check')]])
    return m, obs, H @ F


class VisionCalibration(unittest.TestCase):
    def test_fixed_head_without_mount_or_imu(self):
        m, obs, expected = examples()
        m.raw_points[3, 0] = np.nan
        m.raw_points[4, 1] += .05 * (m.raw_points[4, 1] - m.raw_points[4, 0])
        matrix, distortion = m.calibration.matrix.copy(), m.calibration.distortion.copy()
        p = solve(m, obs)
        np.testing.assert_array_equal(m.calibration.matrix, matrix)
        np.testing.assert_array_equal(m.calibration.distortion, distortion)
        np.testing.assert_array_equal(p['T_glasses_from_camera'], mount_reference()[2])
        self.assertFalse(p['optical']['changed'])
        self.assertLess(p['check']['native_px']['median'], 1e-5)
        a, reports = reconstruct_camera(m, p)
        self.assertIn('vision_calibration', reports)
        self.assertNotIn('wear_calibration', reports)
        self.assertNotIn('world_camera', a)
        self.assertNotIn('mocap_camera', a)
        valid = a['wear_head_valid']
        self.assertFalse(valid[3])
        self.assertTrue(a['wear_head_geometry_warning'][4])
        self.assertTrue(np.isnan(a['calibrated_camera'][3]).all())
        np.testing.assert_allclose(a['calibrated_glasses'][valid], expected[valid], atol=1e-8)
        np.testing.assert_allclose(a['calibrated_camera'][valid], expected[valid] @ mount_reference()[2], atol=1e-8)
        # Reconstruction requires the head triangle only, after the fixed solve.
        m.raw_points = m.raw_points[:, :3]
        m.raw_names = m.raw_names[:3]
        np.testing.assert_array_equal(reconstruct(m, p)['calibrated_glasses'], a['calibrated_glasses'])

    def test_checks_are_held_out_and_invalid_references_rejected(self):
        m, obs, _ = examples()
        p = solve(m, obs)
        other = copy.deepcopy(obs)
        other['frames'][2]['points']['Subject:P0'][0] += 12
        np.testing.assert_array_equal(p['T_head_from_glasses'], solve(m, other)['T_head_from_glasses'])
        for pixel in other['frames'][2]['points'].values():
            pixel[0] += 100
        with self.assertRaisesRegex(ValueError, 'verification failed'):
            solve(m, other)
        other['frames'][2]['source_frame'] = other['frames'][0]['source_frame']
        with self.assertRaisesRegex(ValueError, 'unique'):
            solve(m, other)
        m.raw_points[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            solve(m, obs)

    def test_discovery_prefers_new_location(self):
        with tempfile.TemporaryDirectory() as temp:
            rec = Path(temp)/'Neon/5'
            for folder in ('wear_observations','vision_observations'):
                path = Path(temp)/folder/'5.json'
                path.parent.mkdir()
                path.touch()
                self.assertEqual(observation_path(rec), path)

    def test_archived_comparisons_cannot_override_the_fitted_camera(self):
        report = dict(available_camera_modes=['imu', 'kalman', 'vision_calibration'],
                      default_camera_pose='kalman', vision_calibration={})
        poses = np.eye(4)[None]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'poses.npz'
            np.savez(path, calibrated_camera=poses, calibrated_glasses=poses,
                     kalman_camera=poses + 1, kalman_glasses=poses + 2, world_camera=poses + 3,
                     wear_head_valid=[True], wear_head_geometry_warning=[False])
            with np.load(path) as arrays:
                scene = SimpleNamespace(z=arrays, report=report)
                attach_profile(scene, None, None)
                self.assertEqual(scene.camera_modes, ['vision_calibration'])
                self.assertEqual(scene.mode, 'vision_calibration')
                np.testing.assert_array_equal(scene.vision['camera'], poses)
                np.testing.assert_array_equal(scene.vision['glasses'], poses)
            for mode in ('imu', 'kalman', 'mocap'):
                with np.load(path) as arrays, self.assertRaisesRegex(ValueError, 'vision_calibration'):
                    attach_profile(SimpleNamespace(z=arrays, report=report), mode, None)
