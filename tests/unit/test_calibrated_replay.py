"""Per-take registration, independent ray checks and replay identity guards."""
from pathlib import Path
import copy
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from common.camera.mount import mount_reference
from pipeline.vision_profile import load_profile
from preprocessing.alignment.recording import file_sha256
from preprocessing.head_markers import HEAD, head_tracks, mount_candidates
from preprocessing.vision_calibration import bind_vision_calibration, reconstruct, reviewed_points
from postprocessing.player.vision import vision_status, attach_profile


def synthetic():
    ids, cad, _ = mount_reference()
    n = 80
    world = np.tile(np.eye(4), (n, 1, 1))
    world[:, :3, :3] = Rotation.from_euler('z', np.linspace(-1, 1, n)).as_matrix()
    world[:, :3, 3] = np.linspace([0., .2, 1.], [1., .1, 1.3], n)
    mount = np.eye(4)
    mount[:3, :3] = Rotation.from_euler('xyz', [.5, .15, -.3]).as_matrix()
    mount[:3, 3] = [.13, .01, .03]

    def transform(points, matrices):
        return points @ matrices[:, :3, :3].transpose(0, 2, 1) + matrices[:, None, :3, 3]

    raw = transform(np.array([[0., 0, 0], [.12, 0, 0], [0, .14, 0]]), world)
    direct = transform(cad[[2, 0, 1]], world @ mount)
    mapping = {str(i): ids[j] for i, j in enumerate([2, 0, 1])}
    measurements = SimpleNamespace(raw_names=['Subject:' + k for k in HEAD], raw_points=raw,
                                   measured_report={'marker_mapping': mapping},
                                   measured_mount=dict(mocap_raw_markers=direct, mocap_pose_valid=np.ones(n, bool),
                                                       mocap_marker_fit_residual_m=np.zeros((n, 3))),
                                   frames=np.arange(n) + 52, timestamps=np.arange(n) * 33333333)
    measurements.profile = dict(method='vision_calibration', T_head_from_glasses=mount,
                                T_glasses_from_camera=mount_reference()[2], registration_rows=2,
                                fit={'source_frames': measurements.frames[:2]})
    return measurements, world @ mount


class CalibratedReplayTests(unittest.TestCase):
    def test_registration_excludes_false_glasses_and_preserves_missing_data(self):
        m, truth = synthetic()
        direct = m.measured_mount['mocap_raw_markers']
        direct[:7] += [.7, 0, 0]
        direct[7:10] = np.nan
        m.measured_mount['mocap_marker_fit_residual_m'][10] = .003
        m.raw_points[11, 0] = np.nan
        m.raw_points[12, 2] = m.raw_points[12, 1]
        m.raw_points[13, 1] = m.raw_points[13, 0] + 1.05 * (m.raw_points[13, 1] - m.raw_points[13, 0])
        original = direct.copy()
        _, selected = mount_candidates(m.raw_points, m.measured_mount)
        self.assertFalse(selected[:13].any())
        report = m.profile
        q = reconstruct(m, report)
        self.assertTrue(q['head_geometry_warning'][13])
        self.assertEqual(report['head_geometry']['warning_rows'], 1)
        self.assertTrue(np.isnan(q['calibrated_camera'][11:13]).all())
        valid = q['head_valid']
        np.testing.assert_allclose(q['calibrated_glasses'][valid], truth[valid], atol=1e-12)
        np.testing.assert_allclose(q['calibrated_camera'][valid], truth[valid] @ mount_reference()[2], atol=1e-12)
        np.testing.assert_array_equal(direct, original)
        np.testing.assert_array_equal(q['source_video_frames'], m.frames)

    def test_ambiguous_or_insufficient_data_fails_closed(self):
        m, _ = synthetic()
        with self.assertRaisesRegex(ValueError, 'unambiguous'):
            head_tracks(m.raw_names + ['Other:HeadFront'], m.raw_points)
        m.measured_mount['mocap_pose_valid'][2:] = False
        with self.assertRaisesRegex(ValueError, '3 directly'):
            mount_candidates(m.raw_points, m.measured_mount)

    def test_shared_reference_skips_bad_start_and_is_independent_of_fusion(self):
        from preprocessing.neon.imu import camera_to_imu
        from reconstruction.camera.trajectories import sensor_diagnostics

        m, truth = synthetic()
        camera = truth @ mount_reference()[2]
        imu = camera[:, :3, :3] @ camera_to_imu()[0].T
        m.imu_rotations = imu
        m.gyro_steps = np.full_like(imu, np.nan)
        m.gyro_steps[1:] = camera[:-1, :3, :3].transpose(0, 2, 1) @ camera[1:, :3, :3]
        m.motive_report = m.measured_report
        # A rigid triangle at the wrong location can still pass a CAD-only check.
        m.measured_mount['mocap_raw_markers'][:32] += [.05, 0., 0.]
        m.measured_mount['mocap_marker_fit_residual_m'][32] = .002
        m.measured_mount.update(mocap_marker_valid=np.ones((80, 3), bool),
                                mocap_camera=camera.copy(), mocap_glasses=truth.copy())
        bad = truth.copy()
        bad[:33, :3, :3] = np.eye(3)
        bad[:33, :3, 3] += .2
        m.motive_mount = dict(m.measured_mount, mocap_glasses=bad, mocap_camera=bad @ mount_reference()[2])
        result, info = sensor_diagnostics(m)
        refs = np.arange(33, 63)
        self.assertEqual(info['calibration']['mount_registration_rows'], refs.tolist())
        self.assertEqual(info['calibration']['mount_registration_source_frames'], m.frames[refs].tolist())
        self.assertEqual(info['kalman_fusion']['initialization_row'], 33)
        np.testing.assert_array_equal(result['imu_reference_used'].nonzero()[0], refs)
        np.testing.assert_array_equal(result['mount_reference_valid'], np.arange(80) >= 33)
        np.testing.assert_array_equal(result['kalman_head_estimate'], np.arange(80) < 33)
        np.testing.assert_array_equal(result['mocap_glasses'], bad)
        np.testing.assert_allclose(result['world_camera'][:, :3, :3], camera[:, :3, :3], atol=1e-12)
        np.testing.assert_allclose(result['kalman_camera'], camera, atol=1e-12)
        m.gyro_steps = None
        standalone, _ = sensor_diagnostics(m)
        np.testing.assert_array_equal(standalone['world_camera'], result['world_camera'])
        self.assertNotIn('kalman_camera', standalone)

    def test_reference_excludes_bridges_and_never_relaxes_failed_gates(self):
        from reconstruction.camera.trajectories import reference_frames
        m, _ = synthetic()
        direct = np.arange(80) >= 55
        _, valid, rows = reference_frames(m, direct)
        np.testing.assert_array_equal(valid, direct)
        np.testing.assert_array_equal(rows, np.arange(55, 80))
        with self.assertRaisesRegex(ValueError, 'reliable direct'):
            reference_frames(m, np.arange(80) >= 78)
        m.measured_mount['mocap_marker_fit_residual_m'][:] = .002
        with self.assertRaisesRegex(ValueError, 'No stable'):
            reference_frames(m, np.ones(80, bool))

    def test_observations_are_take_and_video_bound(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            m = SimpleNamespace(session=root, recording=root)
            (root/'info.json').write_text(json.dumps(dict(recording_id='take')))
            (root/'alignment.json').write_text(json.dumps(dict(sources=dict(neon_video=dict(sha256='verified')))))
            p = root/'points.json'
            for rid, digest, phrase in [('other', 'verified', 'another Neon'), ('take', 'other', 'source video')]:
                p.write_text(json.dumps(dict(recording_id=rid, video_sha256=digest)))
                with self.assertRaisesRegex(ValueError, phrase):
                    reviewed_points(m, p)

    def test_profile_and_timeline_are_take_bound(self):
        m, _ = synthetic()
        q = reconstruct(m, m.profile)
        scene = dict(source_video_frames=m.frames, timestamp_ns=m.timestamps,
                     raw_marker_names=m.raw_names, raw_markers=m.raw_points)
        with tempfile.TemporaryDirectory() as folder, patch('pipeline.vision_profile.identities', return_value={'id': 1}):
            root = Path(folder)
            np.savez_compressed(root/'vision_calibration.npz', **q)
            report = dict(schema=2, method='vision_calibration', identity={'id': 1}, arrays_sha256=file_sha256(root/'vision_calibration.npz'),
                          reviewed_observations=None)
            (root/'vision_calibration.json').write_text(json.dumps(report))
            view = load_profile('recording', scene, root)
            self.assertIn('nominal', vision_status(SimpleNamespace(vision=view), 0))
            with self.assertRaisesRegex(ValueError, 'timeline'):
                load_profile('recording', dict(scene, timestamp_ns=m.timestamps + 1), root)
            with self.assertRaisesRegex(ValueError, 'head marker'):
                load_profile('recording', dict(scene, raw_markers=m.raw_points + .001), root)
            report['identity'] = {'id': 2}
            (root/'vision_calibration.json').write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'recording'):
                load_profile('recording', scene, root)

    def test_head_targets_follow_calibrated_glasses_even_with_conflicting_motive(self):
        from reconstruction.smplx.glass_head import prepare_glass_head
        from reconstruction.smplx.models import SMPLX_TO_MUJOCO
        m, truth = synthetic()
        m.raw_points[5, 0] = np.nan
        m.raw_points[6, 1] += .006 * (m.raw_points[6, 1] - m.raw_points[6, 0]) / .12
        m.measured_mount['mocap_raw_markers'][8] = np.nan
        arrays = dict(timestamp_ns=m.timestamps, source_video_frames=m.frames,
                      motive_glasses_original=np.zeros_like(truth), mocap_glasses=np.zeros_like(truth))
        reports = {}
        bind_vision_calibration(m, arrays, reports, m.profile)
        with self.assertRaisesRegex(ValueError, 'different aligned rows'):
            bind_vision_calibration(m, dict(arrays, source_video_frames=m.frames + 1), {}, m.profile)
        with tempfile.TemporaryDirectory() as folder, patch('common.paths.SMPLX_ASSETS_DIR', Path(folder)):
            path = Path(folder)
            np.savez(path/'body_global.npz', timestamp_ns=m.timestamps)
            np.savez(path/'smplx_fit.npz', betas=np.zeros(1))
            # Minimal synthetic nose triangle around the eye-derived landmark.
            vertices = np.zeros((9930, 3))
            vertices[:3] = [[-.01, 0., 0.], [.01, 0., 0.], [0., .02, 0.]]
            np.savez(path/'SMPLX_NEUTRAL.npz', v_template=vertices, f=[[0, 1, 2]],
                     shapedirs=np.zeros((*vertices.shape, 1)))
            goal = prepare_glass_head(arrays, path/'body_global.npz', m.timestamps, np.eye(4))
            with self.assertRaisesRegex(ValueError, 'vision_calibration'):
                prepare_glass_head(dict(timestamp_ns=m.timestamps, mocap_glasses=truth),
                                   path/'body_global.npz', m.timestamps, np.eye(4))
        self.assertEqual(goal.report['glasses_sha256'], reports['vision_calibration']['glasses_sha256'])
        self.assertEqual(goal.report['trajectory'], 'calibrated_glasses')
        self.assertEqual(goal.weights[5], 0.)
        self.assertEqual(goal.weights[6], .25)
        self.assertEqual(goal.weights[8], 1.)
        self.assertTrue(np.isfinite(goal.positions).all())
        valid = goal.valid
        np.testing.assert_allclose(SMPLX_TO_MUJOCO @ goal.rotations[valid], truth[valid, :3, :3], atol=1e-12)
        np.testing.assert_allclose(goal.positions[valid] @ SMPLX_TO_MUJOCO.T,
                                   truth[valid, :3, 3] + truth[valid, :3, :3] @ goal.report['cad_bridge_m'], atol=1e-12)

    def test_scene_prefers_embedded_fit_over_later_standalone_profile(self):
        m, _ = synthetic()
        arrays = dict(timestamp_ns=m.timestamps, source_video_frames=m.frames)
        report = dict(recording='test')
        bind_vision_calibration(m, arrays, report, m.profile)
        with tempfile.TemporaryDirectory() as folder, patch('postprocessing.player.vision.load_profile') as loader:
            path = Path(folder)/'poses.npz'
            np.savez(path, **arrays)
            with np.load(path) as cache:
                scene = SimpleNamespace(z=cache, report=report, camera_modes=['mocap', 'kalman', 'calibrated'])
                attach_profile(scene, None, None)
                loader.assert_not_called()
                self.assertEqual(scene.camera_modes, ['vision_calibration'])
                np.testing.assert_array_equal(scene.vision['glasses'], arrays['calibrated_glasses'])
                loader.return_value = dict(scene.vision, glasses=arrays['calibrated_glasses'] + .01)
                with self.assertRaisesRegex(ValueError, 'differs'):
                    attach_profile(scene, 'vision_calibration', 'new_profile')

    def test_verification_detects_wrong_shape_pass_or_camera(self):
        from postprocessing.analysis.fit_review import calibrated_head_review
        m, _ = synthetic()
        arrays = dict(timestamp_ns=m.timestamps, source_video_frames=m.frames,
                      raw_marker_names=m.raw_names, raw_markers=m.raw_points)
        report = dict(default_camera_pose='vision_calibration', available_camera_modes=['vision_calibration'])
        bind_vision_calibration(m, arrays, report, m.profile)
        target = dict(trajectory='calibrated_glasses', glasses_sha256=report['vision_calibration']['glasses_sha256'],
                      supported_frames=len(m.frames), estimated_prior_frames=0, excluded_frames=0,
                      bridge_vertices=[0, 1, 2], bridge_weights=[1., 0., 0.], cad_bridge_m=[0., 0., 0.])
        body = dict(fit_completed=True, glass_head_supervision=target, hand_reconstruction={'fit_completed': True})
        g = arrays['calibrated_glasses']
        surface = g[:, :3, 3] - .014 * g[:, :3, 2]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('body_glasses', 'body_shape', 'hands'):
                stage = root/name
                stage.mkdir()
                (stage/'fitting_report.json').write_text(json.dumps(body))
                np.savez(stage/'body_global.npz', timestamp_ns=m.timestamps, source_video_frames=m.frames,
                         head_pose_world=g, vertices=np.repeat(surface[:, None], 3, axis=1))
            checks = {}
            info = calibrated_head_review(stage/'body_global.npz', body, report, arrays, checks)
            self.assertTrue(all(checks.values()), checks)
            self.assertLess(info['bridge_error_mm']['maximum'], 1e-8)
            wrong = copy.deepcopy(body)
            wrong['glass_head_supervision']['glasses_sha256'] = 'outdated'
            (root/'body_shape/fitting_report.json').write_text(json.dumps(wrong))
            arrays['calibrated_camera'][15, 0, 3] += .01
            checks = {}
            calibrated_head_review(stage/'body_global.npz', body, report, arrays, checks)
            self.assertFalse(checks['body_shape_trajectory'])
            self.assertFalse(checks['calibrated_camera'])
            self.assertTrue(checks['body_glasses_trajectory'])

    def test_reused_mesh_must_match_vision_trajectory(self):
        from pipeline.fitting import validate_reused_body
        m, _ = synthetic()
        timeline = dict(timestamp_ns=m.timestamps, source_video_frames=m.frames)
        arrays, reports = dict(timeline), {}
        bind_vision_calibration(m, arrays, reports, m.profile)
        target = dict(trajectory='calibrated_glasses', glasses_sha256=reports['vision_calibration']['glasses_sha256'])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'body_global.npz'
            np.savez(path, **timeline)
            report = Path(folder)/'fitting_report.json'
            report.write_text(json.dumps(dict(glass_head_supervision=target)))
            validate_reused_body(path, m, reports['vision_calibration'])
            target['glasses_sha256'] = 'stale'
            report.write_text(json.dumps(dict(glass_head_supervision=target)))
            with self.assertRaisesRegex(ValueError, 'Refit'):
                validate_reused_body(path, m, reports['vision_calibration'])
