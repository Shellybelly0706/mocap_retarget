"""General recordings must export and replay without the four-cube demo."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from common.paths import SCENE_ASSETS_DIR, saved_scene_path
from postprocessing.recording import export_recording
from postprocessing.rendering.recording_scene import recording_scene_xml
from preprocessing.optitrack.c3d import load_c3d


class RecordingPipelineTests(unittest.TestCase):
    def test_replay_resolves_only_missing_bundled_scene_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            assets = Path(folder) / 'assets'
            for prefix in ('background/test_scene', 'scenes/test_scene', 'scenes/trial_scenes/cube_placing'):
                old = assets / prefix / 'neon3_targets.json'
                self.assertEqual(saved_scene_path(old), SCENE_ASSETS_DIR / 'test_scene/neon3_targets.json')
            for name in ('bag_packing', 'cup_carrot', 'paper_folding'):
                old = assets / 'scenes' / name / 'scene.json'
                self.assertEqual(saved_scene_path(old), SCENE_ASSETS_DIR / name / 'scene.json')
            old.parent.mkdir(parents=True)
            old.touch()
            self.assertEqual(saved_scene_path(old), old)
            custom = Path(folder) / 'custom/test_scene/neon3_targets.json'
            self.assertEqual(saved_scene_path(custom), custom)

    def test_generic_export_has_no_cube_or_table_measurement_requirements(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            recording, session, assets = root/'Neon/2', root/'aligned', root/'assets'
            recording.mkdir(parents=True)
            session.mkdir()
            (assets/'neon').mkdir(parents=True)
            video = recording/'native.mp4'
            for path in [video, video.with_suffix('.time'), recording/'calibration.bin',
                         session/'frame_alignment.csv', session/'mocap_aligned.csv',
                         assets/'neon/marker_mount.json', assets/'neon/geometry.json']:
                path.write_bytes(b'preserved source')
            arrays = dict(timestamp_ns=np.arange(3, dtype=np.int64)*33333333,
                          source_video_frames=np.arange(3)+10,
                          mocap_camera=np.tile(np.eye(4),(3,1,1)),
                          mocap_pose_source_code=np.array([3,4,0],np.uint8),
                          imu_mocap_angle_deg=np.array([1., 2., 3.]), imu_reference_used=np.array([False, True, False]))
            arrays['mocap_camera'][2] = np.nan
            arrays.update(calibrated_camera=arrays['mocap_camera'].copy(),
                          calibrated_glasses=arrays['mocap_camera'].copy(),
                          wear_head_valid=np.array([True, True, False]),
                          wear_head_geometry_warning=np.zeros(3, bool))
            original = {key:value.copy() for key,value in arrays.items()}
            measurements = SimpleNamespace(recording=recording, session=session, video=video, frames=np.arange(3))
            with patch('postprocessing.recording.ASSETS_DIR', assets):
                report = export_recording(measurements, arrays, {}, root/'scene', render=False)
            self.assertEqual(report['imu_vs_mocap_angle_deg']['count'], 2)
            self.assertEqual(report['pipeline_kind'], 'recording')
            self.assertEqual(report['available_camera_modes'], ['vision_calibration'])
            self.assertIsNone(report['target_layout'])
            self.assertIsNone(report['object_reconstruction'])
            self.assertEqual(report['camera_coverage']['valid_frames'], 2)
            self.assertEqual(report['validation_status'], 'NOT_INDEPENDENTLY_VALIDATED')
            self.assertNotIn('heldout_table_corner_error_px',report)
            self.assertFalse(report['processing_pipeline']['cube_tracking_enabled'])
            self.assertFalse((root/'scene/INCOMPLETE').exists())
            with np.load(root/'scene/poses.npz') as result:
                for key in original:
                    np.testing.assert_array_equal(result[key], original[key])

    def test_scene_context_never_creates_demo_cubes(self):
        import mujoco
        for background in ('none', 'table'):
            root = recording_scene_xml(background)
            model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
            self.assertFalse(any(body.get('name','').startswith('cube_') for body in root.iter('body')))
            self.assertEqual(model.nq, 0)
            table = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'table_top')
            self.assertEqual(table >= 0, background == 'table')

    def test_cups_inherit_shared_target_centres_and_measured_table_pose(self):
        import mujoco
        from common.paths import ASSETS_DIR
        from common.scene.assembly import assemble_target_scene
        from common.scene.geometry import load_table_reference
        targets_path = ASSETS_DIR/'scenes/test_scene/neon3_targets.json'
        points = json.loads(targets_path.read_text())['positions_table_m']
        spec = dict(kind='table_target_objects', base_scene=str(ASSETS_DIR/'scenes/test_scene/scene.xml'),
                    targets=str(targets_path), remove_bodies=['cube_red_5cm','cube_blue_5cm','cube_red_7cm','cube_blue_7cm'],
                    objects=[dict(name='cup_'+label,mesh=str(ASSETS_DIR/'objects/cup/cup_1210_estimated.obj'),
                                  target=label,rgba=[.4,.4,.4,1]) for label in points])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'scene.json'
            path.write_text(json.dumps(spec))
            root = assemble_target_scene(path)
            model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model,data)
        table = np.asarray(load_table_reference()['T_global_from_table'])
        for label, point in points.items():
            expected = table[:3,:3] @ np.asarray(point) + table[:3,3]
            np.testing.assert_allclose(data.xpos[model.body('cup_'+label).id], expected, atol=1e-10)
        self.assertEqual(model.nq,0)

    def test_extended_c3d_labels_preserve_all_tracks_and_missing_masks(self):
        import ezc3d
        labels = [f'marker_{i}' for i in range(329)]
        points = np.ones((4,329,2))
        residuals = np.zeros((1,329,2))
        residuals[0,300,1] = -1
        capture = dict(parameters={'POINT': {'LABELS':{'value':labels[:255]}, 'LABELS2':{'value':labels[255:]},
                                            'UNITS':{'value':['mm']}}},
                       header={'points':{'frame_rate':120.,'first_frame':100,'last_frame':101}},
                       data={'points':points,'meta_points':{'residuals':residuals}})
        with tempfile.NamedTemporaryFile(suffix='.c3d') as source, patch.object(ezc3d,'c3d',return_value=capture):
            motion = load_c3d(Path(source.name))
        self.assertEqual(motion.labels,tuple(labels))
        np.testing.assert_array_equal(motion.frame_numbers,[100,101])
        self.assertFalse(motion.valid[1,300])
        self.assertTrue(np.isnan(motion.positions[1,300]).all())
        np.testing.assert_allclose(motion.positions[0,300],.001)


if __name__ == '__main__':
    unittest.main()
