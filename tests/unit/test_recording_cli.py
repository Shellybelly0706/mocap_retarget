"""Verify recording selection and completion filtering for the root entrypoints."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from pipeline.cli import recording_paths, select_result


class RecordingCliTests(unittest.TestCase):
    def test_selects_completed_run_for_the_requested_recording_and_camera(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            recording = data / '1210/Neon/3'
            recording.mkdir(parents=True)
            selected, motive, folder = recording_paths('1210/3', data)
            self.assertEqual(selected, recording)
            self.assertEqual(motive, data / '1210/mocap/csv/3.csv')
            with self.assertRaises(ValueError):
                recording_paths('../3', data)

            def scene(run, source, *, calibrated=False, incomplete=False):
                item = folder / run / 'scene'
                item.mkdir(parents=True)
                report = dict(recording=str(source), pipeline_kind='recording')
                if calibrated:
                    report['vision_calibration'] = dict(method='vision_calibration')
                (item/'report.json').write_text(json.dumps(report))
                with ZipFile(item/'poses.npz', 'w') as archive:
                    archive.writestr('kalman_camera.npy', '')
                    archive.writestr('kalman_glasses.npy', '')
                    if calibrated:
                        for name in ('calibrated_camera','calibrated_glasses','wear_head_valid','wear_head_geometry_warning'):
                            archive.writestr(name + '.npy', '')
                if incomplete:
                    (item.parent/'INCOMPLETE').touch()
                return item

            expected = scene('01-current', recording, calibrated=True)
            scene('02-other-take', recording.with_name('4'), calibrated=True)
            unfinished = scene('03-incomplete', recording, calibrated=True, incomplete=True)
            recent = scene('04-newest-mocap', recording)
            self.assertEqual(select_result(recording, folder), expected)
            with self.assertRaises(ValueError):
                select_result(recording, folder, requested=recent)
            for mode in ('imu', 'kalman', 'mocap', 'calibrated'):
                with self.assertRaisesRegex(ValueError, 'vision_calibration'):
                    select_result(recording, folder, camera_pose=mode)
            self.assertEqual(select_result(recording, folder, requested=expected.parent), expected)
            with self.assertRaises(ValueError):
                select_result(recording, folder, requested=unfinished)

    def test_cli_fits_paired_c3d_by_default_for_general_and_demo(self):
        from pipeline.cli import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            motive = root/'mocap/csv/3.csv'
            motive.parent.mkdir(parents=True)
            motive.write_text('Format Version,1.23,Take Name,Original Take_001\n')
            source = root/'mocap/c3d/Original Take_001.c3d'
            source.parent.mkdir()
            source.touch()
            recording = root/'Neon/3'
            for pipeline, target in [('recording', 'pipeline.recording.run_raw_recording'),
                                     ('table-cubes-demo', 'pipeline.demos.table_cubes.run_raw_scene')]:
                for options, expected in [([], source), (['--camera-only'], None)]:
                    with self.subTest(pipeline=pipeline, options=options), \
                         patch('sys.argv', ['pipeline', 'reconstruct', '1210/3', '--pipeline', pipeline, *options]), \
                         patch('pipeline.cli.recording_paths', return_value=(recording, motive, root/'results')), \
                         patch(target, return_value={}) as run:
                        main()
                        self.assertTrue(run.call_args.kwargs['kalman_fusion'])
                        self.assertEqual(run.call_args.kwargs['c3d'], expected)
                        self.assertEqual(run.call_args.kwargs['hand_layout'] is not None, expected is not None)

    def test_recordings_select_their_registered_scenes(self):
        from pipeline.cli import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            motive = root/'take.csv'
            motive.touch()
            for take, expected_scene in [(2, 'cup_carrot'), (4, 'paper_folding'), (5, 'bag_packing')]:
                with patch('sys.argv', ['pipeline', 'reconstruct', f'1210/{take}', '--camera-only']), \
                     patch('pipeline.cli.recording_paths', return_value=(root/'Neon'/str(take), motive, root)), \
                     patch('pipeline.recording.run_raw_recording', return_value={}) as run:
                    main()
                    asset = run.call_args.kwargs['scene_asset']
                    self.assertEqual(asset.parent.name if asset else None, expected_scene)
                    self.assertEqual(run.call_args.kwargs['background'], 'table')

    def test_default_reconstruction_does_not_invoke_cube_demo(self):
        from pipeline.cli import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording = root/'Neon/2'
            recording.mkdir(parents=True)
            motive = root/'2.csv'
            motive.touch()
            with patch('sys.argv', ['pipeline', 'reconstruct', '1210/2', '--no-render', '--background', 'table']), \
                 patch('pipeline.cli.recording_paths', return_value=(recording, motive, root/'reconstruction')), \
                 patch('pipeline.recording.run_raw_recording', return_value={}) as general, \
                 patch('pipeline.demos.table_cubes.run_raw_scene') as demo:
                main()
            general.assert_called_once()
            self.assertIsNone(general.call_args.args[3])
            self.assertEqual(general.call_args.kwargs['background'], 'table')
            demo.assert_not_called()
