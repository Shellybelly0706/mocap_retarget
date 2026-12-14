"""Verify recording selection and completion filtering for the root entrypoints."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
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

            def scene(run, source, *, kalman=False, incomplete=False):
                item = folder / run / 'scene'
                item.mkdir(parents=True)
                (item/'report.json').write_text(json.dumps({'recording': str(source), 'available_camera_modes': ['mocap']}))
                with ZipFile(item/'poses.npz', 'w') as archive:
                    if kalman:
                        archive.writestr('kalman_camera.npy', '')
                        archive.writestr('kalman_glasses.npy', '')
                if incomplete:
                    (item.parent/'INCOMPLETE').touch()
                return item

            expected = scene('01-current', recording, kalman=True)
            scene('02-other-take', recording.with_name('4'), kalman=True)
            unfinished = scene('03-incomplete', recording, kalman=True, incomplete=True)
            recent = scene('04-newest-mocap', recording)
            self.assertEqual(select_result(recording, folder), recent)
            self.assertEqual(select_result(recording, folder, camera_pose='kalman'), expected)
            self.assertEqual(select_result(recording, folder, requested=expected.parent), expected)
            with self.assertRaises(ValueError):
                select_result(recording, folder, requested=unfinished)
