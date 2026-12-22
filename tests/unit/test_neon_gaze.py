"""Check nearest native gaze sampling, missing data masks and the red ring toggle."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from preprocessing.neon.gaze import export_gaze, sample_gaze
from postprocessing.rendering.gaze import GazeOverlay


class NeonGazeTests(unittest.TestCase):
    def test_occlusions_gaps_and_red_ring_in_resized_native_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording = root/'recording'
            recording.mkdir()
            def write(kind, fields, records):
                (recording/f'{kind}.dtype').write_text(repr(fields))
                np.array(records, dtype=fields).tofile(recording/f'{kind} ps1.raw')
            write('gaze', [('x', '<f4'), ('y', '<f4')], [(50, 25), (55, 25), (60, 25), (200, 80), (50, 25)])
            clock = np.array([10, 15, 20, 25, 100], dtype='<i8') * 1_000_000
            clock.tofile(recording/'gaze ps1.time')
            write('worn', [('worn', 'u1')], [(255,), (255,), (0,), (255,), (255,)])
            write('blinks', [('start_timestamp_ns', '<i8'), ('end_timestamp_ns', '<i8')], [(14_000_000, 16_000_000)])
            times = np.array([8, 11, 15, 20, 25, 60, 100, 102]) * 1_000_000
            summary = export_gaze(root, recording, times, (100, 50))
            self.assertEqual(summary['visible_frames'], 2)
            overlay = GazeOverlay(root, recording, times, SimpleNamespace(resolution=(100, 50)))
            np.testing.assert_array_equal(overlay.samples['valid'], [0,1,0,0,0,0,1,0])
            ring = np.zeros((100, 200, 3), dtype=np.uint8)
            overlay.paint(ring, 1)
            y, x = np.where(ring[:, :, 2] == 255)
            self.assertAlmostEqual(float(np.mean(x)), 100, delta=1)
            self.assertAlmostEqual(float(np.mean(y)), 50, delta=1)
            self.assertFalse(ring[50, 100].any())
            hidden = np.zeros_like(ring)
            overlay.paint(hidden, 2)
            overlay.enabled = False
            overlay.paint(hidden, 1)
            self.assertFalse(hidden.any())
            empty = sample_gaze(root, times, (100, 50))
            self.assertFalse(empty['valid'].any())
