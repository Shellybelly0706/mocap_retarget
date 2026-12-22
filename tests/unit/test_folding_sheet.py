"""Check physical sheet dimensions, layer stacking and deterministic folded poses."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from common.scene.folding_sheet import sheet_poses


class FoldingSheetTests(unittest.TestCase):
    def test_a4_footprint_halves_twice_and_stacks_above_table(self):
        width, length, thick = .297, .210, .0001
        states = np.array([[0,0,0,0,0], [0,0,0,180,0], [0,0,90,180,180]])
        tracks = sheet_poses(width, length, thick, states)
        corners = np.array([[x*width/4, y*length/4, 0] for x in (-1, 1) for y in (-1, 1)])
        for frame, expected in enumerate(((width,length), (width/2,length), (length/2,width/2))):
            points = []
            heights = []
            for pos, quat in tracks.values():
                rotation = Rotation.from_quat(quat[frame, [1,2,3,0]])
                points.extend(rotation.apply(corners) + pos[frame])
                heights.append(pos[frame, 2])
            np.testing.assert_allclose(np.ptp(points, axis=0)[:2], expected, atol=1e-10)
            self.assertGreater(min(heights), thick/2)
            self.assertEqual(len(set(np.round(heights, 7))), 2**frame)
