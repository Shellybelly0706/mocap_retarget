"""Check real scene assembly and seekable transfer estimates on a synthetic hand track."""
import json
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from common.paths import ASSETS_DIR
from common.scene.assembly import assemble_target_scene, scene_sources
from postprocessing.rendering.target_transfers import transfer_tracks


class TransferTests(unittest.TestCase):
    def test_recorded_transfers_follow_marker_in_measured_table_frame(self):
        path = ASSETS_DIR / 'scenes/trial_scenes/cup_carrot/scene.json'
        self.assertIn(ASSETS_DIR / 'objects/carrot/carrot_leaves_1210.obj', scene_sources(path))
        model = mujoco.MjModel.from_xml_string(ET.tostring(assemble_target_scene(path), encoding='unicode'))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        marker = json.loads(path.read_text())['transfer_tracking']['marker']
        frames = np.arange(530, 1100)
        hand = np.zeros((len(frames), 1, 3))
        hand[frames == 575, 0, 2] = .10
        arrays = dict(raw_marker_names=np.array([marker]), raw_markers=hand,
                      source_video_frames=frames, timestamp_ns=frames * 33000000)
        tracks = transfer_tracks(path, Path('/data/1210/Neon/2'), model, data, arrays)
        self.assertEqual(len(tracks), 3)
        for start, end in zip('DEF', 'ABC'):
            track = tracks[model.body('carrot_' + start).id]
            cup_delta = model.body_pos[model.body('cup_' + end).id] - model.body_pos[model.body('cup_' + start).id]
            np.testing.assert_allclose(track[824-530] - track[0], cup_delta, atol=1e-10)
            np.testing.assert_allclose(track[-1], track[0], atol=1e-10)
        self.assertGreater(tracks[model.body('carrot_D').id][575-530, 2], .94)
        hand[frames == 575] = np.nan
        gaps = transfer_tracks(path, Path('/data/1210/Neon/2'), model, data, arrays)
        track = gaps[model.body('carrot_D').id]
        self.assertTrue(np.isnan(track[575-530]).all())
        np.testing.assert_array_equal(track[824-530], tracks[model.body('carrot_D').id][824-530])
        with self.assertRaisesRegex(ValueError, '1210/2'):
            transfer_tracks(path, Path('/data/1210/Neon/4'), model, data, arrays)
