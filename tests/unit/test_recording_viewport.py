"""Regression checks for embedded viewport input without opening a GUI."""

import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from utils.recording.viewport import PairedViewport
from utils.recording.player import RecordingPlayer, timeline_index


class OverlayCanvas:
    def __init__(self):
        self.deleted = []
        self.text = None
        self.rectangle = None
        self.lowered = None

    def delete(self, tag):
        self.deleted.append(tag)

    def create_text(self, x, y, **options):
        self.text = (x, y, options)
        return 1

    def bbox(self, _item):
        return (12, 10, 220, 30)

    def create_rectangle(self, *bounds, **options):
        self.rectangle = (bounds, options)
        return 2

    def tag_lower(self, item, below):
        self.lowered = (item, below)


class EmbeddedCameraTests(unittest.TestCase):
    def setUp(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="sphere" size=".1"/></worldbody></mujoco>')
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        self.window = PairedViewport.__new__(PairedViewport)
        self.window.scene = SimpleNamespace(model=model, camera=camera)
        self.window.last_mouse = None
        self.window.mujoco_canvas = SimpleNamespace(
            winfo_height=lambda: 480, focus_set=lambda: None
        )
        self.window.draw_mujoco = lambda: None

    def move(self, button):
        self.window.last_mouse = (0., 0., button)
        self.window._mouse_move(SimpleNamespace(x=80., y=30., state=0))

    def test_orbit_uses_current_mujoco_camera_api(self):
        camera = self.window.scene.camera
        original = (camera.azimuth, camera.elevation)
        self.move(1)
        self.assertNotEqual((camera.azimuth, camera.elevation), original)

    def test_pan_moves_lookat_without_changing_orbit(self):
        camera = self.window.scene.camera
        lookat, azimuth = camera.lookat.copy(), camera.azimuth
        self.move(3)
        self.assertFalse(np.allclose(lookat, camera.lookat))
        self.assertEqual(azimuth, camera.azimuth)

    def test_scroll_up_zooms_in_and_down_zooms_out(self):
        camera = self.window.scene.camera
        initial = camera.distance
        self.window._mouse_wheel(SimpleNamespace(num=4, delta=0))
        self.assertLess(camera.distance, initial)
        zoomed = camera.distance
        self.window._mouse_wheel(SimpleNamespace(num=5, delta=0))
        self.assertGreater(camera.distance, zoomed)

    def test_semantic_overlay_is_drawn_at_panel_top_left(self):
        canvas = OverlayCanvas()
        self.window.semantic_text = "Left: open   |   Right: pinch"
        self.window._draw_semantic_overlay(canvas)

        self.assertIn("semantic_overlay", canvas.deleted)
        self.assertEqual(canvas.text[:2], (12, 10))
        self.assertEqual(
            canvas.text[2]["text"], "Left: open   |   Right: pinch"
        )
        self.assertEqual(canvas.text[2]["anchor"], "nw")
        self.assertEqual(canvas.lowered, (2, 1))

    def test_player_formats_both_current_hand_labels(self):
        player = RecordingPlayer.__new__(RecordingPlayer)
        player.index = 4
        player.hand_semantics = SimpleNamespace(
            at_frame=lambda hand, frame: (
                {"semantic": "grasp"} if hand == "right" and frame == 4 else None
            )
        )

        self.assertEqual(
            player._semantic_overlay_text(),
            "Left: unlabeled   |   Right: grasp",
        )

    def test_shared_time_selects_native_motion_and_video_rows_independently(self):
        motion_times = np.arange(9, dtype=np.float64) / 120.0
        video_times = np.arange(3, dtype=np.float64) / 30.0
        self.assertEqual(timeline_index(motion_times, 0.025), 3)
        self.assertEqual(timeline_index(video_times, 0.025), 0)
        self.assertEqual(timeline_index(motion_times, 0.034), 4)
        self.assertEqual(timeline_index(video_times, 0.034), 1)

    def test_timeline_selection_never_invents_an_intermediate_row(self):
        times = np.array([0.0, 0.01, 0.03])
        self.assertEqual(timeline_index(times, 0.02), 1)
        self.assertEqual(timeline_index(times, -1.0), 0)
        self.assertEqual(timeline_index(times, 1.0), 2)


if __name__ == '__main__':
    unittest.main()
