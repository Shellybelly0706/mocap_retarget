"""Regression checks for embedded viewport input without opening a GUI."""

import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from utils.recording.viewport import PairedViewport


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


if __name__ == '__main__':
    unittest.main()
