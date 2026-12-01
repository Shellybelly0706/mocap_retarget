"""Regression checks for native window input without opening desktop windows."""

import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import glfw
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from utils.recording.viewport import MujocoWindow, VideoWindow


class NativeCameraTests(unittest.TestCase):
    def setUp(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="sphere" size=".1"/></worldbody></mujoco>')
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        self.window = MujocoWindow.__new__(MujocoWindow)
        self.window.scene = SimpleNamespace(model=model, camera=camera)
        self.window.last_mouse = (0., 0.)
        self.window.mouse_button = glfw.MOUSE_BUTTON_LEFT

    def move(self, button):
        self.window.mouse_button = button
        self.window.last_mouse = (0., 0.)
        with patch('glfw.get_key', return_value=glfw.RELEASE), patch('glfw.get_window_size', return_value=(640, 480)):
            self.window._cursor_position(None, 80., 30.)

    def test_orbit_uses_current_mujoco_camera_api(self):
        camera = self.window.scene.camera
        original = (camera.azimuth, camera.elevation)
        self.move(glfw.MOUSE_BUTTON_LEFT)
        self.assertNotEqual((camera.azimuth, camera.elevation), original)

    def test_pan_moves_lookat_without_changing_orbit(self):
        camera = self.window.scene.camera
        lookat, azimuth = camera.lookat.copy(), camera.azimuth
        self.move(glfw.MOUSE_BUTTON_RIGHT)
        self.assertFalse(np.allclose(lookat, camera.lookat))
        self.assertEqual(azimuth, camera.azimuth)

    def test_scroll_up_zooms_in_and_down_zooms_out(self):
        camera = self.window.scene.camera
        initial = camera.distance
        self.window._scroll(None, 0, 1)
        self.assertLess(camera.distance, initial)
        zoomed = camera.distance
        self.window._scroll(None, 0, -1)
        self.assertGreater(camera.distance, zoomed)

    def test_both_views_share_transport_keys_without_repeating_play_toggle(self):
        for cls in (MujocoWindow, VideoWindow):
            view = cls.__new__(cls)
            actions = []
            view.on_key = actions.append
            view._key(None, glfw.KEY_SPACE, 0, glfw.PRESS, 0)
            view._key(None, glfw.KEY_SPACE, 0, glfw.REPEAT, 0)
            view._key(None, glfw.KEY_RIGHT, 0, glfw.REPEAT, 0)
            view._key(None, glfw.KEY_HOME, 0, glfw.PRESS, 0)
            self.assertEqual(actions, ['space', 'right', 'home'])


if __name__ == '__main__':
    unittest.main()
