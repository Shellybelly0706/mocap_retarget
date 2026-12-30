"""Opt-in single-window checks against the current Neon 3 reconstruction.

Run with MOCAP_GUI_TESTS=1 MUJOCO_GL=glfw under a display or xvfb-run.
"""
import os
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
RESULT = Path(os.environ['MOCAP_GUI_SCENE']) if 'MOCAP_GUI_SCENE' in os.environ else None
if os.environ.get('MOCAP_GUI_TESTS') == '1' and 'MOCAP_GUI_SCENE' not in os.environ:
    from pipeline.cli import recording_paths, select_result
    try:
        recording, _, folder = recording_paths('1210/3')
        RESULT = select_result(recording, folder)
    except ValueError:
        pass


@unittest.skipUnless(os.environ.get('MOCAP_GUI_TESTS') == '1' and RESULT is not None and RESULT.exists(),
                     'requires GUI opt-in and a local calibrated reconstruction')
class UnifiedPlayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from postprocessing.player.scene import Player
        cls.player = Player(RESULT, 400)
        cls.addClassCleanup(cls.player.close)

    def draw(self):
        p = self.player
        p.root.update()
        for view in (p.mujoco_window, p.video_window, p.sim_window):
            view.draw()
        p.root.update_idletasks()

    def test_one_window_has_three_equal_views_above_controls_and_resizes(self):
        p = self.player
        for width, height in ((1800, 980), (1100, 700), (1501, 850)):
            p.root.geometry(f'{width}x{height}')
            self.draw()
            self.assertLessEqual(p.controls_parent.winfo_height(), p.controls_parent.winfo_reqheight() + 2)
            self.assertGreaterEqual(p.controls_parent.winfo_y(), p.views.winfo_height())
            canvases = [v.canvas for v in (p.mujoco_window, p.video_window, p.sim_window)]
            for canvas in canvases:
                self.assertIs(canvas.winfo_toplevel(), p.root)
            self.assertLessEqual(max(c.winfo_width() for c in canvases)-min(c.winfo_width() for c in canvases), 1)
            self.assertEqual(p.video_window.display_size, p.sim_window.display_size)
            self.assertLess(p.status.winfo_y()+p.status.winfo_height(), p.controls_parent.winfo_height())

    def test_seek_and_overlay_keep_identical_source_frames(self):
        p = self.player
        self.assertIsNotNone(p.scene.renderer.glasses_id)
        self.assertFalse(hasattr(p, 'mode'))
        self.assertFalse(hasattr(p, 'fingertip_standoff'))
        self.assertEqual(p.scene.camera_modes, ['vision_calibration'])
        for index in (0, 131, len(p.times)-1, 400):
            p.overlay.set(False)
            p.seek(index)
            self.draw()
            self.assertEqual(p.scene.frame, index)
            source = p.read_video(int(p.scene.z['source_video_frames'][index]))
            expected_video = cv2.resize(source, (640, 480))
            p.scene.gaze.paint(expected_video, index)
            np.testing.assert_array_equal(p.video_window.frame, expected_video)
            np.testing.assert_array_equal(p.sim_window.frame, p.scene.sim)
            self.assertEqual(p.video_window.frame.shape, p.sim_window.frame.shape)
            self.assertIn('vision_calibration', p.root.title())
            np.testing.assert_array_equal(p.scene.display_poses()[0], p.scene.z['calibrated_camera'])
            np.testing.assert_array_equal(p.scene.display_poses()[1], p.scene.z['mocap_cube_tracking'])
            body = p.scene.model.body('neon_glasses').id
            expected = p.scene.z['calibrated_glasses'][index]
            np.testing.assert_allclose(p.scene.data.xpos[body], expected[:3, 3], atol=1e-10)
            np.testing.assert_allclose(p.scene.data.xmat[body].reshape(3, 3), expected[:3, :3], atol=1e-10)
        p.overlay.set(True)
        p.refresh()
        np.testing.assert_array_equal(p.sim_window.frame,
            cv2.addWeighted(p.video_window.frame, .5, p.scene.sim, .5, 0))
        p.overlay.set(False)
        p.refresh()

    def test_observer_mouse_does_not_change_camera_frames_or_playback(self):
        p = self.player
        p.seek(400)
        self.draw()
        canvas = p.mujoco_window.canvas
        camera_before = (p.scene.camera.azimuth, p.scene.camera.elevation)
        source_before = p.scene.z['calibrated_camera'].copy()
        image_before = p.sim_window.frame.copy()
        observer_before = p.mujoco_window.frame.copy()
        canvas.event_generate('<ButtonPress-1>', x=100, y=100)
        canvas.event_generate('<B1-Motion>', x=180, y=140)
        canvas.event_generate('<ButtonRelease-1>', x=180, y=140)
        self.draw()
        self.assertNotEqual(camera_before, (p.scene.camera.azimuth, p.scene.camera.elevation))
        self.assertFalse(np.array_equal(observer_before, p.mujoco_window.frame))
        self.assertEqual(p.index, 400)
        np.testing.assert_array_equal(source_before, p.scene.z['calibrated_camera'])
        np.testing.assert_array_equal(image_before, p.sim_window.frame)
        distance = p.scene.camera.distance
        canvas.event_generate('<Button-4>', x=100, y=100)
        self.assertNotEqual(distance, p.scene.camera.distance)
        p.mujoco_window.reset_camera()

    def test_keyboard_transport_from_embedded_panel(self):
        p = self.player
        p.seek(400)
        self.draw()
        canvas = p.mujoco_window.canvas
        canvas.focus_force()
        p.root.update()
        canvas.event_generate('<Right>')
        self.assertEqual(p.index, 401)
        canvas.event_generate('<Left>')
        self.assertEqual(p.index, 400)
        canvas.event_generate('<Home>')
        self.assertEqual(p.index, 0)
        canvas.event_generate('<space>')
        self.assertTrue(p.playing)
        canvas.event_generate('<space>')
        self.assertFalse(p.playing)


if __name__ == '__main__':
    unittest.main()
