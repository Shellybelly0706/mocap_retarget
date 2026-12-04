"""Opt-in real GLFW regression: offscreen contexts must not hide replay windows.

Run under an actual display or xvfb-run with MOCAP_GUI_TESTS=1 MUJOCO_GL=glfw.
"""
import os
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))

@unittest.skipUnless(os.environ.get('MOCAP_GUI_TESTS')=='1', 'requires a real GLFW display; set MOCAP_GUI_TESTS=1')
class ViewportVisibilityTests(unittest.TestCase):
    def test_offscreen_renderer_does_not_hide_interactive_views(self):
        import glfw
        import numpy as np
        from utils.neon.real2sim.rendering import CameraMatchedRenderer
        from utils.recording.viewport import MujocoWindow,VideoWindow
        from utils.avatars.table_scene import inspection_camera
        from types import SimpleNamespace
        import mujoco
        renderer=CameraMatchedRenderer(np.array([[200.,0,160],[0,200.,120],[0,0,1.]]),(320,240))
        scene=SimpleNamespace(model=renderer.model,data=renderer.data,options=mujoco.MjvOption(),label='Visibility regression')
        mujoco.mj_forward(scene.model,scene.data)
        scene.camera=inspection_camera(scene.model,scene.data)
        windows=[]
        try:
            # Simulate the hint left by any offscreen context, including a context
            # created between the observer and video window constructors.
            glfw.window_hint(glfw.VISIBLE,glfw.FALSE)
            windows.append(MujocoWindow(scene,lambda _:None,320,240))
            for _ in range(2):
                glfw.window_hint(glfw.VISIBLE,glfw.FALSE)
                window=VideoWindow(lambda _:None,windows[0].window,320,240)
                window.set_frame(np.zeros((240,320,3),np.uint8));windows.append(window)
            glfw.poll_events()
            for window in windows:
                self.assertEqual(glfw.get_window_attrib(window.window,glfw.VISIBLE),glfw.TRUE)
                self.assertFalse(window.should_close)
                window.draw()
        finally:
            renderer.close()
            for window in reversed(windows):window.close()

if __name__=='__main__':unittest.main()
