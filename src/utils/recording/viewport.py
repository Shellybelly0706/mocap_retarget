"""Native on-screen MuJoCo OpenGL viewport with a separate synchronized video window."""

import mujoco
import numpy as np
from OpenGL import GL
import glfw


def draw_skeleton_xray(scene, render_scene, width, height):
    """Draw exact world-space joints over skin in the current GPU framebuffer."""
    if not (getattr(scene, 'skeleton_xray', False) and scene.options.geomgroup[2]
            and scene.options.skingroup[4]):
        return
    camera = mujoco.mjv_averageCamera(render_scene.camera[0], render_scene.camera[1])
    forward = np.asarray(camera.forward, dtype=float)
    forward /= np.linalg.norm(forward)
    side = np.cross(forward, camera.up)
    side /= np.linalg.norm(side)
    up = np.cross(side, forward)
    view = np.eye(4)
    view[:3, :3] = np.stack((side, up, -forward))
    view[:3, 3] = -view[:3, :3] @ camera.pos
    half_width = .5 * (camera.frustum_top - camera.frustum_bottom) * width / height
    left, right = camera.frustum_center - half_width, camera.frustum_center + half_width
    mode = int(GL.glGetIntegerv(GL.GL_MATRIX_MODE))
    GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
    GL.glMatrixMode(GL.GL_PROJECTION)
    GL.glPushMatrix()
    GL.glLoadIdentity()
    projection = GL.glOrtho if camera.orthographic else GL.glFrustum
    projection(left, right, camera.frustum_bottom, camera.frustum_top,
               camera.frustum_near, camera.frustum_far)
    GL.glMatrixMode(GL.GL_MODELVIEW)
    GL.glPushMatrix()
    GL.glLoadMatrixd(np.ascontiguousarray(view.T))
    try:
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_TEXTURE_2D)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glColor3f(.02, .15, 1.)
        GL.glLineWidth(3.)
        points = scene.skeleton_positions[scene.frame]
        visible = scene.skeleton_visible_joints
        GL.glBegin(GL.GL_LINES)
        for joint, parent in enumerate(scene.skeleton_parents):
            if parent >= 0 and visible[joint] and visible[parent]:
                GL.glVertex3dv(points[parent])
                GL.glVertex3dv(points[joint])
        GL.glEnd()
        for fingers, size in ((False, 7.), (True, 3.)):
            GL.glPointSize(size)
            GL.glBegin(GL.GL_POINTS)
            for joint in np.flatnonzero(visible):
                if (joint >= 25) == fingers:
                    GL.glVertex3dv(points[joint])
            GL.glEnd()
    finally:
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPopMatrix()
        GL.glMatrixMode(mode)
        GL.glPopAttrib()



KEY_ACTIONS = {
    glfw.KEY_SPACE: 'space', glfw.KEY_LEFT: 'left', glfw.KEY_RIGHT: 'right',
    glfw.KEY_HOME: 'home',
    glfw.KEY_A: 'left', glfw.KEY_D: 'right', glfw.KEY_R: 'home',
}


class MujocoWindow:
    """Independent native MuJoCo window with mouse camera controls."""

    def __init__(self, scene, on_key, width=800, height=650):
        self.scene, self.on_key = scene, on_key
        self.closed = False
        self.mouse_button = None
        self.last_mouse = (0., 0.)
        if not glfw.init():
            raise RuntimeError('MuJoCo viewing requires an available desktop display')
        # MuJoCo's offscreen GLFW context leaves VISIBLE=False globally.
        # Every interactive window must opt back into desktop visibility.
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
        glfw.window_hint(glfw.DEPTH_BITS, 24)
        glfw.window_hint(glfw.STENCIL_BITS, 8)
        self.window = glfw.create_window(width, height, 'MuJoCo | ' + scene.label, None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError('Could not open the MuJoCo OpenGL window')
        glfw.make_context_current(self.window)
        glfw.swap_interval(0)
        self.render_scene = mujoco.MjvScene(scene.model, maxgeom=20000)
        self.context = mujoco.MjrContext(scene.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, self.context)
        glfw.set_mouse_button_callback(self.window, self._mouse_button)
        glfw.set_cursor_pos_callback(self.window, self._cursor_position)
        glfw.set_scroll_callback(self.window, self._scroll)
        glfw.set_key_callback(self.window, self._key)
        self.initial_camera = (scene.camera.lookat.copy(), scene.camera.distance,
                               scene.camera.azimuth, scene.camera.elevation)

    def _key(self, window, key, scancode, action, mods):
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key in KEY_ACTIONS and (action == glfw.PRESS or key in (glfw.KEY_LEFT, glfw.KEY_RIGHT)):
            self.on_key(KEY_ACTIONS[key])

    def _mouse_button(self, window, button, action, mods):
        self.mouse_button = button if action == glfw.PRESS else None
        self.last_mouse = glfw.get_cursor_pos(window)

    def _cursor_position(self, window, x, y):
        previous = self.last_mouse
        self.last_mouse = (x, y)
        if self.mouse_button is None:
            return
        shift = (glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS or
                 glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS)
        if self.mouse_button == glfw.MOUSE_BUTTON_RIGHT:
            action = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
        elif self.mouse_button == glfw.MOUSE_BUTTON_MIDDLE:
            action = mujoco.mjtMouse.mjMOUSE_ZOOM
        else:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        height = max(1, glfw.get_window_size(window)[1])
        # MuJoCo 3.17 uses the camera directly; no MjvScene argument.
        mujoco.mjv_moveCamera(self.scene.model, action, (x - previous[0]) / height,
                              (y - previous[1]) / height, self.scene.camera)

    def _scroll(self, window, xoffset, yoffset):
        mujoco.mjv_moveCamera(self.scene.model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                              0, .08 * yoffset, self.scene.camera)

    def reset_camera(self):
        lookat, distance, azimuth, elevation = self.initial_camera
        self.scene.camera.lookat[:] = lookat
        self.scene.camera.distance = distance
        self.scene.camera.azimuth = azimuth
        self.scene.camera.elevation = elevation

    @property
    def should_close(self):
        return self.closed or glfw.window_should_close(self.window)

    def draw(self, swap=True):
        if self.should_close or glfw.get_window_attrib(self.window, glfw.ICONIFIED):
            return
        glfw.make_context_current(self.window)
        width, height = glfw.get_framebuffer_size(self.window)
        if width < 1 or height < 1:
            return
        mujoco.mjv_updateScene(self.scene.model, self.scene.data, self.scene.options,
                               None, self.scene.camera, mujoco.mjtCatBit.mjCAT_ALL,
                               self.render_scene)
        overlay = getattr(self.scene, 'add_overlay', None)
        if overlay is not None:
            overlay(self.render_scene)
        mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), self.render_scene, self.context)
        draw_skeleton_xray(self.scene, self.render_scene, width, height)
        if swap:
            glfw.swap_buffers(self.window)

    def close(self):
        if not self.closed:
            glfw.make_context_current(self.window)
            self.context.free()
            self.render_scene = None
            glfw.destroy_window(self.window)
            glfw.terminate()
            self.closed = True


class VideoWindow:
    """Native video window, updated from the same authoritative player frame."""

    def __init__(self, on_key, share, width=800, height=650):
        self.on_key = on_key
        self.closed = False
        self.frame_size = None
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
        self.window = glfw.create_window(width, height, 'Neon | Front camera', None, share)
        if not self.window:
            raise RuntimeError('Could not open the Neon video window')
        glfw.make_context_current(self.window)
        glfw.swap_interval(0)
        self.texture = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        glfw.set_key_callback(self.window, self._key)

    def _key(self, window, key, scancode, action, mods):
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key in KEY_ACTIONS and (action == glfw.PRESS or key in (glfw.KEY_LEFT, glfw.KEY_RIGHT)):
            self.on_key(KEY_ACTIONS[key])

    def set_frame(self, bgr):
        glfw.make_context_current(self.window)
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        height, width = rgb.shape[:2]
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        if self.frame_size == (width, height):
            GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, width, height,
                               GL.GL_RGB, GL.GL_UNSIGNED_BYTE, rgb)
        else:
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB, width, height, 0,
                            GL.GL_RGB, GL.GL_UNSIGNED_BYTE, rgb)
            self.frame_size = (width, height)

    @property
    def should_close(self):
        return self.closed or glfw.window_should_close(self.window)

    def draw(self, swap=True):
        if self.should_close or glfw.get_window_attrib(self.window, glfw.ICONIFIED):
            return
        glfw.make_context_current(self.window)
        width, height = glfw.get_framebuffer_size(self.window)
        if width < 1 or height < 1:
            return
        GL.glViewport(0, 0, width, height)
        GL.glClearColor(.055, .075, .095, 1.)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        if self.frame_size:
            aspect = self.frame_size[0] / self.frame_size[1]
            x, y = min(1., aspect / (width / height)), min(1., (width / height) / aspect)
            GL.glMatrixMode(GL.GL_PROJECTION)
            GL.glLoadIdentity()
            GL.glMatrixMode(GL.GL_MODELVIEW)
            GL.glLoadIdentity()
            GL.glDisable(GL.GL_DEPTH_TEST)
            GL.glEnable(GL.GL_TEXTURE_2D)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
            GL.glColor3f(1, 1, 1)
            GL.glBegin(GL.GL_QUADS)
            for u, v, px, py in ((0, 1, -x, -y), (1, 1, x, -y), (1, 0, x, y), (0, 0, -x, y)):
                GL.glTexCoord2f(u, v)
                GL.glVertex2f(px, py)
            GL.glEnd()
            GL.glDisable(GL.GL_TEXTURE_2D)
        if swap:
            glfw.swap_buffers(self.window)

    def close(self):
        if not self.closed:
            glfw.make_context_current(self.window)
            GL.glDeleteTextures([self.texture])
            glfw.destroy_window(self.window)
            self.closed = True
