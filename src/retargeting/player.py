"""One window with linked SMPL-X and MuJoCo views and a common timeline."""
import json
from pathlib import Path
import time

import glfw
import mujoco as mj
import numpy as np

from retargeting.neon import Neon
from retargeting.physics import Dynamics, PhysicsStop
from retargeting.solvers.hand_ik import cube_reference
from retargeting.views import LinkedCameras, View, human_model


class Player:
    def __init__(self, folder):
        folder = Path(folder).resolve()
        source = Path(json.loads((folder / "report.json").read_text())["source"])
        self.human, self.mesh = human_model(source)
        self.hdata = mj.MjData(self.human)
        self.neon = Neon(source, self.human, self.mesh)
        self.sim = Dynamics(folder)
        self.model, self.data = self.sim.model, self.sim.data
        with np.load(folder / "hand_motion.npz") as f:
            self.frames = f["source_video_frames"]
            self.rows = f["source_rows"]
            self.side = f["active_hand"]
            self.clips = f["clip_id"]
            self.cubes = f["cube_reference"]
            self.times = (self.sim.stamps - self.sim.stamps[0]) * 1e-9
            if not (np.array_equal(self.frames, self.mesh.source_frames[self.rows])
                    and np.array_equal(f["timestamp_ns"], self.mesh.timestamps[self.rows])):
                raise ValueError("The SMPL-X and retarget timelines differ")
        self.starts = self.sim.starts
        self.fault = ""
        self.mode = "Play"
        self.rate = 1.
        self.views = []
        self.dragging = None
        self.buttons = []
        mj.mj_forward(self.human, self.hdata)
        self.seek(0)
        self.cameras = LinkedCameras((self.human, self.model), (self.hdata, self.data))

    def seek(self, index):
        index = int(np.clip(index, 0, len(self.rows)-1))
        try:
            self.sim.seek(index)
        except PhysicsStop as exc:
            if not hasattr(self, "index"):
                raise
            self.mode, self.fault = "Stopped", str(exc)
            return
        self.fault = ""
        self.index = index
        self.playhead = self.times[self.index]
        row = int(self.rows[self.index])
        self.mesh.set_frame(self.human, row)
        cube_reference(self.hdata, self.cubes[self.index])
        self.neon.update(self.human, self.hdata, self.mesh, row)

    def step(self, direction):
        self.mode = "Pause"
        self.seek(self.index+direction)

    def jump(self, direction):
        self.mode = "Pause"
        self.seek(self.starts[np.clip(self.clips[self.index]+direction, 0, len(self.starts)-1)])

    def toggle(self):
        if self.mode == "Play":
            self.mode = "Pause"
        else:
            self.mode = "Play"
            if self.index == len(self.rows)-1:
                self.seek(0)
            self.last = time.monotonic()

    def key(self, window, key, scancode, action, mods):
        if action == glfw.RELEASE:
            return
        if key in (glfw.KEY_LEFT, glfw.KEY_J):
            self.step(-1)
        elif key in (glfw.KEY_RIGHT, glfw.KEY_K):
            self.step(1)
        elif action == glfw.PRESS:
            actions = {glfw.KEY_SPACE: self.toggle, glfw.KEY_ESCAPE: self.close,
                       glfw.KEY_LEFT_BRACKET: lambda: self.jump(-1), glfw.KEY_RIGHT_BRACKET: lambda: self.jump(1),
                       glfw.KEY_1: self.cameras.reset, glfw.KEY_2: lambda: self.cameras.reset(True),
                       glfw.KEY_MINUS: lambda: self.speed(-1), glfw.KEY_EQUAL: lambda: self.speed(1)}
            if key in actions:
                actions[key]()

    def speed(self, direction=1):
        rates = (.25, .5, 1., 1.5, 2.)
        self.rate = rates[(rates.index(self.rate)+direction) % len(rates)]

    def close(self):
        glfw.set_window_should_close(self.window, True)

    def tick(self):
        now = time.monotonic()
        dt, self.last = min(now - self.last, .2), now
        if self.mode == "Play":
            # A slow redraw may slow playback, but must never omit a pose at 1x.
            last = len(self.times)-1
            limit = min(last, self.index + int(np.ceil(self.rate)))
            target = min(self.playhead + dt * self.rate, self.times[last])
            i = np.searchsorted(self.times, target, side="right")-1
            if i > limit:
                i, target = limit, self.times[limit]
            if i != self.index:
                self.seek(i)
                if self.fault:
                    return
            self.playhead = target
            if self.index == last:
                self.mode = "Pause"

    def scrub(self, x):
        ratio = np.clip((x - 18) / (self.width - 36), 0., 1.)
        self.mode = "Pause"
        self.seek(np.argmin(np.abs(self.times - ratio * self.times[-1])))

    def cursor(self):
        x, y = glfw.get_cursor_pos(self.window)
        w, h = glfw.get_window_size(self.window)
        return x * self.width / max(1, w), (1. - y / max(1, h)) * self.height

    def mouse(self, window, button, action, mods):
        self.dragging = None
        if action != glfw.PRESS:
            return
        x, y = self.cursor()
        if 78 <= y < self.height-34:
            self.dragging = (int(x >= self.width/2), button, x, y)
        elif button == glfw.MOUSE_BUTTON_LEFT:
            if 49 <= y < 78:
                self.dragging = "timeline"
                self.scrub(x)
            elif 10 <= y <= 44:
                for left, right, callback in self.buttons:
                    if left <= x <= right:
                        callback()
                        break

    def motion(self, window, xpos, ypos):
        if self.dragging is None:
            return
        x, y = self.cursor()
        if self.dragging == "timeline":
            self.scrub(x)
            return
        index, button, x0, y0 = self.dragging
        shift = glfw.get_key(window, glfw.KEY_LEFT_SHIFT) or glfw.get_key(window, glfw.KEY_RIGHT_SHIFT)
        if button == glfw.MOUSE_BUTTON_LEFT:
            action = mj.mjtMouse.mjMOUSE_ROTATE_H if shift else mj.mjtMouse.mjMOUSE_ROTATE_V
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            action = mj.mjtMouse.mjMOUSE_MOVE_H if shift else mj.mjtMouse.mjMOUSE_MOVE_V
        else:
            action = mj.mjtMouse.mjMOUSE_ZOOM
        h = max(1, self.height - 112)
        view = self.views[index]
        mj.mjv_moveCamera(view.model, action, (x-x0)/h, (y0-y)/h, view.camera)
        self.cameras.sync(index)
        self.dragging = index, button, x, y

    def scroll(self, window, dx, dy):
        x, y = self.cursor()
        if 78 <= y < self.height-34:
            index = int(x >= self.width/2)
            view = self.views[index]
            mj.mjv_moveCamera(view.model, mj.mjtMouse.mjMOUSE_ZOOM, 0., .08*dy, view.camera)
            self.cameras.sync(index)

    def draw(self):
        w, h = glfw.get_framebuffer_size(self.window)
        if w < 1 or h < 113:
            return
        self.width, self.height = w, h
        rect = mj.MjrRect
        bg, ink = (.075, .095, .125), (.91, .94, .98)
        accent = (.23, .79, .71)
        context = self.views[0].context

        def label(box, text, color=bg, fg=ink):
            mj.mjr_label(box, mj.mjtFont.mjFONT_NORMAL, text, *color, 1., *fg, context)

        mj.mjr_rectangle(rect(0, 0, w, h), *bg, 1.)
        half = (w-2)//2
        for i, title in enumerate(("SMPL-X   /   Reconstruction", "Kinova + LEAP   /   Retarget")):
            left = i * (half+2)
            self.views[i].draw(rect(left, 78, half, h-112))
            label(rect(left, h-34, half, 34), title)
        bar = w - 36
        progress = round(bar * self.times[self.index] / self.times[-1])
        mj.mjr_rectangle(rect(18, 61, bar, 5), .24, .28, .34, 1.)
        mj.mjr_rectangle(rect(18, 61, progress, 5), *accent, 1.)
        for k in self.starts[1:]:
            x = 18 + round(bar * self.times[k] / self.times[-1])
            mj.mjr_rectangle(rect(x, 58, 2, 11), *ink, 1.)
        mj.mjr_rectangle(rect(14+progress, 55, 8, 17), *accent, 1.)
        self.buttons.clear()
        x = 18
        play = "Pause" if self.mode == "Play" else ("Replay" if self.index == len(self.rows)-1 else "Play")
        for text, width, callback in (
                ("Prev", 66, lambda: self.jump(-1)), ("<", 38, lambda: self.step(-1)),
                (play, 78, self.toggle), (">", 38, lambda: self.step(1)), ("Next", 66, lambda: self.jump(1)),
                (f"{self.rate:g}x", 72, self.speed), ("Overview", 100, self.cameras.reset),
                ("Hands", 78, lambda: self.cameras.reset(True))):
            label(rect(x, 10, width, 34), text, accent if text == play else (.15, .19, .24),
                  bg if text == play else ink)
            self.buttons.append((x, x+width, callback))
            x += width + 6
        i = self.index
        info = f"Clip {self.clips[i]+1}/{len(self.starts)}    {self.side[i].title()}    {i+1}/{len(self.rows)}"
        if w > 1110:
            info += f"    Neon {self.frames[i]}    {self.times[i]:.2f} / {self.times[-1]:.2f} s"
        label(rect(x, 10, w-x, 34), "Paused - overlap" if self.fault else info)
        glfw.swap_buffers(self.window)

    def run(self):
        if not glfw.init():
            raise RuntimeError("The interactive viewer requires a desktop display")
        try:
            x, y, width, height = glfw.get_monitor_workarea(glfw.get_primary_monitor())
            w, h = min(width-50, 1700), min(height-110, round(width*.44)+112)
            glfw.window_hint(glfw.SAMPLES, 2)
            self.window = glfw.create_window(w, h, "1210/3    |    Hand retargeting", None, None)
            if not self.window:
                raise RuntimeError("Cannot create the MuJoCo window")
            glfw.set_window_pos(self.window, x+(width-w)//2, y+(height-h)//2)
            glfw.set_window_size_limits(self.window, 880, 480, glfw.DONT_CARE, glfw.DONT_CARE)
            glfw.make_context_current(self.window)
            glfw.swap_interval(1)
            for model, data, camera in zip((self.human, self.model), (self.hdata, self.data), self.cameras.cams):
                self.views.append(View(model, data, camera, self.neon if model is self.human else None))
            self.draw()
            glfw.set_key_callback(self.window, self.key)
            glfw.set_mouse_button_callback(self.window, self.mouse)
            glfw.set_cursor_pos_callback(self.window, self.motion)
            glfw.set_scroll_callback(self.window, self.scroll)
            self.last = time.monotonic()
            while not glfw.window_should_close(self.window):
                if self.mode == "Play":
                    glfw.poll_events()
                else:
                    glfw.wait_events_timeout(.1)
                self.tick()
                self.draw()
        finally:
            for view in self.views:
                view.context.free()
            glfw.terminate()
