"""Shared Player settings, timestamp transport and native playback windows."""
from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk

import cv2
import glfw
import numpy as np

from utils.recording.viewport import MujocoWindow, VideoWindow
from utils.synchronization.neon_video import read_video_frame


class PlayerSettings:
    """One frame index drives the scene, video and timeline in both players.

    Subclasses provide display controls and refresh their scene/video/status.
    Camera interaction always redraws, including when playback is paused.
    """
    view_columns = 2
    poll_native_events = True

    def __init__(self, scene, video_path, times, *, title, description, index=0):
        self.scene = scene
        self.times = np.asarray(times, dtype=float)
        if (self.times.ndim != 1 or not len(self.times) or
                not np.isfinite(self.times).all() or np.any(np.diff(self.times) <= 0)):
            raise ValueError("Player times must be finite and strictly increasing")
        self.index = int(np.clip(index, 0, len(self.times) - 1))
        self.playing = False
        self.closed = False
        self.seeking = False
        self.anchor_time = self.times[self.index]
        self.anchor_wall = time.monotonic()
        self.video_state = {}
        self.capture = cv2.VideoCapture(str(video_path))
        self.root = self.mujoco_window = self.video_window = None
        self.extra_windows = []
        self._tick_after = None
        if not self.capture.isOpened():
            self.capture.release()
            raise ValueError(f"Cannot open front-camera video: {video_path}")
        try:
            self.root = tk.Tk()
            self.root.title("Player settings | " + title)
            self.controls_parent = self.root
            self.build_windows()
            parent = self.controls_parent
            self.speed = tk.StringVar(value="1.0")
            self.loop = tk.BooleanVar(value=True)
            ttk.Label(parent, text=description).pack(anchor="w", padx=15, pady=(8, 2))
            self.slider = ttk.Scale(parent, from_=0, to=len(self.times)-1,
                                    command=self._slider_seek)
            self.slider.pack(fill="x", padx=15, pady=6)
            controls = ttk.LabelFrame(parent, text="Playback")
            controls.pack(fill="x", padx=10)
            for label, callback in (
                ("Restart", lambda: self.seek(0)),
                ("Previous", lambda: self.seek(self.index - 1)),
                ("Play / Pause", self.toggle),
                ("Next", lambda: self.seek(self.index + 1)),
            ):
                ttk.Button(controls, text=label, command=callback).pack(side="left", padx=2)
            ttk.Label(controls, text="Speed").pack(side="left", padx=(15, 3))
            speed = ttk.Combobox(controls, textvariable=self.speed,
                                 values=("0.25", "0.5", "1.0", "2.0"),
                                 width=5, state="readonly")
            speed.pack(side="left")
            speed.bind("<<ComboboxSelected>>", lambda _: self._anchor())
            ttk.Checkbutton(controls, text="Loop", variable=self.loop).pack(side="left", padx=5)
            self.build_view_controls(controls)
            debug = ttk.LabelFrame(parent, text="Display")
            debug.pack(fill="x", padx=12, pady=5)
            self.build_display_controls(debug)
            self.status = ttk.Label(parent, justify="left")
            self.status.pack(anchor="w", fill="x", padx=15, pady=3)
            self.status.bind("<Configure>", lambda event: self.status.configure(wraplength=max(1, event.width)))
            self.build_footer()
            help_label = ttk.Label(parent, justify="left", text="MuJoCo: left-drag orbit, right-drag pan, middle-drag/wheel zoom. Shift: horizontal axis. Space: play/pause. Left/Right: step. Home: restart.")
            help_label.pack(anchor="w", fill="x", padx=15, pady=(2, 8))
            help_label.bind("<Configure>", lambda event: help_label.configure(wraplength=max(1, event.width)))
            self.root.bind("<space>", lambda _: self.toggle())
            self.root.bind("<Left>", lambda _: self.seek(self.index - 1))
            self.root.bind("<Right>", lambda _: self.seek(self.index + 1))
            self.root.bind("<Home>", lambda _: self.seek(0))
            self.root.bind("<Escape>", lambda _: self.close())
            self.root.protocol("WM_DELETE_WINDOW", self.close)
            self.root.update_idletasks()
            self.refresh()
            self._tick_after = self.root.after(16, self._tick)
        except Exception:
            self.close()
            raise

    def build_windows(self):
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        columns = self.view_columns
        width = min(800, max(280, (screen_width - 20*(columns+1)) // columns))
        height = min(680, max(320, screen_height - 350))
        if columns > 2:
            height = min(height, int(width*.75)+110)
        self.root.geometry(f"{min(1320, screen_width-40)}x280+20+{height+70}")
        self.root.minsize(940, 260)
        self.mujoco_window = MujocoWindow(self.scene, self._key, width, height)
        self.video_window = VideoWindow(self._key, self.mujoco_window.window, width, height)
        glfw.set_window_pos(self.mujoco_window.window, 20, 35)
        glfw.set_window_pos(self.video_window.window, width + 40, 35)
        self.build_extra_windows(width, height)

    def build_extra_windows(self,width,height):
        pass

    def close_extra_resources(self):
        pass

    def build_view_controls(self, controls):
        ttk.Button(controls, text="Reset view", command=self.mujoco_window.reset_camera).pack(side="left", padx=3)

    def build_display_controls(self, controls):
        raise NotImplementedError

    def build_footer(self):
        pass

    def _anchor(self):
        self.anchor_time = self.times[self.index]
        self.anchor_wall = time.monotonic()

    def toggle(self):
        if not self.playing and self.index == len(self.times) - 1:
            self.index = 0
        self.playing = not self.playing
        self._anchor()
        self.refresh()

    def seek(self, index):
        self.playing = False
        self.index = int(np.clip(index, 0, len(self.times) - 1))
        self._anchor()
        self.refresh()

    def _slider_seek(self, value):
        if not self.seeking:
            self.seek(round(float(value)))

    def _key(self, key):
        if key == "space":
            self.toggle()
        elif key == "left":
            self.seek(self.index - 1)
        elif key == "right":
            self.seek(self.index + 1)
        elif key == "home":
            self.seek(0)

    def _tick(self):
        self._tick_after = None
        if self.closed:
            return
        if self.poll_native_events:
            glfw.poll_events()
        if self.mujoco_window.should_close or self.video_window.should_close or any(w.should_close for w in getattr(self,"extra_windows",[])):
            self.close()
            return
        previous = self.index
        if self.playing:
            target = self.anchor_time + (time.monotonic() - self.anchor_wall) * float(self.speed.get())
            if target > self.times[-1]:
                if self.loop.get():
                    self.index = 0
                    self._anchor()
                else:
                    self.index = len(self.times) - 1
                    self.playing = False
            else:
                self.index = max(0, int(np.searchsorted(self.times, target, side="right") - 1))
            if self.index != previous or not self.playing:
                self.refresh()
        self.mujoco_window.draw()
        self.video_window.draw()
        for window in getattr(self,"extra_windows",[]):window.draw()
        self._tick_after = self.root.after(8, self._tick)

    def read_video(self, source_index):
        return read_video_frame(self.capture, int(source_index), self.video_state)

    def update_status(self, text):
        self.seeking = True
        try:
            self.slider.set(self.index)
        finally:
            self.seeking = False
        self.status.configure(text=text)

    def refresh(self):
        raise NotImplementedError

    def close(self):
        if not self.closed:
            self.closed = True
            if self.root is not None and getattr(self,'_tick_after',None) is not None:
                try:self.root.after_cancel(self._tick_after)
                except tk.TclError:pass
                self._tick_after=None
            self.capture.release()
            self.close_extra_resources()
            for window in getattr(self,"extra_windows",[]):window.close()
            if self.video_window is not None:
                self.video_window.close()
            if self.mujoco_window is not None:
                self.mujoco_window.close()
            if self.root is not None:
                self.root.destroy()

    def run(self):
        try:
            self.root.mainloop()
        finally:
            self.close()
