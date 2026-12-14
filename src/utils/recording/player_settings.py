"""Shared Player settings, timestamp transport and native playback windows."""
from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk, font as tkfont

import cv2
import glfw
import numpy as np

from utils.recording.viewport import MujocoWindow, VideoWindow
from utils.synchronization.neon_video import read_video_frame


class TrackingStatus(ttk.Frame):
    """Readable label/value rows while retaining the transport's text API."""

    def __init__(self, parent):
        super().__init__(parent, padding=(12, 8))
        self.columnconfigure(1, weight=1)
        self._text = ""
        self._rows = []
        self.bind("<Configure>", self._wrap)

    def _wrap(self, event=None):
        width = max(200, self.winfo_width() - 150)
        for title, value in self._rows:
            value.configure(wraplength=width)

    def configure(self, cnf=None, **options):
        if "text" not in options:
            return super().configure(cnf, **options)
        self._text = options.pop("text")
        for i, line in enumerate(self._text.splitlines()):
            if i == len(self._rows):
                title = ttk.Label(self, style="StatusTitle.TLabel", anchor="nw")
                value = ttk.Label(self, anchor="nw", justify="left")
                self._rows.append((title, value))
            title, value = self._rows[i]
            heading, separator, content = line.partition(":")
            title.configure(text=heading if separator else "")
            value.configure(text=content.strip() if separator else line)
            title.grid(row=i, column=0, sticky="nw", padx=(0, 16), pady=2)
            value.grid(row=i, column=1, sticky="ew", pady=2)
        for title, value in self._rows[len(self._text.splitlines()):]:
            title.grid_remove()
            value.grid_remove()
        self._wrap()
        if options:
            return super().configure(cnf, **options)

    def cget(self, key):
        return self._text if key == "text" else super().cget(key)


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
            self.configure_theme()
            self.root.title("Player settings | " + title)
            self.controls_parent = self.root
            self.build_windows()
            parent = self.controls_parent
            self.speed = tk.StringVar(value="1.0")
            self.loop = tk.BooleanVar(value=True)
            ttk.Label(parent, text=description, style="Subtitle.TLabel").pack(anchor="w", padx=12, pady=(5, 2))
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
                button = ttk.Button(controls, text=label, command=callback,
                                    style="Primary.TButton" if label == "Play / Pause" else "TButton")
                button.pack(side="left", padx=3, pady=5)
                if label == "Play / Pause":
                    self.play_button = button
            ttk.Label(controls, text="Speed").pack(side="left", padx=(15, 3))
            speed = ttk.Combobox(controls, textvariable=self.speed,
                                 values=("0.25", "0.5", "1.0", "2.0"),
                                 width=5, state="readonly")
            speed.pack(side="left")
            speed.bind("<<ComboboxSelected>>", lambda _: self._anchor())
            ttk.Checkbutton(controls, text="Loop", variable=self.loop).pack(side="left", padx=5)
            self.build_view_controls(controls)
            debug = ttk.LabelFrame(parent, text="View options")
            debug.pack(fill="x", padx=12, pady=5)
            self.build_display_controls(debug)
            self.status = TrackingStatus(parent)
            self.status.pack(anchor="w", fill="x", padx=15, pady=3)

            self.build_footer()
            help_label = ttk.Label(parent, justify="left", style="Hint.TLabel", text=(
                "View: left drag to orbit   ·   right drag to pan   ·   wheel to zoom\n"
                "Keys: Space play / pause   ·   ← / → step   ·   Home restart   ·   Esc close"))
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

    def configure_theme(self):
        """Use consistent, readable controls across desktop platforms."""
        style = ttk.Style(self.root)
        style.theme_use("clam")
        available = set(tkfont.families(self.root))
        family = next((name for name in ("Segoe UI", "Noto Sans", "DejaVu Sans", "Helvetica")
                       if name in available), tkfont.nametofont("TkDefaultFont").actual("family"))
        tkfont.nametofont("TkDefaultFont").configure(family=family, size=10)
        tkfont.nametofont("TkTextFont").configure(family=family, size=10)
        self.root.configure(background="#edf2f7")
        style.configure(".", font="TkDefaultFont", foreground="#203047")
        style.configure("TFrame", background="#ffffff")
        style.configure("App.TFrame", background="#edf2f7")
        style.configure("TLabel", background="#ffffff")
        style.configure("PanelTitle.TLabel", font=(family, 10, "bold"), padding=(10, 7))
        style.configure("Subtitle.TLabel", background="#edf2f7", foreground="#56677d")
        style.configure("Hint.TLabel", background="#edf2f7", foreground="#617188", font=(family, 9))
        style.configure("StatusTitle.TLabel", background="#ffffff", foreground="#50637e", font=(family, 10, "bold"))
        style.configure("TLabelframe", background="#ffffff", bordercolor="#d8e1ed", relief="solid")
        style.configure("TLabelframe.Label", background="#edf2f7", foreground="#41536d",
                        font=(family, 10, "bold"))
        style.configure("TButton", background="#f5f7fb", bordercolor="#cfd9e7", padding=(9, 5))
        style.map("TButton", background=[("active", "#e5edfc"), ("pressed", "#d8e5fc")])
        style.configure("Primary.TButton", background="#3267d6", foreground="#ffffff", bordercolor="#3267d6")
        style.map("Primary.TButton", background=[("active", "#2858bd"), ("pressed", "#214ba6")],
                  foreground=[("active", "#ffffff")])
        style.configure("TCheckbutton", background="#ffffff", padding=(5, 5))
        style.map("TCheckbutton", background=[("active", "#f0f5ff")])
        style.configure("TCombobox", padding=4, fieldbackground="#ffffff", bordercolor="#cfd9e7")
        style.configure("Horizontal.TScale", background="#edf2f7", troughcolor="#d6e0ee")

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
        if getattr(self, "play_button", None) is not None:
            self.play_button.configure(text="Pause" if self.playing else "Play")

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
