"""Embedded MuJoCo and Neon views for the unified recording player."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import mujoco
from PIL import Image, ImageTk

from utils.recording.rendering import render_mujoco


class PairedViewport(ttk.Frame):
    """Two synchronized image panels embedded in one Tk application window."""

    def __init__(self, parent, scene, width=640, height=480):
        super().__init__(parent)
        self.scene = scene
        self.closed = False
        self.last_mouse = None
        self.video_rgb = None
        self.semantic_text = "Left: unlabeled   |   Right: unlabeled"
        self._mujoco_photo = None
        self._video_photo = None
        self._resize_after = None
        self.initial_camera = (
            scene.camera.lookat.copy(),
            scene.camera.distance,
            scene.camera.azimuth,
            scene.camera.elevation,
        )

        self.columnconfigure(0, weight=1, uniform="view")
        self.columnconfigure(1, weight=1, uniform="view")
        self.rowconfigure(1, weight=1)
        ttk.Label(self, text=f"MuJoCo | {scene.label}", anchor="center").grid(
            row=0, column=0, sticky="ew", padx=(0, 3), pady=(3, 2)
        )
        ttk.Label(self, text="Neon | Front camera", anchor="center").grid(
            row=0, column=1, sticky="ew", padx=(3, 0), pady=(3, 2)
        )
        self.mujoco_canvas = tk.Canvas(
            self,
            width=width,
            height=height,
            background="#121923",
            highlightthickness=0,
        )
        self.video_canvas = tk.Canvas(
            self,
            width=width,
            height=height,
            background="#0e1318",
            highlightthickness=0,
        )
        self.mujoco_canvas.grid(row=1, column=0, sticky="nsew", padx=(0, 3))
        self.video_canvas.grid(row=1, column=1, sticky="nsew", padx=(3, 0))

        # A stable off-screen size avoids rebuilding the MuJoCo GL context as the
        # user resizes the main window. Tk scales the resulting image to the panel.
        render_width = max(320, min(800, int(width)))
        render_height = max(240, min(600, int(height)))
        self.renderer = mujoco.Renderer(
            scene.model, width=render_width, height=render_height
        )

        for button in (1, 2, 3):
            self.mujoco_canvas.bind(
                f"<ButtonPress-{button}>", self._mouse_press
            )
            self.mujoco_canvas.bind(
                f"<ButtonRelease-{button}>", self._mouse_release
            )
            self.mujoco_canvas.bind(f"<B{button}-Motion>", self._mouse_move)
        self.mujoco_canvas.bind("<MouseWheel>", self._mouse_wheel)
        self.mujoco_canvas.bind("<Button-4>", self._mouse_wheel)
        self.mujoco_canvas.bind("<Button-5>", self._mouse_wheel)
        self.mujoco_canvas.bind("<Configure>", self._schedule_resize_draw)
        self.video_canvas.bind("<Configure>", self._schedule_resize_draw)

    @staticmethod
    def _canvas_size(canvas):
        return max(1, canvas.winfo_width()), max(1, canvas.winfo_height())

    @staticmethod
    def _show(canvas, rgb, photo_attribute, owner):
        width, height = PairedViewport._canvas_size(canvas)
        image = Image.fromarray(rgb)
        image.thumbnail((width, height), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        canvas.delete("frame")
        canvas.create_image(
            width // 2,
            height // 2,
            image=photo,
            anchor="center",
            tags="frame",
        )
        setattr(owner, photo_attribute, photo)

    def set_semantic_text(self, text):
        self.semantic_text = str(text)

    def _draw_semantic_overlay(self, canvas):
        canvas.delete("semantic_overlay")
        text = canvas.create_text(
            12,
            10,
            text=self.semantic_text,
            anchor="nw",
            fill="white",
            font=("TkDefaultFont", 11, "bold"),
            tags="semantic_overlay",
        )
        bounds = canvas.bbox(text)
        if bounds is None:
            return
        background = canvas.create_rectangle(
            bounds[0] - 6,
            bounds[1] - 4,
            bounds[2] + 6,
            bounds[3] + 4,
            fill="#111820",
            outline="#d7e3ee",
            width=1,
            tags="semantic_overlay",
        )
        canvas.tag_lower(background, text)

    def _schedule_resize_draw(self, _event=None):
        if self.closed:
            return
        if self._resize_after is not None:
            self.after_cancel(self._resize_after)
        self._resize_after = self.after(40, self.draw)

    def set_video_frame(self, bgr):
        self.video_rgb = bgr[:, :, ::-1].copy()

    def draw_mujoco(self):
        if self.closed:
            return
        rgb = render_mujoco(self.scene, self.renderer)
        self._show(self.mujoco_canvas, rgb, "_mujoco_photo", self)
        self._draw_semantic_overlay(self.mujoco_canvas)

    def draw_video(self):
        if self.closed or self.video_rgb is None:
            return
        self._show(self.video_canvas, self.video_rgb, "_video_photo", self)
        self._draw_semantic_overlay(self.video_canvas)

    def draw(self):
        self._resize_after = None
        if self.closed:
            return
        self.draw_mujoco()
        self.draw_video()

    def _mouse_press(self, event):
        self.last_mouse = (event.x, event.y, event.num)
        self.mujoco_canvas.focus_set()

    def _mouse_release(self, _event):
        self.last_mouse = None

    def _mouse_move(self, event):
        if self.last_mouse is None:
            return
        previous_x, previous_y, button = self.last_mouse
        shift = bool(event.state & 0x0001)
        if button == 3:
            action = (
                mujoco.mjtMouse.mjMOUSE_MOVE_H
                if shift
                else mujoco.mjtMouse.mjMOUSE_MOVE_V
            )
        elif button == 2:
            action = mujoco.mjtMouse.mjMOUSE_ZOOM
        else:
            action = (
                mujoco.mjtMouse.mjMOUSE_ROTATE_H
                if shift
                else mujoco.mjtMouse.mjMOUSE_ROTATE_V
            )
        height = max(1, self.mujoco_canvas.winfo_height())
        mujoco.mjv_moveCamera(
            self.scene.model,
            action,
            (event.x - previous_x) / height,
            (event.y - previous_y) / height,
            self.scene.camera,
        )
        self.last_mouse = (event.x, event.y, button)
        self.draw_mujoco()

    def _mouse_wheel(self, event):
        if getattr(event, "num", None) == 4:
            direction = 1
        elif getattr(event, "num", None) == 5:
            direction = -1
        else:
            direction = 1 if event.delta > 0 else -1
        mujoco.mjv_moveCamera(
            self.scene.model,
            mujoco.mjtMouse.mjMOUSE_ZOOM,
            0,
            0.08 * direction,
            self.scene.camera,
        )
        self.draw_mujoco()

    def reset_camera(self):
        lookat, distance, azimuth, elevation = self.initial_camera
        self.scene.camera.lookat[:] = lookat
        self.scene.camera.distance = distance
        self.scene.camera.azimuth = azimuth
        self.scene.camera.elevation = elevation
        self.draw_mujoco()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self._resize_after is not None:
            self.after_cancel(self._resize_after)
            self._resize_after = None
        self.renderer.close()
