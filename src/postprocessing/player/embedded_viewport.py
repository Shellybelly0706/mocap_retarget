"""Tk image panels and an interactive offscreen MuJoCo observer."""
import tkinter as tk

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageTk


class ImageViewport:
    """Aspect-preserving image panel in the shared player window."""

    def __init__(self, parent):
        self.canvas = tk.Canvas(parent, background="#0e1318", highlightthickness=0,
                                width=320, height=240)
        self.canvas.pack(fill="both", expand=True)
        self.item = self.canvas.create_image(0, 0, anchor="center")
        self.closed = False
        self.frame = None
        self.photo = None
        self.peers = []
        self._dirty = False
        self._draw_size = None

    @property
    def should_close(self):
        return self.closed

    def set_frame(self, bgr):
        self.frame = bgr.copy()
        self._dirty = True

    def draw(self):
        if self.closed or self.frame is None:
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        # Real and simulated camera panels always use the same pixel canvas,
        # including when the window width does not divide evenly into thirds.
        fit_width = min([width] + [p.canvas.winfo_width() for p in self.peers])
        fit_height = min([height] + [p.canvas.winfo_height() for p in self.peers])
        if min(fit_width, fit_height) <= 1:
            return
        size = (width, height, fit_width, fit_height)
        if not self._dirty and size == self._draw_size:
            return
        h, w = self.frame.shape[:2]
        scale = min(fit_width / w, fit_height / h)
        self.display_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        image = Image.fromarray(cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB))
        image = image.resize(self.display_size, Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(image, master=self.canvas)
        self.canvas.itemconfigure(self.item, image=self.photo)
        self.canvas.coords(self.item, width / 2, height / 2)
        self._dirty = False
        self._draw_size = size

    def close(self):
        self.closed = True
        self.photo = self.frame = None


class ObserverViewport(ImageViewport):
    """Render the observer into Tk; mouse gestures change only its camera."""

    def __init__(self, parent, scene):
        super().__init__(parent)
        self.scene = scene
        self.renderer = mujoco.Renderer(scene.model, height=480, width=640,
                                        max_geom=20000)
        self.initial_camera = (scene.camera.lookat.copy(), scene.camera.distance,
                               scene.camera.azimuth, scene.camera.elevation)
        self._signature = None
        self._mouse = None
        self._last_mouse = (0, 0)
        for button in (1, 2, 3):
            self.canvas.bind(f"<ButtonPress-{button}>", self._press)
            self.canvas.bind(f"<B{button}-Motion>", self._drag)
            self.canvas.bind(f"<ButtonRelease-{button}>", self._release)
        self.canvas.bind("<MouseWheel>", self._scroll)
        self.canvas.bind("<Button-4>", self._scroll)
        self.canvas.bind("<Button-5>", self._scroll)

    def _press(self, event):
        self.canvas.focus_set()
        self._mouse = event.num
        self._last_mouse = (event.x, event.y)

    def _release(self, event):
        self._mouse = None

    def _drag(self, event):
        if self._mouse is None:
            return
        shift = bool(event.state & 1)
        if self._mouse == 3:
            action = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
        elif self._mouse == 2:
            action = mujoco.mjtMouse.mjMOUSE_ZOOM
        else:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        height = max(1, getattr(self, "display_size", (640, 480))[1])
        x, y = self._last_mouse
        mujoco.mjv_moveCamera(self.scene.model, action, (event.x-x)/height,
                              (event.y-y)/height, self.scene.camera)
        self._last_mouse = (event.x, event.y)
        self.draw()

    def _scroll(self, event):
        amount = 1 if event.num == 4 else -1 if event.num == 5 else event.delta / 120
        mujoco.mjv_moveCamera(self.scene.model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                              0, .08 * amount, self.scene.camera)
        self.draw()

    def reset_camera(self):
        lookat, distance, azimuth, elevation = self.initial_camera
        self.scene.camera.lookat[:] = lookat
        self.scene.camera.distance = distance
        self.scene.camera.azimuth = azimuth
        self.scene.camera.elevation = elevation
        self.draw()

    def draw(self):
        if self.closed:
            return
        scene, camera = self.scene, self.scene.camera
        signature = (scene.frame, scene.mode, scene.smooth, scene.contact_physics,scene.known_layout,
                     scene.show_raw, getattr(scene,'show_skeleton',False), getattr(scene,'show_hand_skeleton',True), bytes(scene.options.geomgroup), bytes(scene.options.skingroup),
                     getattr(scene, 'show_fingertip_standoff', False),
                     *camera.lookat, camera.distance, camera.azimuth, camera.elevation)
        if signature != self._signature:
            self.renderer.update_scene(scene.data, camera=camera, scene_option=scene.options)
            scene.add_overlay(self.renderer.scene)
            pixels=cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
            from postprocessing.rendering.skeleton import draw_hand_skeleton
            if getattr(scene,'show_hand_skeleton',True):
                pixels=draw_hand_skeleton(pixels,getattr(scene.renderer,'body_mesh',None),scene.frame,self.renderer.scene)
            self.set_frame(pixels)
            self._signature = signature
        super().draw()

    def close(self):
        if not self.closed:
            self.renderer.close()
        super().close()
