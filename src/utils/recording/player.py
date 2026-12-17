"""One-window player for synchronized MuJoCo, Neon and annotation controls."""

from __future__ import annotations

import json
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from utils.recording.hand_semantics import (
    HAND_SEMANTICS,
    HandSemanticStore,
    default_hand_semantics_path,
)
from utils.recording.viewport import PairedViewport
from utils.synchronization.neon_video import read_video_frame


def timeline_index(times: np.ndarray, target: float) -> int:
    """Return the latest saved sample at or before a shared playback time."""
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1 or len(times) == 0:
        raise ValueError("Playback times must be a nonempty one-dimensional array")
    if len(times) > 1 and np.any(np.diff(times) <= 0):
        raise ValueError("Playback times must increase strictly")
    return int(
        np.clip(
            np.searchsorted(times, target, side="right") - 1,
            0,
            len(times) - 1,
        )
    )


class RecordingPlayer:
    def __init__(self, scene, hand_annotations_path=None):
        self.scene = scene
        self.session = scene.session
        self.index = 0
        self.motion_index = int(scene.aligned_motion_indices[0])
        self.current_time = float(self.session.times[0])
        self.playing = False
        self.closed = False
        self.seeking = False
        self.anchor_time = 0.0
        self.anchor_wall = time.monotonic()
        self.video_state = {}
        self.capture = cv2.VideoCapture(
            str(self.session.directory / "front_camera_aligned.mp4")
        )
        if not self.capture.isOpened():
            raise ValueError("Cannot open aligned front-camera video")
        annotation_path = hand_annotations_path or default_hand_semantics_path(
            self.session.directory
        )
        self.hand_semantics = HandSemanticStore(annotation_path, self.session)
        self.selection_start = None
        self.selection_end = None
        self.annotation_notice = ""
        self.root = tk.Tk()
        self.root.title("OptiTrack + Neon | Paired recording player")
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        window_width = min(1600, max(1000, screen_width - 60))
        window_height = min(1000, max(700, screen_height - 80))
        view_width = max(400, (window_width - 30) // 2)
        view_height = max(320, window_height - 340)
        self.root.geometry(f"{window_width}x{window_height}+20+20")
        self.root.minsize(1000, 700)
        try:
            self.viewport = PairedViewport(
                self.root, scene, view_width, view_height
            )
        except Exception:
            self.capture.release()
            self.root.destroy()
            raise
        settings = ttk.Frame(self.root)
        settings.pack(side="bottom", fill="x")
        self.viewport.pack(
            side="top", fill="both", expand=True, padx=10, pady=(7, 3)
        )
        self.speed = tk.StringVar(value="1.0")
        self.loop = tk.BooleanVar(value=True)
        self.axis_visible = tk.BooleanVar(value=True)
        self.imu_frame_visible = tk.BooleanVar(value=True)
        self.imu_orientation = tk.BooleanVar(value=scene.use_imu)
        self.skeleton_visible = tk.BooleanVar(value=bool(scene.options.geomgroup[2]))
        self.skin_visible = tk.BooleanVar(value=bool(scene.options.skingroup[4]))
        self.markers_visible = tk.BooleanVar(value=False)
        self.collisions_visible = tk.BooleanVar(
            value=bool(scene.options.geomgroup[1])
        )
        self.annotation_hand = tk.StringVar(value="right")
        self.annotation_confidence = tk.StringVar(value="1.0")
        self.annotation_status = tk.StringVar()
        ttk.Label(
            settings,
            text=scene.label
            + (" | Upper body" if scene.upper_body_only else " | Full body"),
        ).pack(anchor="w", padx=15, pady=(5, 2))
        self.slider = ttk.Scale(
            settings,
            from_=0,
            to=len(self.session.times) - 1,
            command=self._slider_seek,
        )
        self.slider.pack(fill="x", padx=15, pady=6)
        controls = ttk.LabelFrame(settings, text="Playback")
        controls.pack(fill="x", padx=10)
        for label, callback in (
            ("Restart", lambda: self.seek(0)),
            ("Previous", lambda: self.seek(self.index - 1)),
            ("Play / Pause", self.toggle),
            ("Next", lambda: self.seek(self.index + 1)),
        ):
            ttk.Button(controls, text=label, command=callback).pack(
                side="left", padx=2
            )
        ttk.Label(controls, text="Speed").pack(side="left", padx=(15, 3))
        speed = ttk.Combobox(
            controls,
            textvariable=self.speed,
            values=("0.25", "0.5", "1.0", "2.0"),
            width=5,
            state="readonly",
        )
        speed.pack(side="left")
        speed.bind("<<ComboboxSelected>>", lambda _: self._anchor())
        ttk.Checkbutton(controls, text="Loop", variable=self.loop).pack(
            side="left", padx=5
        )
        ttk.Button(controls, text="Focus head", command=self.focus_head).pack(
            side="left", padx=3
        )
        ttk.Button(
            controls, text="Reset view", command=self.viewport.reset_camera
        ).pack(side="left", padx=3)
        ttk.Button(controls, text="Front view", command=self.front_view).pack(
            side="left", padx=3
        )
        ttk.Button(controls, text="Glasses fit…", command=self.mount_editor).pack(
            side="left", padx=3
        )
        debug = ttk.LabelFrame(settings, text="Display")
        debug.pack(fill="x", padx=12, pady=5)
        for label, variable in (
            ("Camera axes (RGB = X/Y/Z)", self.axis_visible),
            ("IMU frame (top bar)", self.imu_frame_visible),
            (scene.skeleton_label, self.skeleton_visible),
            ("Avatar skin", self.skin_visible),
            ("Raw markers", self.markers_visible),
            ("Collision proxies", self.collisions_visible),
        ):
            ttk.Checkbutton(
                debug, text=label, variable=variable, command=self.refresh
            ).pack(side="left", padx=5)
        ttk.Checkbutton(
            debug,
            text="IMU orientation",
            variable=self.imu_orientation,
            command=self.refresh,
            state="normal" if scene.imu_sampled is not None else "disabled",
        ).pack(side="left", padx=5)
        annotations = ttk.Frame(settings)
        annotations.pack(fill="x", padx=12, pady=(0, 4))
        ttk.Label(annotations, text="Video hand semantics:").pack(
            side="left", padx=(0, 4)
        )
        hand = ttk.Combobox(
            annotations,
            textvariable=self.annotation_hand,
            values=("right", "left"),
            width=6,
            state="readonly",
        )
        hand.pack(side="left", padx=2)
        hand.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        ttk.Button(
            annotations, text="[ Start", command=lambda: self.mark_boundary("start")
        ).pack(side="left", padx=(8, 2))
        ttk.Button(
            annotations, text="] End", command=lambda: self.mark_boundary("end")
        ).pack(side="left", padx=2)
        for semantic, shortcut in zip(
            HAND_SEMANTICS, ("P", "O", "G", "E", "U"), strict=True
        ):
            ttk.Button(
                annotations,
                text=f"{semantic.title()} ({shortcut})",
                command=lambda value=semantic: self.annotate_hand(value),
            ).pack(side="left", padx=2)
        ttk.Label(annotations, text="Confidence").pack(side="left", padx=(8, 2))
        ttk.Combobox(
            annotations,
            textvariable=self.annotation_confidence,
            values=("1.0", "0.75", "0.5"),
            width=5,
            state="readonly",
        ).pack(side="left", padx=2)
        ttk.Button(
            annotations, text="Clear range", command=self.clear_hand_annotation
        ).pack(side="left", padx=(8, 2))
        ttk.Button(
            annotations, text="Reset selection", command=self.reset_selection
        ).pack(side="left", padx=2)
        ttk.Label(settings, textvariable=self.annotation_status).pack(
            anchor="w", padx=15, pady=(0, 3)
        )
        self.status = ttk.Label(settings)
        self.status.pack(anchor="w", padx=15, pady=3)
        if scene.marker_legend:
            ttk.Label(settings, text=scene.marker_legend).pack(anchor="w", padx=15)
        ttk.Label(
            settings,
            text="Clock agreement unverified. Nose position is geometric; IMU heading is registered to OptiTrack. IMU origin is a nominal camera-relative reference.",
        ).pack(anchor="w", padx=15)
        ttk.Label(
            settings,
            text="MuJoCo: left-drag orbit, right-drag pan, middle-drag/wheel zoom. Shift: horizontal axis. Space: play/pause. Left/Right: step. Home: restart. Hand labels: [ start, ] end, P/O/G/E/U apply.",
        ).pack(anchor="w", padx=15, pady=(2, 8))
        self.root.bind("<space>", lambda _: self.toggle())
        self.root.bind("<Left>", lambda _: self.seek(self.index - 1))
        self.root.bind("<Right>", lambda _: self.seek(self.index + 1))
        self.root.bind("<Home>", lambda _: self.seek(0))
        self.root.bind("<KeyPress-bracketleft>", lambda _: self.mark_boundary("start"))
        self.root.bind("<KeyPress-bracketright>", lambda _: self.mark_boundary("end"))
        for key, semantic in (
            ("p", "pinch"),
            ("o", "open"),
            ("g", "grasp"),
            ("e", "release"),
            ("u", "uncertain"),
        ):
            self.root.bind(
                f"<KeyPress-{key}>",
                lambda _, value=semantic: self.annotate_hand(value),
            )
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.update_idletasks()
        self.refresh()
        self.root.after(16, self._tick)

    def _anchor(self):
        self.anchor_time = self.current_time
        self.anchor_wall = time.monotonic()

    def toggle(self):
        if not self.playing and self.current_time >= self.session.times[-1]:
            self.index = 0
            self.motion_index = int(self.scene.aligned_motion_indices[0])
            self.current_time = float(self.session.times[0])
        self.playing = not self.playing
        self._anchor()
        self.refresh()

    def seek(self, index):
        self.playing = False
        self.index = int(np.clip(index, 0, len(self.session.times) - 1))
        self.motion_index = int(self.scene.aligned_motion_indices[self.index])
        self.current_time = float(self.session.times[self.index])
        self._anchor()
        self.refresh()

    def _slider_seek(self, value):
        if not self.seeking:
            self.seek(round(float(value)))

    def _tick(self):
        if self.closed:
            return
        previous_video = self.index
        previous_motion = self.motion_index
        if self.playing:
            target = self.anchor_time + (
                time.monotonic() - self.anchor_wall
            ) * float(self.speed.get())
            if target > self.session.times[-1]:
                if self.loop.get():
                    self.index = 0
                    self.motion_index = int(self.scene.aligned_motion_indices[0])
                    self.current_time = float(self.session.times[0])
                    self._anchor()
                else:
                    self.index = len(self.session.times) - 1
                    self.motion_index = len(self.scene.motion_times) - 1
                    self.current_time = float(self.session.times[-1])
                    self.playing = False
            else:
                self.current_time = float(target)
                self.index = timeline_index(self.session.times, target)
                self.motion_index = timeline_index(
                    self.scene.motion_times, target
                )
            video_changed = self.index != previous_video
            motion_changed = self.motion_index != previous_motion
            if video_changed or motion_changed or not self.playing:
                self.refresh(
                    draw_mujoco=(video_changed or motion_changed),
                    draw_video=video_changed,
                )
        self.root.after(1, self._tick)

    def refresh(self, *, draw_mujoco=True, draw_video=True):
        self.scene.options.sitegroup[5] = int(self.axis_visible.get())
        self.scene.options.sitegroup[4] = int(self.imu_frame_visible.get())
        self.scene.use_imu = self.imu_orientation.get()
        self.scene.options.geomgroup[2] = int(self.skeleton_visible.get())
        self.scene.options.geomgroup[3] = int(self.markers_visible.get())
        self.scene.set_collision_visibility(self.collisions_visible.get())
        self.scene.options.skingroup[4] = int(self.skin_visible.get())
        self.scene.set_frame(self.index, motion_frame=self.motion_index)
        if draw_video:
            video = read_video_frame(self.capture, self.index, self.video_state)
            self.viewport.set_video_frame(video)
        self.viewport.set_semantic_text(self._semantic_overlay_text())
        if draw_mujoco:
            self.viewport.draw_mujoco()
        if draw_video:
            self.viewport.draw_video()
        self.seeking = True
        self.slider.set(self.index)
        self.seeking = False
        row = self.session.mapping[self.index]
        imu_status = (
            " | IMU orientation" if self.scene.use_imu else " | OptiTrack orientation"
        )
        if self.scene.use_imu:
            imu_status += f"; head/IMU residual {self.scene.imu_registration['per_frame_residual_degrees'][self.index]:.2f}°"
        motion_source = int(self.scene.motion_source_frames[self.motion_index])
        self.status.configure(
            text=(
                f"{'Playing' if self.playing else 'Paused'} | "
                f"t={self.current_time:.3f}s | "
                f"MuJoCo {self.motion_index+1}/{len(self.scene.motion_times)} "
                f"(Motive source {motion_source}, "
                f"{self.scene.motion_frame_rate_hz:.1f} Hz) | "
                f"Neon {self.index+1}/{len(self.session.times)} "
                f"(source {row['neon_source_frame']}, "
                f"{1.0/np.median(np.diff(self.session.times)):.1f} Hz) | "
                f"paired Motive - Neon {float(row['mocap_delta_ms']):+.3f}ms"
            )
            + imu_status
        )
        self._refresh_annotation_status()

    def _semantic_overlay_text(self):
        labels = {}
        for hand in ("left", "right"):
            annotation = self.hand_semantics.at_frame(hand, self.index)
            labels[hand] = (
                "unlabeled"
                if annotation is None
                else str(annotation["semantic"])
            )
        return f"Left: {labels['left']}   |   Right: {labels['right']}"

    def _annotation_bounds(self):
        if self.selection_start is None and self.selection_end is None:
            return self.index, self.index
        start = self.index if self.selection_start is None else self.selection_start
        end = self.index if self.selection_end is None else self.selection_end
        return tuple(sorted((start, end)))

    def _refresh_annotation_status(self):
        hand = self.annotation_hand.get()
        current = self.hand_semantics.at_frame(hand, self.index)
        current_text = "unlabeled"
        if current is not None:
            current_text = (
                f"{current['semantic']} "
                f"[{int(current['start_aligned_frame'])}–"
                f"{int(current['end_aligned_frame'])}]"
            )
        if self.selection_start is None and self.selection_end is None:
            selection = f"current frame {self.index}"
        else:
            start, end = self._annotation_bounds()
            selection = f"selected {start}–{end} inclusive"
        notice = f" | {self.annotation_notice}" if self.annotation_notice else ""
        self.annotation_status.set(
            f"{hand} hand: {current_text} | {selection} | saves to "
            f"{self.hand_semantics.path}{notice}"
        )

    def mark_boundary(self, boundary):
        self.playing = False
        if boundary == "start":
            self.selection_start = self.index
        elif boundary == "end":
            self.selection_end = self.index
        else:
            raise ValueError(f"Unknown selection boundary: {boundary}")
        self.annotation_notice = f"set {boundary} at aligned frame {self.index}"
        self.refresh()

    def reset_selection(self):
        self.selection_start = None
        self.selection_end = None
        self.annotation_notice = "selection reset"
        self.refresh()

    def annotate_hand(self, semantic):
        self.playing = False
        try:
            start, end = self._annotation_bounds()
            hand = self.annotation_hand.get()
            self.hand_semantics.set_interval(
                hand,
                semantic,
                start,
                end,
                confidence=float(self.annotation_confidence.get()),
            )
            self.selection_start = None
            self.selection_end = None
            self.annotation_notice = (
                f"saved {hand} {semantic} for aligned frames {start}–{end}"
            )
        except (OSError, ValueError, tk.TclError) as exc:
            self.annotation_notice = f"NOT SAVED: {exc}"
        self.refresh()

    def clear_hand_annotation(self):
        self.playing = False
        try:
            start, end = self._annotation_bounds()
            hand = self.annotation_hand.get()
            self.hand_semantics.clear_interval(hand, start, end)
            self.selection_start = None
            self.selection_end = None
            self.annotation_notice = (
                f"cleared {hand} labels from aligned frames {start}–{end}"
            )
        except (OSError, ValueError, tk.TclError) as exc:
            self.annotation_notice = f"NOT CLEARED: {exc}"
        self.refresh()

    def focus_head(self):
        self.scene.focus_head()
        self.refresh()

    def front_view(self):
        self.scene.face_avatar()
        self.refresh()

    def mount_editor(self):
        self.playing = False
        window = tk.Toplevel(self.root)
        window.title("Provisional glasses mount")
        ttk.Label(
            window,
            text="Translation in head bind axes: X left, Y backward, Z up.\nRotation in CAD local axes. Inspect from several angles.",
        ).grid(row=0, column=0, columnspan=3, padx=12, pady=8)
        variables = []
        values = [
            v * 1000 for v in self.scene.mount.get("translation_m", [0, 0, 0])
        ] + self.scene.mount.get("rotation_deg_xyz", [0, 0, 0])
        for index, (label, value) in enumerate(
            zip(
                ("X mm", "Y mm", "Z mm", "RX degrees", "RY degrees", "RZ degrees"),
                values,
                strict=True,
            )
        ):
            variable = tk.DoubleVar(value=value)
            variables.append(variable)
            ttk.Label(window, text=label).grid(row=index + 1, column=0, padx=8, pady=3)
            ttk.Spinbox(
                window, from_=-180, to=180, increment=1, textvariable=variable, width=12
            ).grid(row=index + 1, column=1, padx=8)
        status = ttk.Label(window)

        def apply(save=False):
            try:
                settings = {
                    "translation_m": [v.get() / 1000 for v in variables[:3]],
                    "rotation_deg_xyz": [v.get() for v in variables[3:]],
                    "purpose": "visual nose-bridge fit; not calibrated camera-head extrinsics",
                    "avatar": self.scene.label,
                }
                self.scene.set_mount(settings)
                self.refresh()
                if save:
                    path = self.session.directory / "neon_mount.json"
                    path.write_text(json.dumps(settings, indent=2) + "\n")
                    status.configure(text=f"Saved {path.name}; reload with --mount")
            except (ValueError, tk.TclError) as exc:
                status.configure(text=str(exc))

        ttk.Button(window, text="Apply", command=apply).grid(row=7, column=0, pady=8)
        ttk.Button(window, text="Apply and save", command=lambda: apply(True)).grid(
            row=7, column=1
        )
        status.grid(row=8, column=0, columnspan=3, padx=8, pady=5)

    def close(self):
        if not self.closed:
            self.closed = True
            self.capture.release()
            self.viewport.close()
            self.root.destroy()

    def run(self):
        try:
            self.root.mainloop()
        finally:
            self.close()
