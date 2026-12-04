"""OptiTrack/Neon display controls using the shared Player settings."""
from __future__ import annotations

import json
import tkinter as tk
from tkinter import ttk

from utils.recording.player_settings import PlayerSettings


class RecordingPlayer(PlayerSettings):
    def __init__(self, scene):
        self.session = scene.session
        super().__init__(
            scene, self.session.directory / "front_camera_aligned.mp4", self.session.times,
            title="OptiTrack + Neon",
            description=scene.label + (" | Upper body" if scene.upper_body_only else " | Full body"))

    def build_view_controls(self, controls):
        ttk.Button(controls, text="Focus head", command=self.focus_head).pack(side="left", padx=3)
        super().build_view_controls(controls)
        ttk.Button(controls, text="Glasses fit", command=self.mount_editor).pack(side="left", padx=3)

    def build_display_controls(self, debug):
        scene = self.scene
        self.axis_visible = tk.BooleanVar(value=True)
        self.imu_frame_visible = tk.BooleanVar(value=True)
        self.skeleton_visible = tk.BooleanVar(value=bool(scene.options.geomgroup[2]))
        self.skin_visible = tk.BooleanVar(value=bool(scene.options.skingroup[4]))
        self.markers_visible = tk.BooleanVar(value=False)
        for label, variable in (
            ("Camera axes (RGB = X/Y/Z)", self.axis_visible),
            ("IMU frame (top bar)", self.imu_frame_visible),
            (self.scene.skeleton_label, self.skeleton_visible),
            ("Avatar skin", self.skin_visible),
            ("Raw markers", self.markers_visible),
        ):
            ttk.Checkbutton(
                debug, text=label, variable=variable, command=self.refresh
            ).pack(side="left", padx=5)
        ttk.Label(debug, text='Orientation: Neon IMU (required)').pack(side='left', padx=5)

    def build_footer(self):
        if self.scene.marker_legend:
            ttk.Label(self.root, text=self.scene.marker_legend).pack(anchor="w", padx=15)
        ttk.Label(
            self.root,
            text="Clock agreement unverified. Nose position is geometric; IMU heading is registered to OptiTrack. IMU origin is a nominal camera-relative reference.",
        ).pack(anchor="w", padx=15)

    def refresh(self):
        self.scene.options.sitegroup[5] = int(self.axis_visible.get())
        self.scene.options.sitegroup[4] = int(self.imu_frame_visible.get())
        self.scene.options.geomgroup[2] = int(self.skeleton_visible.get())
        self.scene.options.geomgroup[3] = int(self.markers_visible.get())
        self.scene.options.skingroup[4] = int(self.skin_visible.get())
        self.scene.set_frame(self.index)
        video = self.read_video(self.index)
        self.video_window.set_frame(video)
        row = self.session.mapping[self.index]
        imu_status = f" | Neon IMU orientation; head/IMU residual {self.scene.imu_registration['per_frame_residual_degrees'][self.index]:.2f}°"
        self.update_status(
            f"{'Playing' if self.playing else 'Paused'} | {self.index+1}/{len(self.session.times)} | {self.session.times[self.index]:.3f}s | source Neon {row['neon_source_frame']}, Motive {row['mocap_source_frame']} | Motive - Neon {float(row['mocap_delta_ms']):+.3f}ms"
            + imu_status
        )

    def focus_head(self):
        self.scene.focus_head()

    def mount_editor(self):
        self.playing = False
        window = tk.Toplevel(self.root)
        window.title("Provisional glasses mount")
        ttk.Label(
            window,
            text="Translation in head bind axes: X left, Y backward, Z up.\nOrientation always follows the Neon IMU and fixed camera/IMU geometry.",
        ).grid(row=0, column=0, columnspan=3, padx=12, pady=8)
        variables = []
        values = [
            v * 1000 for v in self.scene.mount.get("translation_m", [0, 0, 0])
        ]
        for index, (label, value) in enumerate(
            zip(
                ("X mm", "Y mm", "Z mm"),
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
                    "rotation_deg_xyz": [0, 0, 0],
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

        ttk.Button(window, text="Apply", command=apply).grid(row=4, column=0, pady=8)
        ttk.Button(window, text="Apply and save", command=lambda: apply(True)).grid(
            row=4, column=1
        )
        status.grid(row=5, column=0, columnspan=3, padx=8, pady=5)
