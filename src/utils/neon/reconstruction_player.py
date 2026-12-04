"""Test-scene controls on the same Player settings as OptiTrack/Neon playback."""
from __future__ import annotations

import tkinter as tk
import numpy as np
from tkinter import ttk

from utils.recording.player_settings import PlayerSettings


class NeonReconstructionPlayer(PlayerSettings):
    view_columns = 3
    def __init__(self, scene):
        super().__init__(scene, scene.report['video_file'], scene.times,
                         title='Table test scene + Neon', description=scene.label,
                         index=scene.frame)

    def build_extra_windows(self,width,height):
        import glfw
        from utils.recording.viewport import VideoWindow
        from utils.neon.real2sim.live_camera import LiveNeonCameraView
        self.simulation_camera=None
        self.simulation_window=VideoWindow(self._key,self.mujoco_window.window,width,height)
        self.extra_windows.append(self.simulation_window)
        glfw.set_window_title(self.simulation_window.window,'Neon | Simulated camera')
        glfw.set_window_pos(self.simulation_window.window,2*width+60,35)
        self.simulation_camera=LiveNeonCameraView(self.scene,size=(960,720))
        self._syncing_camera_windows=False
        glfw.set_window_size_callback(self.video_window.window,self._resize_camera_windows)
        glfw.set_window_size_callback(self.simulation_window.window,self._resize_camera_windows)

    def _resize_camera_windows(self,window,width,height):
        import glfw
        if self._syncing_camera_windows or width<1 or height<1:return
        self._syncing_camera_windows=True
        try:
            for pane in (self.video_window,self.simulation_window):
                if glfw.get_window_size(pane.window)!=(width,height):glfw.set_window_size(pane.window,width,height)
            x,y=glfw.get_window_pos(self.video_window.window)
            glfw.set_window_pos(self.simulation_window.window,x+width+20,y)
        finally:self._syncing_camera_windows=False

    def close_extra_resources(self):
        if getattr(self,'simulation_camera',None) is not None:self.simulation_camera.close()

    def build_view_controls(self, controls):
        ttk.Button(controls, text='Focus glasses', command=self.focus_glasses).pack(side='left', padx=3)
        ttk.Button(controls, text='Focus table', command=self.focus_table).pack(side='left', padx=3)
        super().build_view_controls(controls)

    def build_display_controls(self, controls):
        basic = ttk.Frame(controls)
        basic.pack(fill='x')
        avatar_controls = ttk.Frame(controls)
        avatar_controls.pack(fill='x')
        self.table_frame = tk.BooleanVar(value=self.scene.show_table_frame)
        self.cube_frames = tk.BooleanVar(value=self.scene.show_cube_frames)
        self.imu_frame = tk.BooleanVar(value=self.scene.show_imu_frame)
        self.trajectory = tk.BooleanVar(value=self.scene.show_trajectory)
        self.detections = tk.BooleanVar(value=self.scene.show_detections)
        self.hold_cubes = tk.BooleanVar(value=self.scene.cube_gap_mode == 'hold')
        self.overlap = tk.BooleanVar(value=False)
        for label, variable in (
            ('Table frame', self.table_frame), ('Cube axes', self.cube_frames),
            ('IMU frame', self.imu_frame), ('Trajectory', self.trajectory),
            ('Tag detections', self.detections), ('Hold missing cubes', self.hold_cubes),
            ('Real/sim overlay', self.overlap),
        ):
            ttk.Checkbutton(basic, text=label, variable=variable,
                            command=self.refresh).pack(side='left', padx=5)
        ttk.Label(basic, text='Orientation: Neon IMU (required)').pack(side='left', padx=5)
        if self.scene.avatar is not None:
            ttk.Label(self.root,text='Head-front follows Neon forward. Raw XYZ stays unchanged; corrected head meanings show the original source label in brackets.').pack(anchor='w',padx=15)
            self.root.minsize(940,320)
            self.mount_mode=tk.StringVar(value=self.scene.glasses_mount)
            ttk.Label(avatar_controls,text='Camera transform' if hasattr(self.scene,'mount_modes') else 'Glasses mount').pack(side='left',padx=5)
            selection=ttk.Combobox(avatar_controls,textvariable=self.mount_mode,
                                   values=getattr(self.scene,'mount_modes',('legacy','calibrated')),state='readonly',width=11)
            selection.pack(side='left',padx=3)
            selection.bind('<<ComboboxSelected>>',self.change_mount)
            self.mount_notice=tk.StringVar(value=self.mount_summary())
            self.avatar_skin = tk.BooleanVar(value=bool(self.scene.options.skingroup[4]))
            self.avatar_skeleton = tk.BooleanVar(value=bool(self.scene.options.geomgroup[2]))
            self.transparent_skin = tk.BooleanVar(value=True)
            self.raw_markers = tk.BooleanVar(value=bool(self.scene.options.geomgroup[3]))
            for label, variable in (('SMPL-X skin', self.avatar_skin),
                                    ('SMPL-X skeleton', self.avatar_skeleton),
                                    ('Transparent skin', self.transparent_skin),
                                    ('Raw markers', self.raw_markers)):
                ttk.Checkbutton(avatar_controls, text=label, variable=variable,
                                command=self.refresh).pack(side='left', padx=5)

    def build_footer(self):
        ttk.Label(self.root, text='Cube-centre axes: X red, Y green, Z blue toward top tag. HELD = last valid pose. Glasses orientation: calibrated Neon IMU only.').pack(
            anchor='w', padx=15)
        if self.scene.avatar is not None:
            ttk.Label(self.root,textvariable=self.mount_notice,wraplength=1250).pack(anchor='w',padx=15)
            ttk.Label(self.root, text='Legacy: original hardcoded face anchor. Calibrated: accepted fixed initial residual. Both use native Neon IMU rotation; no later table-tag updates.').pack(
                anchor='w', padx=15)

    def mount_summary(self):
        calibration=self.scene.residual_mount
        if calibration is None:
            return 'Legacy available. Residual calibration unavailable: '+self.scene.mount_calibration_error
        distance=1000*float(np.linalg.norm(calibration.anchor_correction_m))
        if not calibration.accepted:
            return 'Residual calibration REJECTED: '+self.scene.mount_calibration_error+'. Legacy remains available.'
        return f'Initial fixed residual: {distance:.1f} mm, {calibration.rotation_correction_deg:.1f} deg; live rotation always comes from Neon IMU.'

    def change_mount(self,event=None):
        try:
            self.scene.set_glasses_mount(self.mount_mode.get())
        except ValueError as error:
            self.mount_mode.set(self.scene.glasses_mount)
            self.mount_notice.set(str(error)+'. Legacy remains available.')
            return
        import glfw
        glfw.set_window_title(self.mujoco_window.window,'MuJoCo | '+self.scene.label)
        self.mount_notice.set(self.mount_summary())
        self.refresh()

    def refresh(self):
        scene = self.scene
        scene.show_table_frame = self.table_frame.get()
        scene.show_cube_frames = self.cube_frames.get()
        scene.show_imu_frame = self.imu_frame.get()
        scene.show_trajectory = self.trajectory.get()
        scene.show_detections = self.detections.get()
        scene.set_cube_gap_mode('hold' if self.hold_cubes.get() else 'hide')
        if scene.avatar is not None:
            scene.options.skingroup[4] = int(self.avatar_skin.get())
            scene.options.geomgroup[2] = int(self.avatar_skeleton.get())
            scene.options.geomgroup[3] = int(self.raw_markers.get())
            scene.model.skin_rgba[scene.model.skin('paired_smplx_skin').id,3] = (
                .4 if self.transparent_skin.get() else 1.)
        scene.set_frame(self.index)
        video = self.read_video(scene.source_frames[self.index])
        real=scene.annotate_video(video,(960,720),hud_outside=True)
        simulated=self.simulation_camera.render()
        import cv2
        if self.overlap.get():simulated=cv2.addWeighted(cv2.resize(video,(simulated.shape[1],simulated.shape[0])),.5,simulated,.5,0)
        header=real.shape[0]-simulated.shape[0]
        if header<0 or simulated.shape[1]!=real.shape[1]:raise ValueError('Real/sim camera canvases do not match')
        simulated=np.pad(simulated,((header,0),(0,0),(0,0)),constant_values=0)
        cv2.putText(simulated,f'{"REAL/SIM OVERLAY 50%" if self.overlap.get() else "SIMULATED NEON"} | frame {self.index} | source {scene.source_frames[self.index]} | {scene.times[self.index]:.3f}s',
                    (10,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(240,240,240),1,cv2.LINE_AA)
        cv2.putText(simulated,'Same image size, field of view, lens distortion and frame as real video',
                    (10,44),cv2.FONT_HERSHEY_SIMPLEX,.43,(240,240,240),1,cv2.LINE_AA)
        self.camera_panel_size=(real.shape[1],real.shape[0])
        self.video_window.set_frame(real)
        self.simulation_window.set_frame(simulated)
        self.update_status(('Playing' if self.playing else 'Paused') + ' | ' + scene.status())

    def focus_glasses(self):
        if self.scene.position_observed:
            self.scene.camera.lookat[:] = self.scene.positions[self.index]
        else:
            self.scene.camera.lookat[:] = self.scene.initial_position
        self.scene.camera.distance = .45

    def focus_table(self):
        table = self.scene.model.geom('table_top').id
        self.scene.camera.lookat[:] = self.scene.data.geom_xpos[table]
        self.scene.camera.distance = 1.4
