"""Synchronized replay of arbitrary paired recordings, without demo object geometry."""
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import cv2
import mujoco
import numpy as np

from common.camera.calibration import load_recording_camera_calibration
from common.camera.projection import RectifiedView
from postprocessing.player.scene import Player, Scene, CAMERA_LABELS
from postprocessing.player.player_settings import PlayerSettings
from postprocessing.rendering.gaze import GazeOverlay
from postprocessing.rendering.camera import CameraMatchedRenderer
from postprocessing.rendering.recording_scene import observer_camera
from postprocessing.rendering.fingertip_overlay import add_fingertip_standoff, load_fingertip_standoff


class RecordingScene:
    def __init__(self, result, camera_pose=None):
        self.result = Path(result)
        self.report = json.loads((self.result / 'report.json').read_text())
        self.z = np.load(self.result / 'poses.npz')
        self.camera_modes = self.report['available_camera_modes']
        if camera_pose is None:
            camera_pose = 'kalman' if 'kalman' in self.camera_modes else self.report.get('default_camera_pose', 'mocap')
        if camera_pose not in self.camera_modes:
            self.z.close()
            raise ValueError(f'Camera mode {camera_pose} is not available in this recording')
        self.background = self.report.get('background', 'none')
        factory = load_recording_camera_calibration(Path(self.report['recording']))
        self.view = RectifiedView(factory)
        self.gaze = GazeOverlay(self.result, self.report['recording'], self.z['timestamp_ns'], factory)
        self.renderer = CameraMatchedRenderer(self.view.matrix, self.view.size,
            marker_glasses=True, body_mesh=self.report.get('body_mesh'), background=self.background,
            scene_path=self.report.get('scene_asset'))
        mesh = self.renderer.body_mesh
        if mesh is not None and (not np.array_equal(mesh.timestamps, self.z['timestamp_ns'])
                or not np.array_equal(mesh.source_frames, self.z['source_video_frames'])):
            self.renderer.close()
            self.z.close()
            raise ValueError('Body and camera timelines differ')
        self.model, self.data = self.renderer.model, self.renderer.data
        mujoco.mj_forward(self.model, self.data)
        from postprocessing.rendering.target_transfers import transfer_tracks
        self.transfer_tracks = transfer_tracks(self.report.get('scene_asset'), self.report['recording'],
                                               self.model, self.data, self.z)
        from common.scene.folding_sheet import folding_tracks
        self.folding_tracks = folding_tracks(self.report.get('scene_asset'), self.report['recording'], self.model, self.z, self.report['video'])
        self.transfer_visuals = {}
        for body_id in self.transfer_tracks:
            geoms = np.flatnonzero(self.model.geom_bodyid == body_id)
            self.transfer_visuals[body_id] = (geoms, self.model.geom_rgba[geoms, 3].copy())
        self.camera = observer_camera(self.model, self.data, self.z, mesh, self.background)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3] = 1
        self.options.skingroup[4] = 1
        self.frame, self.mode = 0, CAMERA_LABELS[camera_pose]
        self.smooth = self.contact_physics = self.known_layout = self.visual_cube_tracking = False
        self.show_raw, self.show_skeleton, self.show_hand_skeleton = True, False, True
        self.fingertip_standoff = load_fingertip_standoff(self.report.get('body_mesh'), mesh)
        self.show_fingertip_standoff = False
        self.label = 'Recording | ' + self.mode

    def pose_keys(self):
        prefix = {'imu': 'world', 'mocap mount': 'mocap', 'Kalman fusion': 'kalman'}[self.mode]
        return prefix + '_camera', None

    glasses_pose = Scene.glasses_pose

    def set_frame(self, index):
        self.frame = index
        for body_id, positions in self.transfer_tracks.items():
            geoms, alpha = self.transfer_visuals[body_id]
            visible = np.isfinite(positions[index]).all()
            self.model.geom_rgba[geoms, 3] = alpha if visible else 0
            if visible:
                self.model.body_pos[body_id] = positions[index]
        for body_id, (positions, rotations) in self.folding_tracks.items():
            self.model.body_pos[body_id] = positions[index]
            self.model.body_quat[body_id] = rotations[index]
        if self.transfer_tracks or self.folding_tracks:
            mujoco.mj_forward(self.model, self.data)
        self.renderer.set_body_frame(index)
        self.renderer.set_marker_glasses(self.glasses_pose(index))
        pose = self.z[self.pose_keys()[0]][index]
        self.sim = np.zeros((480, 640, 3), np.uint8)
        if np.isfinite(pose).all():
            rgb, _ = self.renderer.render(pose, segmentation=False)
            pixels = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if self.show_hand_skeleton:
                from postprocessing.rendering.skeleton import draw_hand_skeleton
                pixels = draw_hand_skeleton(pixels, self.renderer.body_mesh, index, self.renderer.renderer.scene, legend=False)
            self.sim = self.view.raw_image(pixels, source_matrix=self.renderer.pixel_matrix)
            self.gaze.paint(self.sim, index)

    def add_overlay(self, scene):
        if self.background == 'table':
            from postprocessing.rendering.table_scene import add_table_frame
            add_table_frame(scene, self.model, self.data)
        if self.show_skeleton and self.renderer.body_mesh is not None:
            from postprocessing.rendering.skeleton import add_upper_body_skeleton
            add_upper_body_skeleton(scene, self.renderer.body_mesh.joints[self.frame])
        if self.show_fingertip_standoff and self.fingertip_standoff is not None:
            skin, centers = self.fingertip_standoff
            add_fingertip_standoff(scene, skin[self.frame], centers[self.frame])
        if self.show_raw:
            for point in self.z['raw_markers'][self.frame]:
                if np.isfinite(point).all() and scene.ngeom < scene.maxgeom:
                    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.full(3, .006), point, np.eye(3).ravel(), np.array([1., .7, .1, 1.]))
                    scene.ngeom += 1


class RecordingPlayer(Player):
    scene_class = RecordingScene

    def build_view_controls(self, controls):
        PlayerSettings.build_view_controls(self, controls)
        ttk.Button(controls, text='Focus glasses', command=self.focus_glasses).pack(side='left', padx=3)
        if self.scene.background == 'table':
            ttk.Button(controls, text='Focus table', command=self.focus_table).pack(side='left', padx=3)

    def build_display_controls(self, parent):
        controls = ttk.Frame(parent)
        controls.pack(fill='x')
        self.raw = tk.BooleanVar(value=True)
        self.glasses = tk.BooleanVar(value=True)
        self.body = tk.BooleanVar(value=self.scene.renderer.body_mesh is not None)
        self.skeleton = tk.BooleanVar(value=False)
        self.hand_skeleton = tk.BooleanVar(value=True)
        self.fingertip_standoff = tk.BooleanVar(value=False)
        for label, variable in [('Raw markers', self.raw), ('Glasses mesh', self.glasses)]:
            ttk.Checkbutton(controls, text=label, variable=variable, command=self.refresh).pack(side='left')
        if self.scene.renderer.body_mesh is not None:
            for label, variable in [('SMPL-X upper body', self.body), ('Body skeleton', self.skeleton), ('Hand skeleton', self.hand_skeleton)]:
                ttk.Checkbutton(controls, text=label, variable=variable, command=self.refresh).pack(side='left')
            ttk.Button(controls, text='Focus left hand', command=self.focus_left_hand).pack(side='left', padx=3)
            ttk.Button(controls, text='Focus right hand', command=self.focus_right_hand).pack(side='left', padx=3)
        if self.scene.fingertip_standoff is not None:
            ttk.Checkbutton(controls, text='Fingertip standoff', variable=self.fingertip_standoff, command=self.refresh).pack(side='left')
        controls = ttk.Frame(parent)
        controls.pack(fill='x')
        self.add_gaze_control(controls)
        self.overlay = tk.BooleanVar(value=False)
        ttk.Checkbutton(controls, text='Real/sim overlay', variable=self.overlay, command=self.refresh).pack(side='left')
        ttk.Label(controls, text='Camera').pack(side='left', padx=6)
        self.mode = tk.StringVar(value=self.scene.mode)
        modes = [CAMERA_LABELS[mode] for mode in self.scene.camera_modes]
        box = ttk.Combobox(controls, textvariable=self.mode, values=modes, state='readonly')
        box.pack(side='left')
        box.bind('<<ComboboxSelected>>', lambda _: self.refresh())

    def refresh(self):
        scene = self.scene
        scene.show_raw, scene.mode = self.raw.get(), self.mode.get()
        scene.show_skeleton, scene.show_hand_skeleton = self.skeleton.get(), self.hand_skeleton.get()
        scene.show_fingertip_standoff = self.fingertip_standoff.get()
        scene.options.geomgroup[3], scene.options.skingroup[4] = int(self.glasses.get()), int(self.body.get())
        scene.gaze.enabled = self.gaze_visible.get()
        scene.set_frame(self.index)
        image = cv2.resize(self.read_video(int(scene.z['source_video_frames'][self.index])), (640, 480))
        scene.gaze.paint(image, self.index)
        self.video_window.set_frame(image)
        self.sim_window.set_frame(cv2.addWeighted(image, .5, scene.sim, .5, 0) if self.overlay.get() else scene.sim)
        source = int(scene.z['mocap_pose_source_code'][self.index])
        pose_source = {0: 'Missing', 1: 'Estimated from one marker and head motion', 2: 'Estimated from two markers and head motion',
                       3: 'Tracked mount', 4: 'Estimated from head motion'}[source]
        body = scene.report.get('body_fit_summary', {})
        rows = [f"Playback: {'Playing' if self.playing else 'Paused'} | {self.times[self.index]:.1f} / {self.times[-1]:.1f} s | Frame {self.index + 1} of {len(self.times)}",
                f'Camera: {scene.mode} | {pose_source}',
                'Body and hands: ' + ('Fitted estimates on the recorded timeline' if scene.renderer.body_mesh is not None else 'No body fit saved'),
                'Scene: ' + ('Measured static table' if scene.background == 'table' else 'Recording world frame'),
                'Objects: ' + scene.report.get('object_description', 'Visible in the original video; no object motion model saved')]
        if body.get('marker_error'):
            rows.append(f"Hand marker residual: {body['marker_error'].get('median_mm', float('nan')):.1f} mm median (fit residual)")
        self.update_status('\n'.join(rows))
        self.root.title('Recording | ' + scene.mode)
        self.mujoco_window.draw()


def play(result, index=0, camera_pose=None):
    player = RecordingPlayer(result, index, camera_pose)
    player.run()
