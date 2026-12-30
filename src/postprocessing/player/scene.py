"""Three synchronized views with compact controls in a windowed desktop player."""
from pathlib import Path
import json, tkinter as tk
from tkinter import ttk
import numpy as np,cv2,mujoco
from postprocessing.player.player_settings import PlayerSettings
from postprocessing.player.vision import attach_profile, vision_status
from postprocessing.player.embedded_viewport import ImageViewport, ObserverViewport
from common.camera.calibration import load_recording_camera_calibration
from common.camera.projection import RectifiedView
from postprocessing.rendering.gaze import GazeOverlay
from postprocessing.rendering.camera import CameraMatchedRenderer
from postprocessing.rendering.table_scene import inspection_camera,add_table_frame

class Scene:
    def __init__(self,result,camera_pose=None,vision_profile=None):
        self.result=Path(result);self.report=json.loads((self.result/'report.json').read_text());self.z=np.load(self.result/'poses.npz');self.frame=0
        attach_profile(self, camera_pose, vision_profile)
        factory=load_recording_camera_calibration(Path(self.report['recording']))
        self.view=RectifiedView(factory)
        self.gaze = GazeOverlay(self.result, self.report['recording'], self.z['timestamp_ns'], factory)
        self.cubes = self.z['mocap_cube_tracking']
        self.renderer=CameraMatchedRenderer(self.view.matrix,self.view.size,marker_glasses=True,body_mesh=self.report.get('body_mesh'),target_layout=self.report.get('target_layout'));self.model=self.renderer.model;self.data=self.renderer.data
        if self.renderer.body_mesh is not None:
            if not np.array_equal(self.renderer.body_mesh.timestamps,self.z['timestamp_ns']) or not np.array_equal(self.renderer.body_mesh.source_frames,self.z['source_video_frames']):
                self.renderer.close()
                raise ValueError('SMPL-X and glasses do not use identical aligned source frames')
        self.renderer.set_cube_print_widths(self.report['cube_printed_widths_m'])
        mujoco.mj_forward(self.model,self.data);self.camera=inspection_camera(self.model,self.data);self.options=mujoco.MjvOption();self.options.geomgroup[3]=1;self.options.skingroup[4]=1;self.label='Cube placing | '+self.mode;self.show_raw=True;self.show_axes=True;self.show_skeleton=False
        self.show_hand_skeleton=True

    def camera_poses(self):
        return self.vision['camera']

    def glasses_pose(self, frame):
        return self.vision['glasses'][frame]

    def display_poses(self):
        return self.camera_poses(), self.cubes

    def set_frame(self,i):
        self.frame=i
        camera_poses,cube_poses=self.display_poses()
        self.renderer.set_body_frame(i)
        self.renderer.set_marker_glasses(self.glasses_pose(i))
        pose=camera_poses[i]
        if np.isfinite(pose).all():
            rgb,_=self.renderer.render(pose,cube_poses[i],hold=False,segmentation=False)
            from postprocessing.rendering.skeleton import draw_hand_skeleton
            pixels=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
            if self.show_hand_skeleton:
                pixels=draw_hand_skeleton(pixels,self.renderer.body_mesh,i,self.renderer.renderer.scene,legend=False)
            self.sim=self.view.raw_image(pixels,source_matrix=self.renderer.pixel_matrix)
            self.gaze.paint(self.sim, i)
        else:
            self.sim=np.zeros((480,640,3),np.uint8)
    def add_overlay(self,scene):
        add_table_frame(scene,self.model,self.data)
        if self.show_skeleton and self.renderer.body_mesh is not None and self.renderer.body_mesh.joints is not None:
            from postprocessing.rendering.skeleton import add_upper_body_skeleton
            add_upper_body_skeleton(scene,self.renderer.body_mesh.joints[self.frame])
        camera_poses,cube_poses=self.display_poses()
        for pose in [*cube_poses[self.frame],camera_poses[self.frame]]:
            if not np.isfinite(pose).all():continue
            for axis,colour in enumerate([[1.,0,0,1.],[0,1.,0,1.],[0,0,1.,1.]]):
                if scene.ngeom>=scene.maxgeom:break
                geom=scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_ARROW,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array(colour))
                mujoco.mjv_connector(geom,mujoco.mjtGeom.mjGEOM_ARROW,.002,pose[:3,3],pose[:3,3]+.045*pose[:3,axis]);scene.ngeom+=1
        if self.show_raw:
            for point in self.z['raw_markers'][self.frame]:
                if np.isfinite(point).all() and scene.ngeom<scene.maxgeom:
                    mujoco.mjv_initGeom(scene.geoms[scene.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,np.full(3,.006),point,np.eye(3).ravel(),np.array([1.,.7,.1,1.]));scene.ngeom+=1

class Player(PlayerSettings):
    view_columns=3
    scene_class = Scene
    def __init__(self,result,index=0,camera_pose=None,vision_profile=None):
        scene=self.scene_class(result,camera_pose,vision_profile);times=(scene.z['timestamp_ns']-scene.z['timestamp_ns'][0])/1e9
        initial_pose=scene.camera_poses()[int(np.clip(index,0,len(times)-1))]
        if np.isfinite(initial_pose).all():scene.camera.lookat[:]=(scene.camera.lookat+initial_pose[:3,3])/2
        description='Body, hands & calibrated glasses — synchronized recording review'
        super().__init__(scene,scene.report['video'],times,title='mocap_retarget',description=description,index=index)
        self.root.update_idletasks()
        width = self._startup_width
        views_height = round((width - 24) / 3 * .75) + 38
        height = min(round(self.root.winfo_screenheight() * .85),
                     views_height + self.controls_parent.winfo_reqheight())
        self.root.geometry(f'{width}x{height}+40+40')
    def build_windows(self):
        self.root.title('Cube placing | '+self.scene.mode)
        width = min(1440, round(self.root.winfo_screenwidth() * .82))
        height = min(round(self.root.winfo_screenheight() * .85), round(width / 4) + 380)
        self._startup_width = width
        self.root.geometry(f'{width}x{height}+40+40')
        self.root.minsize(min(1100, width), min(600, height))
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=0)
        self.views = ttk.Frame(self.root, style='App.TFrame')
        self.views.grid(row=0, column=0, sticky='nsew')
        self.views.rowconfigure(0, weight=1)
        self.controls_parent = ttk.Frame(self.root, style="App.TFrame", padding=(4, 0, 4, 4))
        self.controls_parent.grid(row=1, column=0, sticky='ew')
        panels = []
        sim_title='Simulated Neon camera'
        for column, title in enumerate(('MuJoCo observer', 'Neon | Front camera', sim_title)):
            self.views.columnconfigure(column, weight=1, uniform='views')
            panel = ttk.Frame(self.views)
            panel.grid(row=0, column=column, sticky='nsew', padx=5, pady=(8, 5))
            ttk.Label(panel, text=title, anchor='w', style='PanelTitle.TLabel').pack(fill='x')
            panels.append(panel)
        self.mujoco_window = ObserverViewport(panels[0], self.scene)
        self.video_window = ImageViewport(panels[1])
        self.sim_window = ImageViewport(panels[2])
        self.video_window.peers = [self.sim_window]
        self.sim_window.peers = [self.video_window]
        self.extra_windows.append(self.sim_window)

    def build_view_controls(self,controls):
        super().build_view_controls(controls)
        if self.scene.renderer.glasses_id is not None:
            ttk.Button(controls,text='Focus glasses',command=self.focus_glasses).pack(side='left',padx=3)
        ttk.Button(controls,text='Focus table',command=self.focus_table).pack(side='left',padx=3)
    def focus_glasses(self):
        pose = self.scene.glasses_pose(self.index)
        if pose is not None and np.isfinite(pose).all():
            self.scene.camera.lookat[:]=pose[:3,3];self.scene.camera.distance=.6
            self.mujoco_window.draw()
    def focus_right_hand(self):
        mesh=self.scene.renderer.body_mesh
        if mesh is None or mesh.joints is None:return
        self.scene.camera.lookat[:]=mesh.joints[self.index,21];self.scene.camera.distance=.35
        self.mujoco_window.draw()
    def focus_left_hand(self):
        mesh=self.scene.renderer.body_mesh
        if mesh is None or mesh.joints is None:return
        self.scene.camera.lookat[:]=mesh.joints[self.index,20];self.scene.camera.distance=.35
        self.mujoco_window.draw()
    def focus_table(self):
        camera=inspection_camera(self.scene.model,self.scene.data)
        self.scene.camera.lookat[:]=camera.lookat;self.scene.camera.distance=camera.distance
        self.mujoco_window.draw()
    def add_gaze_control(self, controls):
        gaze = self.scene.gaze
        self.gaze_visible = tk.BooleanVar(value=gaze.enabled)
        ttk.Checkbutton(controls, text='Eye focus', variable=self.gaze_visible, command=self.refresh,
                        state='normal' if gaze.samples['valid'].any() else 'disabled').pack(side='left', padx=3)

    def build_display_controls(self,controls):
        parent=controls;controls=ttk.Frame(parent);controls.pack(fill='x')
        self.raw=tk.BooleanVar(value=True);ttk.Checkbutton(controls,text='Raw markers',variable=self.raw,command=self.refresh).pack(side='left')
        available=self.scene.renderer.glasses_id is not None
        self.glasses=tk.BooleanVar(value=available);ttk.Checkbutton(controls,text='Glasses mesh',variable=self.glasses,command=self.refresh,state='normal' if available else 'disabled').pack(side='left')
        self.body=tk.BooleanVar(value=self.scene.renderer.body_mesh is not None)
        if self.scene.renderer.body_mesh is not None:
            ttk.Checkbutton(controls,text='SMPL-X upper body',variable=self.body,command=self.refresh).pack(side='left')
        self.skeleton=tk.BooleanVar(value=False)
        self.hand_skeleton=tk.BooleanVar(value=self.scene.show_hand_skeleton)
        if self.scene.renderer.body_mesh is not None and self.scene.renderer.body_mesh.joints is not None:
            ttk.Checkbutton(controls,text='SMPL-X skeleton',variable=self.skeleton,command=self.refresh).pack(side='left')
            ttk.Checkbutton(controls,text='Hand skeleton',variable=self.hand_skeleton,command=self.refresh).pack(side='left')
        controls=ttk.Frame(parent);controls.pack(fill='x')
        ttk.Label(controls,text='Object motion: processed',padding=(6,5)).pack(side='left')
        self.add_gaze_control(controls)
        self.overlay=tk.BooleanVar(value=False);ttk.Checkbutton(controls,text='Real/sim overlay',variable=self.overlay,command=self.refresh).pack(side='left')
        if self.scene.renderer.body_mesh is not None and self.scene.renderer.body_mesh.joints is not None:
            ttk.Button(controls,text='Focus left hand',command=self.focus_left_hand).pack(side='left',padx=(12,3))
            ttk.Button(controls,text='Focus right hand',command=self.focus_right_hand).pack(side='left',padx=3)
    def refresh(self):
        self.scene.show_raw = self.raw.get()
        self.scene.options.geomgroup[3] = int(self.glasses.get())
        self.scene.options.skingroup[4]=int(self.body.get())
        self.scene.show_skeleton=self.skeleton.get()
        self.scene.show_hand_skeleton=self.hand_skeleton.get()
        self.scene.renderer.option.skingroup[4]=0
        self.scene.gaze.enabled = self.gaze_visible.get()
        self.scene.set_frame(self.index)
        image=cv2.resize(self.read_video(int(self.scene.z['source_video_frames'][self.index])),(640,480));sim=self.scene.sim
        self.scene.gaze.paint(image, self.index)
        self.video_window.set_frame(image);self.sim_window.set_frame(cv2.addWeighted(image,.5,sim,.5,0) if self.overlay.get() else sim)
        rows = [f"Playback:  {'Playing' if self.playing else 'Paused'}    ·    "
                f"{self.times[self.index]:.1f} / {self.times[-1]:.1f} s    ·    "
                f"Frame {self.index + 1} of {len(self.times)}  (source {self.scene.z['source_video_frames'][self.index]})"]
        rows.append('Camera:  ' + vision_status(self.scene, self.index))
        cube_details = []
        if 'mocap_cube_rgb_sources' in self.scene.z:
            sources = self.scene.z['mocap_cube_rgb_sources'][self.index]
            cube_details.append(f'Tag detections: {np.sum(sources == 1)}    ·    Image tracks: {np.sum(sources == 2)}    ·    Missing: {np.sum(sources == 0)}')
        rows.append('Cubes:  ' + ('    ·    '.join(cube_details) if cube_details else 'Saved object poses; gaps retain their recorded state'))
        body = self.scene.report.get('body_fit_summary', {})
        if body.get('finger_mapping'):
            active = body.get('finger_optimization_active', [False, False])
            hands = ', '.join(side + (' fitted estimate' if enabled else ' neutral pose')
                              for side, enabled in zip(('left', 'right'), active))
            if body.get('finger_trial_review', {}).get('status') == 'NOT_ACCEPTED':
                hands += '    ·    Poor marker fit'
            association = body.get('hand_reconstruction', {}).get('wrist_marker_association', {})
            if any(start <= self.index <= stop for start, stop in association.get('selected_frame_ranges', [])):
                hands += '    ·    Estimated wrist-marker label exchange'
            rows.append('Hands:  ' + hands)
        states = self.scene.z['mocap_cube_tracking_state'][self.index]
        rows.append(f'Object tracking:  {np.sum(states == 2)} moving estimates    ·    {np.sum(np.isin(states,[1,3,7]))} fixed estimates    ·    {np.sum(np.isin(states,[4,5]))} held / uncertain    ·    {np.sum(states == 6)} placement estimates')
        rows.append('Object filtering:  Image-motion confirmation + 60 ms pose filter')
        self.root.title('Cube placing | ' + self.scene.mode)
        self.update_status('\n'.join(rows))
        self.mujoco_window.draw()
    def close_extra_resources(self):
        self.scene.renderer.close()
        self.scene.z.close()

def player_class_for(result):
    report = json.loads((Path(result) / 'report.json').read_text())
    if report.get('pipeline_kind') == 'recording':
        from postprocessing.player.recording import RecordingPlayer
        return RecordingPlayer
    return Player


def play(result, index=0, camera_pose=None, vision_profile=None):
    player_class_for(result)(result, index, camera_pose, vision_profile).run()
