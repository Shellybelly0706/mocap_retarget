"""Three synchronized views with compact controls in a windowed desktop player."""
from pathlib import Path
import json, tkinter as tk
from tkinter import ttk
import numpy as np,cv2,mujoco
from postprocessing.player.player_settings import PlayerSettings
from postprocessing.player.embedded_viewport import ImageViewport, ObserverViewport
from common.camera.calibration import load_recording_camera_calibration
from common.camera.projection import RectifiedView
from postprocessing.rendering.gaze import GazeOverlay
from postprocessing.rendering.camera import CameraMatchedRenderer
from postprocessing.rendering.fingertip_overlay import add_fingertip_standoff, load_fingertip_standoff
from postprocessing.rendering.table_scene import inspection_camera,add_table_frame,load_table_reference

CAMERA_LABELS = {'imu': 'imu', 'visual': 'visual diagnostic', 'mocap': 'mocap mount', 'kalman': 'Kalman fusion'}


class Scene:
    def __init__(self,result,camera_pose="imu"):
        self.result=Path(result);self.report=json.loads((self.result/'report.json').read_text());self.z=np.load(self.result/'poses.npz');self.frame=0
        self.camera_modes = [mode for mode in self.report.get('available_camera_modes', ['imu', 'visual']) if mode != 'kalman']
        if {'kalman_camera', 'kalman_glasses', 'mocap_cube'}.issubset(self.z.files):
            self.camera_modes.append('kalman')
        if camera_pose not in self.camera_modes:
            self.z.close()
            hint = '; process the scene with --kalman-fusion' if camera_pose == 'kalman' else ''
            raise ValueError(f'Requested camera mode is not available in this result{hint}')
        factory=load_recording_camera_calibration(Path(self.report['recording']))
        self.view=RectifiedView(factory)
        self.gaze = GazeOverlay(self.result, self.report['recording'], self.z['timestamp_ns'], factory)
        from postprocessing.player.smoothing import smooth_replay
        detections=json.loads((self.result/'detections.json').read_text())
        table=np.asarray(load_table_reference()['T_global_from_table'])
        self.filtered,self.filter_states,self.filter_observed=smooth_replay(self.z,detections,factory.resolution,table,self.report.get('cube_edges_m',[.05,.05,.07,.07]))
        if 'mocap_camera' in self.z:
            mapped=dict(self.z)
            for suffix in ('camera','cube','cube_valid','cube_support_correction_m'):
                mapped['visual_'+suffix]=self.z['mocap_'+suffix]
            if 'mocap_cube_rgb_sources' in self.z:mapped['cube_rgb_sources']=self.z['mocap_cube_rgb_sources']
            filtered,states,observed=smooth_replay(mapped,detections,factory.resolution,table,self.report['cube_edges_m'])
            for destination,source in ((self.filtered,filtered),(self.filter_states,states),(self.filter_observed,observed)):
                for key,value in source.items():
                    if key.startswith('visual_'):destination[key.replace('visual_','mocap_',1)]=value
            if 'glass_head_reconstruction' in self.report or 'object_tracking' in self.report:
                self.filtered['mocap_camera']=self.z['mocap_camera']
                self.filter_states['mocap_camera']=np.zeros(len(self.z['timestamp_ns']),np.uint8)
        if 'kalman' in self.camera_modes:
            self.filtered['kalman_camera'] = self.z['kalman_camera']
            self.filter_states['kalman_camera'] = np.zeros(len(self.z['timestamp_ns']), np.uint8)
        self.smooth='mocap_camera' not in self.z
        self.visual_cube_tracking='mocap_cube_tracking' in self.z
        self.contact_physics=not self.visual_cube_tracking and ('visual_cube_contact_smoothed' in self.z or 'mocap_cube_contact_smoothed' in self.z)
        self.known_layout='mocap_cube_layout' in self.z
        self.renderer=CameraMatchedRenderer(self.view.matrix,self.view.size,marker_glasses='mocap_glasses' in self.z,body_mesh=self.report.get('body_mesh'),target_layout=self.report.get('target_layout'));self.model=self.renderer.model;self.data=self.renderer.data
        if self.renderer.body_mesh is not None:
            if not np.array_equal(self.renderer.body_mesh.timestamps,self.z['timestamp_ns']) or not np.array_equal(self.renderer.body_mesh.source_frames,self.z['source_video_frames']):
                self.renderer.close()
                raise ValueError('SMPL-X and glasses do not use identical aligned source frames')
        self.renderer.set_cube_print_widths(self.report['cube_printed_widths_m'])
        mujoco.mj_forward(self.model,self.data);self.camera=inspection_camera(self.model,self.data);self.options=mujoco.MjvOption();self.options.geomgroup[3]=1;self.options.skingroup[4]=1;self.mode=CAMERA_LABELS[camera_pose];self.label='Test scene | '+self.mode;self.show_raw=True;self.show_axes=True;self.show_skeleton=False
        self.show_hand_skeleton=True
        self.fingertip_standoff = load_fingertip_standoff(self.report.get('body_mesh'), self.renderer.body_mesh)
        self.show_fingertip_standoff = False
    def pose_keys(self):
        prefix = {'imu': 'world', 'visual diagnostic': 'visual', 'mocap mount': 'mocap', 'Kalman fusion': 'kalman'}[self.mode]
        cube_prefix = 'mocap' if prefix == 'kalman' else prefix
        return prefix + '_camera', cube_prefix + '_cube'
    def glasses_pose(self, frame):
        key = 'kalman_glasses' if self.mode == CAMERA_LABELS['kalman'] else 'mocap_glasses'
        return self.z[key][frame] if key in self.z else None
    def display_poses(self):
        source=self.filtered if self.smooth else self.z
        camera,cube=self.pose_keys()
        cubes=source[cube]
        if self.mode=='visual diagnostic' and self.contact_physics:
            cubes=self.z['visual_cube_contact_'+('smoothed' if self.smooth else 'raw')]
        if cube == 'mocap_cube':
            from postprocessing.player.object_layers import mocap_cube_layer
            cubes,_=mocap_cube_layer(self.z,tracking=self.visual_cube_tracking,contact=self.contact_physics,
                layout=self.known_layout,smooth=self.smooth,filtered=source)
        return source[camera],cubes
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
        if self.show_fingertip_standoff and self.fingertip_standoff is not None:
            skin, centers = self.fingertip_standoff
            add_fingertip_standoff(scene, skin[self.frame], centers[self.frame])
        if self.show_raw:
            for point in self.z['raw_markers'][self.frame]:
                if np.isfinite(point).all() and scene.ngeom<scene.maxgeom:
                    mujoco.mjv_initGeom(scene.geoms[scene.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,np.full(3,.006),point,np.eye(3).ravel(),np.array([1.,.7,.1,1.]));scene.ngeom+=1

class Player(PlayerSettings):
    view_columns=3
    scene_class = Scene
    def __init__(self,result,index=0,camera_pose=None):
        if camera_pose is None:
            camera_pose=json.loads((Path(result)/'report.json').read_text()).get('default_camera_pose','imu')
        if camera_pose not in CAMERA_LABELS:raise ValueError("Unknown camera pose source")
        scene=self.scene_class(result,camera_pose);times=(scene.z['timestamp_ns']-scene.z['timestamp_ns'][0])/1e9
        key=scene.pose_keys()[0]
        initial_pose=scene.z[key][int(np.clip(index,0,len(times)-1))]
        if np.isfinite(initial_pose).all():scene.camera.lookat[:]=(scene.camera.lookat+initial_pose[:3,3])/2
        description='Body, hands & mounted glasses — synchronized recording review' if 'mocap_camera' in scene.z else 'Table & cubes — synchronized recording review'
        super().__init__(scene,scene.report['video'],times,title='mocap_retarget',description=description,index=index)
        self.root.update_idletasks()
        width = self._startup_width
        views_height = round((width - 24) / 3 * .75) + 38
        height = min(round(self.root.winfo_screenheight() * .85),
                     views_height + self.controls_parent.winfo_reqheight())
        self.root.geometry(f'{width}x{height}+40+40')
    def build_windows(self):
        self.root.title('Test scene | '+self.scene.mode)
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
        self.fingertip_standoff = tk.BooleanVar(value=False)
        if self.scene.fingertip_standoff is not None:
            ttk.Checkbutton(controls, text='Fingertip standoff', variable=self.fingertip_standoff, command=self.refresh).pack(side='left')
        controls=ttk.Frame(parent);controls.pack(fill='x')
        self.physics=tk.BooleanVar(value=self.scene.contact_physics)
        if 'mocap_cube_tracking' in self.scene.z:
            ttk.Label(controls,text='Object motion: processed',padding=(6,5)).pack(side='left')
        else:
            ttk.Checkbutton(controls,text='Contact physics',variable=self.physics,command=self.refresh,state='normal' if self.scene.contact_physics else 'disabled').pack(side='left')
        self.layout=tk.BooleanVar(value=self.scene.known_layout)
        if 'mocap_cube_layout' in self.scene.z:
            ttk.Checkbutton(controls,text='Initial positions',variable=self.layout,command=self.refresh).pack(side='left')
        self.smoothing=tk.BooleanVar(value=self.scene.smooth)
        if 'mocap_cube_tracking' not in self.scene.z:
            ttk.Checkbutton(controls,text='Smooth motion',variable=self.smoothing,command=self.refresh).pack(side='left')
        self.add_gaze_control(controls)
        self.overlay=tk.BooleanVar(value=False);ttk.Checkbutton(controls,text='Real/sim overlay',variable=self.overlay,command=self.refresh).pack(side='left')
        modes = [CAMERA_LABELS[mode] for mode in self.scene.camera_modes]
        ttk.Label(controls,text='Camera').pack(side='left',padx=(12,5))
        self.mode=tk.StringVar(value=self.scene.mode);box=ttk.Combobox(controls,textvariable=self.mode,values=modes,state='readonly');box.pack(side='left');box.bind('<<ComboboxSelected>>',lambda _:self.refresh())
        if self.scene.renderer.body_mesh is not None and self.scene.renderer.body_mesh.joints is not None:
            ttk.Button(controls,text='Focus left hand',command=self.focus_left_hand).pack(side='left',padx=(12,3))
            ttk.Button(controls,text='Focus right hand',command=self.focus_right_hand).pack(side='left',padx=3)
    def refresh(self):
        self.scene.show_raw=self.raw.get();self.scene.options.geomgroup[3]=int(self.glasses.get());self.scene.mode=self.mode.get();self.scene.smooth=self.smoothing.get();self.scene.contact_physics=self.physics.get()
        self.scene.known_layout=self.layout.get()
        self.scene.visual_cube_tracking='mocap_cube_tracking' in self.scene.z
        self.scene.options.skingroup[4]=int(self.body.get())
        self.scene.show_skeleton=self.skeleton.get()
        self.scene.show_hand_skeleton=self.hand_skeleton.get()
        self.scene.show_fingertip_standoff = self.fingertip_standoff.get()
        self.scene.renderer.option.skingroup[4]=0
        self.scene.gaze.enabled = self.gaze_visible.get()
        self.scene.set_frame(self.index)
        image=cv2.resize(self.read_video(int(self.scene.z['source_video_frames'][self.index])),(640,480));sim=self.scene.sim
        self.scene.gaze.paint(image, self.index)
        self.video_window.set_frame(image);self.sim_window.set_frame(cv2.addWeighted(image,.5,sim,.5,0) if self.overlay.get() else sim)
        rows = [f"Playback:  {'Playing' if self.playing else 'Paused'}    ·    "
                f"{self.times[self.index]:.1f} / {self.times[-1]:.1f} s    ·    "
                f"Frame {self.index + 1} of {len(self.times)}  (source {self.scene.z['source_video_frames'][self.index]})"]
        suffix = ''
        cube_details = []
        kalman_view = self.scene.mode == CAMERA_LABELS['kalman']
        mounted_view = kalman_view or self.scene.mode == CAMERA_LABELS['mocap']
        if mounted_view:
            count = int(self.scene.z['mocap_raw_marker_valid'][self.index].sum())
            geometry_failed = count == 3 and not self.scene.z['mocap_measured_pose_valid'][self.index]
            tracking = f'Mounted markers — {count}/3 observed'
            source = None
            if 'mocap_pose_source_code' in self.scene.z:
                source = int(self.scene.z['mocap_pose_source_code'][self.index])
                tracking = {3: 'Tracked glasses pose', 2: 'Estimated from 2 markers and head motion',
                            1: 'Estimated from 1 marker and head motion',
                            4: 'Estimated from head motion',
                            0: 'Glasses pose missing'}[source]
                tracking += f'    ·    Markers: {count}/3'
                if source == 0:
                    suffix = ' | GLASSES POSE MISSING'
                elif source != 3:
                    suffix = ' | HEAD-BASED ESTIMATE'
            if geometry_failed:
                tracking += '    ·    Mount geometry rejected' if source in (0, 4) else '    ·    Marker geometry warning'
            if kalman_view:
                if np.isfinite(self.scene.z['kalman_glasses'][self.index]).all():
                    tracking = 'Kalman fusion    ·    ' + tracking
                else:
                    tracking = 'Kalman glasses pose missing'
                    suffix = ' | GLASSES POSE MISSING'
            rows.append('Glasses:  ' + tracking)
            if 'mocap_cube_rgb_sources' in self.scene.z:
                sources = self.scene.z['mocap_cube_rgb_sources'][self.index]
                cube_details.append(f'Tag detections: {np.sum(sources == 1)}    ·    Image tracks: {np.sum(sources == 2)}    ·    Missing: {np.sum(sources == 0)}')
            if self.scene.known_layout:
                cube_details.append('Initial-position prior enabled')
            contact_key = 'mocap_cube_contact_state_'
        else:
            if self.scene.mode == 'imu':
                tracking = 'Native IMU    ·    Camera validation: ' + self.scene.report['validation_status'].replace('_', ' ').lower()
            elif not np.isfinite(self.scene.z['visual_camera'][self.index]).all():
                tracking = 'Image-based estimate — camera held during missing tracking' if self.scene.smooth else 'Image-based estimate — camera tracking missing'
            elif 'visual_outline_anchor' in self.scene.z and self.scene.z['visual_outline_anchor'][self.index]:
                tracking = 'Image-based table-outline fit — not independently validated'
            else:
                source = int(self.scene.z['visual_source'][self.index])
                tracking = {1: 'Initial image-based estimate',
                            2: 'Image tracking — uncertain between anchors',
                            3: 'Image relocalization — uncertain between anchors'}.get(source, 'Image-based camera estimate')
            rows.append('Camera:  ' + tracking)
            if self.scene.mode == 'visual diagnostic' and 'cube_rgb_sources' in self.scene.z:
                sources = self.scene.z['cube_rgb_sources'][self.index]
                cube_details.append(f'Tag detections: {np.sum(sources == 1)}    ·    Image tracks: {np.sum(sources == 2)}    ·    Missing: {np.sum(sources == 0)}')
            contact_key = 'cube_contact_state_'
        rows.append('Cubes:  ' + ('    ·    '.join(cube_details) if cube_details else 'Saved object poses; gaps retain their recorded state'))
        if self.scene.contact_physics and contact_key + 'raw' in self.scene.z:
            states = self.scene.z[contact_key + ('smoothed' if self.scene.smooth else 'raw')][self.index]
            rows.append(f'Contact estimate:  {np.sum(states == 1)} resting    ·    {np.sum(states == 2)} handled    ·    {np.sum(states == 3)} settling    ·    {np.sum(states == 4)} uncertain')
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
        if self.scene.show_fingertip_standoff:
            skin, centers = self.scene.fingertip_standoff
            lengths_mm = np.linalg.norm(centers[self.index] - skin[self.index], axis=-1) * 1000
            finite = lengths_mm[np.isfinite(lengths_mm)]
            standoff = 'Green lines connect skin to the modeled marker centers'
            if finite.size:
                distance = f'{finite.min():.1f}'
                maximum = f'{finite.max():.1f}'
                if distance != maximum:
                    distance += f'–{maximum}'
                standoff += f' ({distance} mm)'
            if self.scene.show_raw:
                standoff += '    ·    Yellow dots show the raw markers'
            rows.append('Fingertip standoff:  ' + standoff)
        if mounted_view and self.scene.visual_cube_tracking:
            states = self.scene.z['mocap_cube_tracking_state'][self.index]
            rows.append(f'Object tracking:  {np.sum(states == 2)} moving estimates    ·    {np.sum(np.isin(states,[1,3,7]))} fixed estimates    ·    {np.sum(np.isin(states,[4,5]))} held / uncertain    ·    {np.sum(states == 6)} placement estimates')
            rows.append('Object filtering:  Image-motion confirmation + 60 ms pose filter')
        elif self.scene.smooth:
            camera_key, key = self.scene.pose_keys()
            held = int(np.sum(self.scene.filter_states[key][self.index] >= 2))
            note = '    ·    Camera jump held' if self.scene.filter_states[camera_key][self.index] == 3 else ''
            rows.append(f'Smoothing:  On (adds a small delay)    ·    {held}/4 cubes held at their last accepted pose' + note)
        else:
            rows.append('Smoothing:  Off — original saved motion')
        self.root.title('Test scene | ' + self.scene.mode + suffix)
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


def play(result, index=0, camera_pose=None):
    player_class_for(result)(result, index, camera_pose).run()
