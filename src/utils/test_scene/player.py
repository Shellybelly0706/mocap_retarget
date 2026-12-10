"""One window with three synchronized views above the shared player controls."""
from pathlib import Path
import json, tkinter as tk
from tkinter import ttk
import numpy as np,cv2,mujoco
from utils.recording.player_settings import PlayerSettings
from utils.recording.embedded_viewport import ImageViewport, ObserverViewport
from utils.neon.camera import load_recording_camera_calibration
from utils.neon.real2sim.projection import RectifiedView
from utils.neon.real2sim.rendering import CameraMatchedRenderer
from utils.avatars.table_scene import inspection_camera,add_table_frame,load_table_reference

class Scene:
    def __init__(self,result,camera_pose="imu"):
        self.result=Path(result);self.report=json.loads((self.result/'report.json').read_text());self.z=np.load(self.result/'poses.npz');self.frame=0
        factory=load_recording_camera_calibration(Path(self.report['recording']))
        self.view=RectifiedView(factory)
        from utils.test_scene.smoothing import smooth_replay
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
            if 'glass_head_reconstruction' in self.report:
                self.filtered['mocap_camera']=self.z['mocap_camera']
                self.filter_states['mocap_camera']=np.zeros(len(self.z['timestamp_ns']),np.uint8)
        self.smooth='mocap_camera' not in self.z
        self.contact_physics='visual_cube_contact_smoothed' in self.z or 'mocap_cube_contact_smoothed' in self.z
        self.known_layout='mocap_cube_layout' in self.z
        if self.known_layout:
            from utils.test_scene.cube_layout import seed_legacy_tracks
            self.initialized_cubes=seed_legacy_tracks(self.z['mocap_cube'],self.z['mocap_cube_valid'],self.z['mocap_cube_layout'][0])
        self.renderer=CameraMatchedRenderer(self.view.matrix,self.view.size,marker_glasses='mocap_glasses' in self.z,body_mesh=self.report.get('body_mesh'),target_layout=self.report.get('target_layout'));self.model=self.renderer.model;self.data=self.renderer.data
        if self.renderer.body_mesh is not None:
            if not np.array_equal(self.renderer.body_mesh.timestamps,self.z['timestamp_ns']) or not np.array_equal(self.renderer.body_mesh.source_frames,self.z['source_video_frames']):
                self.renderer.close()
                raise ValueError('SMPL-X and glasses do not use identical aligned source frames')
        self.renderer.set_cube_print_widths(self.report['cube_printed_widths_m'])
        mujoco.mj_forward(self.model,self.data);self.camera=inspection_camera(self.model,self.data);self.options=mujoco.MjvOption();self.options.geomgroup[3]=1;self.options.skingroup[4]=1;self.mode={'visual':'visual diagnostic','imu':'imu','mocap':'mocap mount'}[camera_pose];self.label='Test scene | '+self.mode;self.show_raw=True;self.show_axes=True;self.show_skeleton=False
        self.show_hand_skeleton=True
    def pose_keys(self):
        prefix={'imu':'world','visual diagnostic':'visual','mocap mount':'mocap'}[self.mode]
        return prefix+'_camera',prefix+'_cube'
    def display_poses(self):
        source=self.filtered if self.smooth else self.z
        camera,cube=self.pose_keys()
        cubes=source[cube]
        if self.mode=='mocap mount' and self.known_layout:
            cubes=self.initialized_cubes
        if self.mode=='visual diagnostic' and self.contact_physics:
            cubes=self.z['visual_cube_contact_'+('smoothed' if self.smooth else 'raw')]
        if self.mode=='mocap mount' and self.contact_physics and 'mocap_cube_contact_raw' in self.z:
            cubes=self.z['mocap_cube_contact_'+('smoothed' if self.smooth else 'raw')]
        return source[camera],cubes
    def set_frame(self,i):
        self.frame=i;key='world_camera' if self.mode=='imu' else 'visual_camera';cube='world_cube' if self.mode=='imu' else 'visual_cube'
        camera_poses,cube_poses=self.display_poses()
        self.renderer.set_body_frame(i)
        self.renderer.set_marker_glasses(self.z['mocap_glasses'][i] if 'mocap_glasses' in self.z else None)
        pose=camera_poses[i]
        if np.isfinite(pose).all():
            rgb,_=self.renderer.render(pose,cube_poses[i],hold=False,segmentation=False)
            from utils.smplx.skeleton import draw_hand_skeleton
            pixels=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
            if self.show_hand_skeleton:
                pixels=draw_hand_skeleton(pixels,self.renderer.body_mesh,i,self.renderer.renderer.scene,legend=False)
            self.sim=self.view.raw_image(pixels)
        else:
            self.sim=np.zeros((480,640,3),np.uint8)
    def add_overlay(self,scene):
        add_table_frame(scene,self.model,self.data)
        if self.show_skeleton and self.renderer.body_mesh is not None and self.renderer.body_mesh.joints is not None:
            from utils.smplx.skeleton import add_upper_body_skeleton
            add_upper_body_skeleton(scene,self.renderer.body_mesh.joints[self.frame])
        key='world_cube' if self.mode=='imu' else 'visual_cube'
        camera_key='world_camera' if self.mode=='imu' else 'visual_camera'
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
    poll_native_events=False
    def __init__(self,result,index=0,camera_pose="imu"):
        if camera_pose not in ("imu", "visual", "mocap"):raise ValueError("Unknown camera pose source")
        scene=Scene(result,camera_pose);times=(scene.z['timestamp_ns']-scene.z['timestamp_ns'][0])/1e9
        if camera_pose not in scene.report.get('available_camera_modes',['imu','visual']):
            scene.renderer.close();raise ValueError('Requested camera mode is not available in this result')
        key=scene.pose_keys()[0]
        initial_pose=scene.z[key][int(np.clip(index,0,len(times)-1))]
        if np.isfinite(initial_pose).all():scene.camera.lookat[:]=(scene.camera.lookat+initial_pose[:3,3])/2
        description='Table / cubes / SMPL-X / mounted glasses | estimated poses and tracking gaps labelled' if 'mocap_camera' in scene.z else 'Table / cubes / original head markers | independent visual diagnostic available'
        super().__init__(scene,scene.report['video'],times,title='chi_testing',description=description,index=index)
    def build_windows(self):
        self.root.title('Test scene | '+self.scene.mode)
        width = min(1800, self.root.winfo_screenwidth()-40)
        height = min(1000, self.root.winfo_screenheight()-100)
        self.root.geometry(f'{width}x{height}+20+35')
        self.root.minsize(min(1100, width), min(650, height))
        self.root.columnconfigure(0, weight=1)
        for row in (0, 1):
            self.root.rowconfigure(row, weight=1, uniform='halves')
        self.views = ttk.Frame(self.root)
        self.views.grid(row=0, column=0, sticky='nsew')
        self.views.rowconfigure(0, weight=1)
        self.controls_parent = ttk.Frame(self.root)
        self.controls_parent.grid(row=1, column=0, sticky='nsew')
        panels = []
        sim_title='Simulated Neon camera'
        for column, title in enumerate(('MuJoCo observer', 'Neon | Front camera', sim_title)):
            self.views.columnconfigure(column, weight=1, uniform='views')
            panel = ttk.Frame(self.views)
            panel.grid(row=0, column=column, sticky='nsew', padx=2, pady=2)
            ttk.Label(panel, text=title, anchor='center').pack(fill='x', pady=4)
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
        if 'mocap_glasses' not in self.scene.z:return
        pose=self.scene.z['mocap_glasses'][self.index]
        if np.isfinite(pose).all():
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
            ttk.Button(controls,text='Focus left hand',command=self.focus_left_hand).pack(side='left',padx=3)
            ttk.Button(controls,text='Focus right hand',command=self.focus_right_hand).pack(side='left',padx=3)
        controls=ttk.Frame(parent);controls.pack(fill='x')
        self.physics=tk.BooleanVar(value=self.scene.contact_physics);ttk.Checkbutton(controls,text='Contact physics',variable=self.physics,command=self.refresh,state='normal' if self.scene.contact_physics else 'disabled').pack(side='left')
        self.layout=tk.BooleanVar(value=self.scene.known_layout)
        if 'mocap_cube_layout' in self.scene.z:
            ttk.Checkbutton(controls,text='Initial positions',variable=self.layout,command=self.refresh).pack(side='left')
        self.smoothing=tk.BooleanVar(value=self.scene.smooth);ttk.Checkbutton(controls,text='Smooth motion',variable=self.smoothing,command=self.refresh).pack(side='left')
        self.overlay=tk.BooleanVar(value=False);ttk.Checkbutton(controls,text='Real/sim overlay',variable=self.overlay,command=self.refresh).pack(side='left')
        labels={'imu':'imu','visual':'visual diagnostic','mocap':'mocap mount'}
        modes=[labels[m] for m in self.scene.report.get('available_camera_modes',['imu','visual'])]
        self.mode=tk.StringVar(value=self.scene.mode);box=ttk.Combobox(controls,textvariable=self.mode,values=modes,state='readonly');box.pack(side='left');box.bind('<<ComboboxSelected>>',lambda _:self.refresh())
    def refresh(self):
        self.scene.show_raw=self.raw.get();self.scene.options.geomgroup[3]=int(self.glasses.get());self.scene.mode=self.mode.get();self.scene.smooth=self.smoothing.get();self.scene.contact_physics=self.physics.get()
        self.scene.known_layout=self.layout.get()
        self.scene.options.skingroup[4]=int(self.body.get())
        self.scene.show_skeleton=self.skeleton.get()
        self.scene.show_hand_skeleton=self.hand_skeleton.get()
        self.scene.renderer.option.skingroup[4]=0
        self.scene.set_frame(self.index)
        image=cv2.resize(self.read_video(int(self.scene.z['source_video_frames'][self.index])),(640,480));sim=self.scene.sim
        self.video_window.set_frame(image);self.sim_window.set_frame(cv2.addWeighted(image,.5,sim,.5,0) if self.overlay.get() else sim)
        if self.scene.mode=='mocap mount':
            count=int(self.scene.z['mocap_raw_marker_valid'][self.index].sum())
            confidence=f'Motive rigid-body reconstruction + fixed CAD mount | measured mount markers {count}/3'
            if 'mocap_pose_source_code' in self.scene.z:
                source=int(self.scene.z['mocap_pose_source_code'][self.index])
                confidence={3:'Three-marker glasses reference pose',2:'ESTIMATE: two mount markers + head-marker motion',1:'ESTIMATE: one mount marker + head-marker motion',4:'ESTIMATE: continuous head-marker motion',0:'Glasses pose missing'}[source]+f' | raw mount markers {count}/3'
            if count==3 and not self.scene.z['mocap_measured_pose_valid'][self.index]:confidence+='; raw triangle geometry warning'
            if self.scene.known_layout:
                confidence+=' | Initial-position seed; legacy observation updates and world holds'
            if 'mocap_cube_rgb_sources' in self.scene.z:
                sources=self.scene.z['mocap_cube_rgb_sources'][self.index]
                confidence+=f' | TAG {np.sum(sources==1)}, RGB {np.sum(sources==2)}, missing {np.sum(sources==0)}'
            if self.scene.contact_physics and 'mocap_cube_contact_state_raw' in self.scene.z:
                states=self.scene.z['mocap_cube_contact_state_'+('smoothed' if self.scene.smooth else 'raw')][self.index]
                confidence+=f' | Legacy contact: rest {np.sum(states==1)}, handling {np.sum(states==2)}, settling {np.sum(states==3)}, uncertain {np.sum(states==4)}'
            if not self.scene.z['mocap_pose_valid'][self.index]:confidence+=' | source pose missing'
        elif self.scene.mode=='imu':
            confidence='Native IMU validation: '+self.scene.report['validation_status']
        elif not np.isfinite(self.scene.z['visual_camera'][self.index]).all():
            confidence='Camera held: source pose missing' if self.scene.smooth else 'Visual camera pose missing'
        elif 'visual_outline_anchor' in self.scene.z and self.scene.z['visual_outline_anchor'][self.index]:
            confidence='RGB table-outline fit (not independent ground truth)'
        else:
            source=int(self.scene.z['visual_source'][self.index])
            confidence={1:'Initial visual anchor',2:'Visual tracking; uncertain between anchors',3:'Visual relocalization; uncertain between anchors'}.get(source,'Visual estimate')
        if self.scene.mode=='visual diagnostic' and 'cube_rgb_sources' in self.scene.z:
            sources=self.scene.z['cube_rgb_sources'][self.index]
            confidence+=f' | Cube observations: TAG {np.sum(sources==1)}, RGB {np.sum(sources==2)}, missing {np.sum(sources==0)}'
        if self.scene.smooth:
            camera_key,key=self.scene.pose_keys()
            held=int(np.sum(self.scene.filter_states[key][self.index]>=2))
            camera_note='; camera jump held' if self.scene.filter_states[camera_key][self.index]==3 else ''
            confidence+=f' | Smoothed (small motion lag); held cubes {held}/4'+camera_note
        if self.scene.mode=='visual diagnostic' and self.scene.contact_physics:
            states=self.scene.z['cube_contact_state_'+('smoothed' if self.scene.smooth else 'raw')][self.index]
            confidence+=f' | Rest {np.sum(states==1)}, hand {np.sum(states==2)}, settling {np.sum(states==3)}, uncertain {np.sum(states==4)}'
        suffix=''
        body=self.scene.report.get('body_fit_summary',{})
        if body.get('finger_mapping'):
            active=body.get('finger_optimization_active',[False,False])
            confidence+=' | Fingers: '+', '.join(side+(' fitted estimate' if enabled else ' neutral')
                for side,enabled in zip(('left','right'),active))
            if body.get('finger_trial_review',{}).get('status')=='NOT_ACCEPTED':confidence+=' (poor marker fit)'
            association=body.get('hand_reconstruction',{}).get('wrist_marker_association',{})
            if any(start<=self.index<=stop for start,stop in association.get('selected_frame_ranges',[])):
                confidence+=' | Wrist tracks: estimated label exchange'
        if self.scene.mode=='mocap mount' and 'mocap_pose_source_code' in self.scene.z and self.scene.z['mocap_pose_source_code'][self.index]!=3:
            suffix=' | HEAD-BASED ESTIMATE'
        self.root.title('Test scene | '+self.scene.mode+suffix)
        self.update_status(f'Frame {self.index} | native {self.scene.z["source_video_frames"][self.index]} | {self.mode.get()} | '+confidence);self.mujoco_window.draw()
    def close_extra_resources(self):self.scene.renderer.close()

def play(result,index=0,camera_pose="imu"):
    player=Player(result,index,camera_pose);player.run()
