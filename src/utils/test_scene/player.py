"""Three synchronized windows and the shared Player settings, without an avatar."""
from pathlib import Path
import json, tkinter as tk
from tkinter import ttk
import numpy as np,cv2,mujoco,glfw
from utils.recording.player_settings import PlayerSettings
from utils.recording.viewport import VideoWindow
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
        self.smooth=True
        self.contact_physics='visual_cube_contact_smoothed' in self.z
        self.renderer=CameraMatchedRenderer(self.view.matrix,self.view.size,include_glasses=True);self.model=self.renderer.model;self.data=self.renderer.data
        self.renderer.set_cube_print_widths(self.report['cube_printed_widths_m'])
        mujoco.mj_forward(self.model,self.data);self.camera=inspection_camera(self.model,self.data);self.options=mujoco.MjvOption();self.options.geomgroup[3]=1;self.mode='visual diagnostic' if camera_pose=='visual' else 'imu';self.label='Test scene | '+self.mode;self.show_raw=True;self.show_axes=True
    def display_poses(self):
        source=self.filtered if self.smooth else self.z
        camera='world_camera' if self.mode=='imu' else 'visual_camera'
        cube='world_cube' if self.mode=='imu' else 'visual_cube'
        cubes=source[cube]
        if self.mode!='imu' and self.contact_physics:
            cubes=self.z['visual_cube_contact_'+('smoothed' if self.smooth else 'raw')]
        return source[camera],cubes
    def set_frame(self,i):
        self.frame=i;key='world_camera' if self.mode=='imu' else 'visual_camera';cube='world_cube' if self.mode=='imu' else 'visual_cube'
        camera_poses,cube_poses=self.display_poses()
        pose=camera_poses[i]
        if np.isfinite(pose).all():
            rgb,_=self.renderer.render(pose,cube_poses[i],hold=False,segmentation=False);self.sim=self.view.raw_image(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        else:
            self.sim=np.zeros((480,640,3),np.uint8)
            # Missing estimates must not leave the glasses at a stale camera pose.
            self.options.geomgroup[3]=0
    def add_overlay(self,scene):
        add_table_frame(scene,self.model,self.data)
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
    def __init__(self,result,index=0,camera_pose="imu"):
        if camera_pose not in ("imu", "visual"):raise ValueError("Unknown camera pose source")
        scene=Scene(result,camera_pose);times=(scene.z['timestamp_ns']-scene.z['timestamp_ns'][0])/1e9
        key='visual_camera' if camera_pose=='visual' else 'world_camera'
        initial_pose=scene.z[key][int(np.clip(index,0,len(times)-1))]
        if np.isfinite(initial_pose).all():scene.camera.lookat[:]=(scene.camera.lookat+initial_pose[:3,3])/2
        super().__init__(scene,scene.report['video'],times,title='chi_testing',description='Table / cubes / original head markers | independent visual diagnostic available',index=index)
    def build_view_controls(self,controls):
        super().build_view_controls(controls)
        ttk.Button(controls,text='Focus glasses',command=self.focus_glasses).pack(side='left',padx=3)
        ttk.Button(controls,text='Focus table',command=self.focus_table).pack(side='left',padx=3)
    def focus_glasses(self):
        key='visual_camera' if self.scene.mode=='visual diagnostic' else 'world_camera'
        source=self.scene.filtered if self.scene.smooth else self.scene.z
        pose=source[key][self.index]
        if np.isfinite(pose).all():
            self.scene.camera.lookat[:]=pose[:3,3];self.scene.camera.distance=.6
            self.mujoco_window.draw()
    def focus_table(self):
        camera=inspection_camera(self.scene.model,self.scene.data)
        self.scene.camera.lookat[:]=camera.lookat;self.scene.camera.distance=camera.distance
        self.mujoco_window.draw()
    def build_extra_windows(self,w,h):
        self.sim_window=VideoWindow(self._key,self.mujoco_window.window,w,h);glfw.set_window_title(self.sim_window.window,'Simulated Neon camera');glfw.set_window_pos(self.sim_window.window,2*w+60,35);self.extra_windows.append(self.sim_window)
    def build_display_controls(self,controls):
        self.raw=tk.BooleanVar(value=True);ttk.Checkbutton(controls,text='Raw markers',variable=self.raw,command=self.refresh).pack(side='left')
        self.glasses=tk.BooleanVar(value=True);ttk.Checkbutton(controls,text='Glasses mesh',variable=self.glasses,command=self.refresh).pack(side='left')
        self.physics=tk.BooleanVar(value=self.scene.contact_physics);ttk.Checkbutton(controls,text='Contact physics',variable=self.physics,command=self.refresh,state='normal' if self.scene.contact_physics else 'disabled').pack(side='left')
        self.smoothing=tk.BooleanVar(value=True);ttk.Checkbutton(controls,text='Smooth motion',variable=self.smoothing,command=self.refresh).pack(side='left')
        self.overlay=tk.BooleanVar(value=False);ttk.Checkbutton(controls,text='Real/sim overlay',variable=self.overlay,command=self.refresh).pack(side='left')
        self.mode=tk.StringVar(value=self.scene.mode);box=ttk.Combobox(controls,textvariable=self.mode,values=('imu','visual diagnostic'),state='readonly');box.pack(side='left');box.bind('<<ComboboxSelected>>',lambda _:self.refresh())
    def refresh(self):
        self.scene.show_raw=self.raw.get();self.scene.options.geomgroup[3]=int(self.glasses.get());self.scene.mode=self.mode.get();self.scene.smooth=self.smoothing.get();self.scene.contact_physics=self.physics.get();self.scene.set_frame(self.index)
        image=cv2.resize(self.read_video(int(self.scene.z['source_video_frames'][self.index])),(640,480));sim=self.scene.sim
        self.video_window.set_frame(image);self.sim_window.set_frame(cv2.addWeighted(image,.5,sim,.5,0) if self.overlay.get() else sim)
        if self.scene.mode=='imu':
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
            key='visual_cube' if self.scene.mode=='visual diagnostic' else 'world_cube'
            held=int(np.sum(self.scene.filter_states[key][self.index]>=2))
            camera_key='visual_camera' if self.scene.mode=='visual diagnostic' else 'world_camera'
            camera_note='; camera jump held' if self.scene.filter_states[camera_key][self.index]==3 else ''
            confidence+=f' | Smoothed (small motion lag); held cubes {held}/4'+camera_note
        if self.scene.mode!='imu' and self.scene.contact_physics:
            states=self.scene.z['cube_contact_state_'+('smoothed' if self.scene.smooth else 'raw')][self.index]
            confidence+=f' | Rest {np.sum(states==1)}, hand {np.sum(states==2)}, settling {np.sum(states==3)}, uncertain {np.sum(states==4)}'
        glfw.set_window_title(self.mujoco_window.window,'MuJoCo | Test scene | '+self.scene.mode)
        self.update_status(f'Frame {self.index} | native {self.scene.z["source_video_frames"][self.index]} | {self.mode.get()} | '+confidence);self.mujoco_window.draw()
    def close_extra_resources(self):self.scene.renderer.close()

def play(result,index=0,camera_pose="imu"):
    player=Player(result,index,camera_pose);player.root.mainloop()
