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
from utils.avatars.table_scene import inspection_camera,add_table_frame

class Scene:
    def __init__(self,result):
        self.result=Path(result);self.report=json.loads((self.result/'report.json').read_text());self.z=np.load(self.result/'poses.npz');self.frame=0
        self.view=RectifiedView(load_recording_camera_calibration(Path(self.report['recording'])))
        self.renderer=CameraMatchedRenderer(self.view.matrix,self.view.size);self.model=self.renderer.model;self.data=self.renderer.data
        mujoco.mj_forward(self.model,self.data);self.camera=inspection_camera(self.model,self.data);self.options=mujoco.MjvOption();self.label='Test scene | Initial tag + native IMU';self.show_raw=True;self.show_axes=True;self.mode='imu'
    def set_frame(self,i):
        self.frame=i;key='world_camera' if self.mode=='imu' else 'visual_camera';cube='world_cube' if self.mode=='imu' else 'visual_cube'
        pose=self.z[key][i]
        if np.isfinite(pose).all():
            rgb,_=self.renderer.render(pose,self.z[cube][i],hold=False,segmentation=False);self.sim=self.view.raw_image(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        else:self.sim=np.zeros((480,640,3),np.uint8)
    def add_overlay(self,scene):
        add_table_frame(scene,self.model,self.data)
        key='world_cube' if self.mode=='imu' else 'visual_cube'
        camera_key='world_camera' if self.mode=='imu' else 'visual_camera'
        for pose in [*self.z[key][self.frame],self.z[camera_key][self.frame]]:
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
    def __init__(self,result,index=0):
        scene=Scene(result);times=(scene.z['timestamp_ns']-scene.z['timestamp_ns'][0])/1e9
        super().__init__(scene,scene.report['video'],times,title='chi_testing',description='Table / cubes / original head markers | independent visual diagnostic available',index=index)
    def build_extra_windows(self,w,h):
        self.sim_window=VideoWindow(self._key,self.mujoco_window.window,w,h);glfw.set_window_title(self.sim_window.window,'Simulated Neon camera');glfw.set_window_pos(self.sim_window.window,2*w+60,35);self.extra_windows.append(self.sim_window)
    def build_display_controls(self,controls):
        self.raw=tk.BooleanVar(value=True);ttk.Checkbutton(controls,text='Raw markers',variable=self.raw,command=self.refresh).pack(side='left')
        self.overlay=tk.BooleanVar(value=False);ttk.Checkbutton(controls,text='Real/sim overlay',variable=self.overlay,command=self.refresh).pack(side='left')
        self.mode=tk.StringVar(value='imu');box=ttk.Combobox(controls,textvariable=self.mode,values=('imu','visual diagnostic'),state='readonly');box.pack(side='left');box.bind('<<ComboboxSelected>>',lambda _:self.refresh())
    def refresh(self):
        self.scene.show_raw=self.raw.get();self.scene.mode=self.mode.get();self.scene.set_frame(self.index)
        image=cv2.resize(self.read_video(int(self.scene.z['source_video_frames'][self.index])),(640,480));sim=self.scene.sim
        self.video_window.set_frame(image);self.sim_window.set_frame(cv2.addWeighted(image,.5,sim,.5,0) if self.overlay.get() else sim)
        self.update_status(f'Frame {self.index} | native {self.scene.z["source_video_frames"][self.index]} | {self.mode.get()} | '+self.scene.report['validation_status']);self.mujoco_window.draw()
    def close_extra_resources(self):self.scene.renderer.close()

def play(result,index=0):
    player=Player(result,index);player.root.mainloop()
