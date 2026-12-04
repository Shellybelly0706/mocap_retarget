"""Live first-person table/cube view using the exact current compiled poses."""
from pathlib import Path
import numpy as np
from .projection import RectifiedView
from .rendering import CameraMatchedRenderer


class LiveNeonCameraView:
    """Independent observer controls never affect this sensor-mounted camera.

    The tracked table/cubes are rendered without diagnostic markers, CAD glasses
    or the approximate SMPL-X skin. Original Neon distortion is applied once.
    """
    def __init__(self,scene,size=(640,480)):
        from utils.neon.camera import load_recording_camera_calibration
        from utils.neon.imu import camera_to_imu
        self.scene=scene
        self.view=RectifiedView(load_recording_camera_calibration(Path(scene.report['recording'])),size)
        self.renderer=CameraMatchedRenderer(self.view.matrix,size)
        self.imu_from_camera=np.eye(4)
        self.imu_from_camera[:3,:3],self.imu_from_camera[:3,3]=camera_to_imu()
        self.last_source_frame=None
        self.last_camera_pose=None
        self.last_cube_poses=None

    def render(self):
        import cv2
        scene=self.scene;frame=scene.frame
        self.last_source_frame=int(scene.source_frames[frame])
        if not scene.position_observed:
            image=np.zeros((self.view.size[1],self.view.size[0],3),np.uint8)
            cv2.putText(image,'Camera position unavailable',(15,35),0,.6,(255,255,255),1)
            return image
        imu=np.eye(4);imu[:3,3]=scene.data.body('neon_imu').xpos
        imu[:3,:3]=scene.data.body('neon_imu').xmat.reshape(3,3)
        camera=imu@self.imu_from_camera
        cubes=np.full((4,4,4),np.nan)
        for j,name in enumerate(scene.cube_names):
            if not np.any(scene.model.geom_rgba[scene.cube_geoms[j],3]>0):continue
            body=scene.data.body(name)
            cubes[j]=np.eye(4);cubes[j,:3,3]=body.xpos;cubes[j,:3,:3]=body.xmat.reshape(3,3)
        self.last_camera_pose=camera.copy();self.last_cube_poses=cubes.copy()
        # Match the tabletop appearance of the current observer scene.
        self.renderer.model.geom_rgba[self.renderer.table_geom]=scene.model.geom_rgba[scene.model.geom('table_top').id]
        rgb,_=self.renderer.render(camera,cubes,hold=False,segmentation=False)
        image=self.view.raw_image(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        return image

    def close(self):self.renderer.close()
