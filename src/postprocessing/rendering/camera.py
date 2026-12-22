"""MuJoCo first-person rendering through the calibrated rectified Neon camera."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation


class CameraMatchedRenderer:
    def __init__(self,matrix,size,*,scene_path=None,marker_glasses=False,body_mesh=None,target_layout=None,background="table-cubes-demo"):
        import mujoco
        from common.camera.calibration import SceneCameraCalibration
        from postprocessing.rendering.xml import _expanded_xml
        from postprocessing.rendering.table_scene import TABLE_SCENE_DIR
        if scene_path is not None and Path(scene_path).suffix == '.json':
            from common.scene.assembly import assemble_target_scene
            root = assemble_target_scene(scene_path)
        elif scene_path is not None:
            root = _expanded_xml(scene_path)
        elif background == 'table-cubes-demo':
            root = _expanded_xml(TABLE_SCENE_DIR / 'scene.xml')
        else:
            from postprocessing.rendering.recording_scene import recording_scene_xml
            root = recording_scene_xml(background)
        if target_layout is not None:
            from common.scene.geometry import add_table_targets
            add_table_targets(root,target_layout)
        visual=root.find('visual/global');visual.set('offwidth',str(size[0]));visual.set('offheight',str(size[1]))
        camera_body=ET.SubElement(root.find('worldbody'),'body',name='real2sim_camera_body',mocap='true')
        attributes=SceneCameraCalibration('recording',np.asarray(matrix),np.zeros(8),tuple(size)).mjcf_attributes()
        ET.SubElement(camera_body,'camera',name='real2sim_camera',**attributes)
        if marker_glasses:
            from postprocessing.rendering.glasses import add_marker_glasses
            add_marker_glasses(root)
        self.body_mesh = None
        if body_mesh is not None:
            from postprocessing.rendering.body_mesh import WorldBodyMesh
            self.body_mesh = WorldBodyMesh(body_mesh)
            self.body_mesh.add_to_xml(root)
        self.names=['cube_red_5cm','cube_blue_5cm','cube_red_7cm','cube_blue_7cm'] if background == 'table-cubes-demo' else []
        for name in self.names:
            body=root.find(f".//body[@name='{name}']")
            for joint in list(body.findall('freejoint')):body.remove(joint)
            body.set('mocap','true')
        table_top = root.find(".//geom[@name='table_top']")
        if table_top is not None:
            table_top.set('rgba', '.82 .82 .80 1')
        # Approximate appearance only. Geometry metrics do not depend on these colours.
        floor=root.find(".//geom[@name='floor']")
        floor.attrib.pop('material',None);floor.set('rgba','.24 .42 .29 1')
        self.model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
        self.data=mujoco.MjData(self.model)
        self.camera_id=int(self.model.body('real2sim_camera_body').mocapid[0])
        self.glasses_id=int(self.model.body('neon_glasses').mocapid[0]) if marker_glasses else None
        self.glasses_geoms=np.flatnonzero(self.model.geom_group==3)
        self.glasses_colours=self.model.geom_rgba[self.glasses_geoms].copy()
        self.cube_ids=[int(self.model.body(name).mocapid[0]) for name in self.names]
        self.cube_geoms=[np.flatnonzero(self.model.geom_bodyid==self.model.body(name).id) for name in self.names]
        self.colours=[self.model.geom_rgba[ids].copy() for ids in self.cube_geoms]
        self.table_geom=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,'table_top')
        self.renderer=mujoco.Renderer(self.model,height=size[1],width=size[0])
        self.option=mujoco.MjvOption();self.option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT]=0
        # Glasses are an observer visualization; exclude them from sensor images.
        self.option.geomgroup[3]=0
        # Fitted skin is an observer reference. Its approximate head/face fit
        # must not occlude the calibrated table/cube comparison sensor image.
        self.option.skingroup[4]=0
        self.last_cube=np.full((4,4,4),np.nan)
        self.pixel_matrix=np.asarray(matrix,dtype=float).copy()

    def set_body_frame(self, frame):
        if self.body_mesh is not None:
            self.body_mesh.set_frame(self.model, frame)

    def set_marker_glasses(self, pose):
        """Set CAD world pose directly, independently of the rendered camera."""
        if self.glasses_id is None:return
        valid=pose is not None and np.isfinite(pose).all()
        self.model.geom_rgba[self.glasses_geoms]=self.glasses_colours
        if valid:
            self.data.mocap_pos[self.glasses_id]=pose[:3,3]
            self.data.mocap_quat[self.glasses_id]=Rotation.from_matrix(pose[:3,:3]).as_quat()[[3,0,1,2]]
        else:self.model.geom_rgba[self.glasses_geoms,3]=0

    def set_cube_print_widths(self, widths):
        """Keep old result replay faithful to the scale recorded in its report."""
        widths = np.asarray(widths, float)
        if widths.shape != (4,) or not np.isfinite(widths).all() or np.any(widths <= 0):
            raise ValueError("Expected four positive full printed widths")
        for j, name in enumerate(self.names):
            geom = self.model.geom(f"{name}_apriltag_{j}").id
            self.model.geom_size[geom, :2] = widths[j] / 2

    def render(self,world_camera,cubes=None,*,hold=True,segmentation=True):
        import mujoco
        self.data.mocap_pos[self.camera_id]=world_camera[:3,3]
        gl_rotation=world_camera[:3,:3]@np.diag([1.,-1.,-1.])
        self.data.mocap_quat[self.camera_id]=Rotation.from_matrix(gl_rotation).as_quat()[[3,0,1,2]]
        for j,body in enumerate(self.cube_ids):
            if np.isfinite(cubes[j]).all():self.last_cube[j]=cubes[j]
            pose=cubes[j] if np.isfinite(cubes[j]).all() else self.last_cube[j] if hold else cubes[j]
            self.model.geom_rgba[self.cube_geoms[j]]=self.colours[j]
            if np.isfinite(pose).all():
                self.data.mocap_pos[body]=pose[:3,3]
                self.data.mocap_quat[body]=Rotation.from_matrix(pose[:3,:3]).as_quat()[[3,0,1,2]]
            else:self.model.geom_rgba[self.cube_geoms[j],3]=0
        mujoco.mj_forward(self.model,self.data)
        self.renderer.update_scene(self.data,camera='real2sim_camera',scene_option=self.option)
        from common.camera.projection import raster_camera_matrix
        self.pixel_matrix=raster_camera_matrix(self.renderer.scene,self.renderer.width,self.renderer.height)
        rgb=self.renderer.render().copy()
        if not segmentation:return rgb,None
        self.renderer.enable_segmentation_rendering()
        segmentation=self.renderer.render().copy()
        self.renderer.disable_segmentation_rendering()
        masks=[]
        for ids in self.cube_geoms:
            masks.append(np.isin(segmentation[:,:,0],ids)&(segmentation[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM)))
        return rgb,np.asarray(masks)

    def close(self):self.renderer.close()
