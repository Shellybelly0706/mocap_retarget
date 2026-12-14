"""Marker glasses remain independent of every camera estimate."""
import sys,unittest
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from postprocessing.rendering.glasses import add_marker_glasses

class GlassesTests(unittest.TestCase):
    def test_marker_world_pose_is_independent_of_camera_and_head(self):
        root=ET.fromstring('<mujoco><asset/><worldbody><body name="camera" mocap="true"/><body name="head" mocap="true"/></worldbody></mujoco>')
        add_marker_glasses(root)
        model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));data=mujoco.MjData(model)
        glasses=model.body('neon_glasses');gid=int(glasses.mocapid[0])
        self.assertEqual(int(glasses.parentid[0]),0)
        pose=np.eye(4);pose[:3,:3]=Rotation.from_euler('xyz',[10,-20,35],degrees=True).as_matrix();pose[:3,3]=[.3,-.4,1.5]
        data.mocap_pos[gid]=pose[:3,3];data.mocap_quat[gid]=Rotation.from_matrix(pose[:3,:3]).as_quat()[[3,0,1,2]]
        for angles in [[0,0,0],[170,10,75],[-35,40,-160]]:
            for name in ('camera','head'):
                mid=int(model.body(name).mocapid[0]);data.mocap_pos[mid]=np.asarray(angles)/100
                data.mocap_quat[mid]=Rotation.from_euler('xyz',angles,degrees=True).as_quat()[[3,0,1,2]]
            mujoco.mj_forward(model,data)
            np.testing.assert_allclose(data.xpos[glasses.id],pose[:3,3],atol=1e-10)
            np.testing.assert_allclose(data.xmat[glasses.id].reshape(3,3),pose[:3,:3],atol=1e-10)
        self.assertTrue(np.all(model.geom_group==3))
        self.assertTrue(np.all(model.geom_contype==0))

if __name__=='__main__':unittest.main()
