"""The observer CAD optical/IMU frames must follow the reconstructed camera."""
import sys,unittest
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from utils.test_scene.glasses import attach_glasses_to_camera
from utils.neon.imu import camera_to_imu

class GlassesTests(unittest.TestCase):
    def test_cad_frames_follow_selected_optical_pose(self):
        root=ET.fromstring('<mujoco><asset/><worldbody><body name="camera" mocap="true"/></worldbody></mujoco>')
        attach_glasses_to_camera(root,root.find('worldbody/body'))
        model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));data=mujoco.MjData(model)
        ric,tic=camera_to_imu();ic=np.eye(4);ic[:3,:3]=ric;ic[:3,3]=tic
        for angles in [[0,0,0],[170,10,75],[-35,40,-160]]:
            camera=np.eye(4);camera[:3,:3]=Rotation.from_euler('xyz',angles,degrees=True).as_matrix();camera[:3,3]=[.3,-.4,1.5]
            data.mocap_pos[0]=camera[:3,3];data.mocap_quat[0]=Rotation.from_matrix(camera[:3,:3]@np.diag([1.,-1.,-1.])).as_quat()[[3,0,1,2]]
            mujoco.mj_forward(model,data)
            for name,expected in [('neon_scene_camera_optical',camera),('neon_imu',camera@np.linalg.inv(ic))]:
                body=model.body(name).id
                np.testing.assert_allclose(data.xpos[body],expected[:3,3],atol=1e-10)
                np.testing.assert_allclose(data.xmat[body].reshape(3,3),expected[:3,:3],atol=1e-10)
        self.assertEqual(model.nmesh,4)
        self.assertTrue(np.all(model.geom_group==3))
        self.assertTrue(np.all(model.geom_contype==0))

if __name__=='__main__':unittest.main()
