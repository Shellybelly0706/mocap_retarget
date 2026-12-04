import sys,unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from utils.neon.imu_calibration import calibrate_initial_imu
from utils.neon.imu import camera_to_imu
from utils.test_scene.pipeline import fixed_rotation_translation
from utils.neon.real2sim.projection import project

class RegistrationTests(unittest.TestCase):
    def test_moving_initialization_recovers_fixed_registration_and_ignores_later_poses(self):
        n=20;native=Rotation.from_euler('xyz',np.c_[np.linspace(0,20,n),np.linspace(0,10,n),np.linspace(-30,60,n)],degrees=True).as_matrix()
        fixed=Rotation.from_euler('xyz',[3,-2,75],degrees=True).as_matrix();ic=np.eye(4);ic[:3,:3],ic[:3,3]=camera_to_imu()
        wi=np.tile(np.eye(4),(n,1,1));wi[:,:3,:3]=fixed@native;wi[:,:3,3]=np.c_[np.linspace(0,.5,n),np.zeros(n),np.full(n,1.5)]
        wc=wi@ic;wc[10:]=np.nan
        a=calibrate_initial_imu(wc,native,ic,np.arange(n),np.arange(n,dtype='int64')*33333333,frame_limit=10)
        np.testing.assert_allclose(a.rotation_global_from_native_imu_world,fixed,atol=1e-12)
        self.assertTrue(np.all(a.source_video_frames<10))
    def test_position_solve_keeps_supplied_rotation(self):
        k=np.array([[400.,0,320],[0,401.,240],[0,0,1.]])
        wc=np.eye(4);wc[:3,:3]=Rotation.from_euler('xyz',[170,15,20],degrees=True).as_matrix();wc[:3,3]=[.1,-.2,1.2]
        points=np.array([[0,0,0],[-.9,0,0],[-.9,.6,0],[0,.6,0]])
        xy=project(points,wc,k);result=fixed_rotation_translation(points,xy,k,wc[:3,:3])
        np.testing.assert_allclose(result,wc,atol=1e-12)

    def test_tag_pose_with_realistic_distortion_and_table_orientation(self):
        from utils.test_scene.pipeline import tag_camera
        k=np.array([[883.,0,802.],[0,883.,599.],[0,0,1.]])
        distortion=np.array([-.129,.108,.00077,-.00066,.00095,.168,.052,.026])
        world_tag=np.eye(4);world_tag[:3,:3]=np.diag([1.,-1.,-1.])
        camera=np.eye(4);camera[:3,:3]=Rotation.from_euler('xyz',[170,10,20],degrees=True).as_matrix();camera[:3,3]=[.1,-.2,1.]
        h=.015;xyz=np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]])
        points=xyz@world_tag[:3,:3].T
        pixels=project(points,camera,k,distortion)
        solved=tag_camera([dict(id=4,hamming=0,margin=100,corners=pixels)],k,distortion,world_tag)
        np.testing.assert_allclose(solved,camera,atol=1e-6)

    def test_table_assets_and_gravity_match_declared_dimensions(self):
        from utils.avatars.table_scene import validate_table_scene
        result=validate_table_scene()
        self.assertEqual(result['tabletop_m'],[.9,.6])
        self.assertEqual(len(result['cubes']),4)

if __name__=='__main__':unittest.main()
