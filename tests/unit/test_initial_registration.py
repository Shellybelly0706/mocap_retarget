import json
import sys,unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from common.camera.projection import project

class RegistrationTests(unittest.TestCase):
    def test_operator_grid_has_specified_origin_spacing_and_order(self):
        layout=json.loads((Path(__file__).resolve().parents[2]/'assets/scenes/trial_scenes/cube_placing/neon3_targets.json').read_text())
        p={k:np.array(v) for k,v in layout['positions_table_m'].items()}
        np.testing.assert_array_equal(p['A'],[-.25,.20,0])
        for a,b in [('C','B'),('B','A'),('F','E'),('E','D')]:
            np.testing.assert_allclose(p[b]-p[a],[.15,0,0],atol=1e-12)
        for a,b in [('C','F'),('B','E'),('A','D')]:
            np.testing.assert_allclose(p[b]-p[a],[0,.15,0],atol=1e-12)

    def test_tag_pose_with_realistic_distortion_and_table_orientation(self):
        from common.camera.tag_pose import tag_camera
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
        from postprocessing.rendering.table_scene import validate_table_scene
        result=validate_table_scene()
        self.assertEqual(result['tabletop_m'],[.9,.6])
        self.assertEqual(len(result['cubes']),4)

if __name__=='__main__':unittest.main()
