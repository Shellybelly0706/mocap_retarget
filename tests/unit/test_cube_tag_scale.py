import sys,unittest
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from common.scene.geometry import cube_tag_references
from reconstruction.objects.cube_pose import reconstruct_cubes
from common.camera.projection import project
from common.paths import REPOSITORY_ROOT

class CubeTagScaleTests(unittest.TestCase):
    def test_detector_boundary_on_official_full_print(self):
        from preprocessing.neon.apriltag import AprilTag52Detector
        with AprilTag52Detector() as detector:
            for tag in [0,1,2,3,4]:
                path=REPOSITORY_ROOT/f'assets/background/test_scene/apriltags/tag52_13_{tag:05d}.png'
                image=cv2.imread(str(path),0)
                image=cv2.resize(image,(1000,1000),interpolation=cv2.INTER_NEAREST)
                image=cv2.copyMakeBorder(image,200,200,200,200,cv2.BORDER_CONSTANT,value=255)
                found=next(d for d in detector.detect(image) if d['id']==tag)
                q=np.array(found['corners']);widths=np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)
                np.testing.assert_allclose(widths/1000,.6,atol=.002)

    def test_large_cube_pose_uses_small_print_and_large_height(self):
        refs=cube_tag_references()
        edges=np.array([r['cube_edge_m'] for r in refs])
        np.testing.assert_allclose(edges,[.05,.05,.07,.07])
        camera=np.eye(4);camera[:3,:3]=np.diag([1.,-1.,-1.]);camera[:3,3]=[-.4,.3,1.]
        k=np.array([[800.,0,800.],[0,800.,600.],[0,0,1.]])
        distortion=np.array([-.129,.108,.00077,-.00066,.00095,.168,.052,.026])
        center=np.array([-.3,.2,.035]);world_tag=np.eye(4);world_tag[:3,:3]=np.diag([1.,-1.,-1.]);world_tag[:3,3]=center+[0,0,.03503]
        h=.015;tag_points=np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]])
        pixels=project(tag_points@world_tag[:3,:3].T+world_tag[:3,3],camera,k,distortion)
        ds=[[dict(id=j,hamming=0,margin=100,corners=pixels)] for j in [2,3]]
        poses,raw,valid,_,correction,_=reconstruct_cubes(ds,np.stack([camera,camera]),np.full((2,4,4),np.nan),k,distortion,np.eye(4),edges,boundary_reference=refs)
        for row,tag in enumerate([2,3]):
            self.assertTrue(valid[row,tag]);np.testing.assert_allclose(raw[row,tag,:3,3],center,atol=1e-6)
            self.assertLess(correction[row,tag],1e-6)

if __name__=='__main__':unittest.main()
