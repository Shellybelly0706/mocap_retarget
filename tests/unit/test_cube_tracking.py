"""Object motion must be evidenced by images, without moving the mocap camera."""
import sys
import unittest
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from utils.test_scene.cube_tracking import relative_motion,reconstruct_tracks,CubeTrackingSettings
from utils.neon.real2sim.projection import project


class ImageMotionTests(unittest.TestCase):
    def quads(self,n=50):
        square=np.array([[-5,-5],[5,-5],[5,5],[-5,5]],float)
        base=np.array([square+[100,100],square+[200,100],square+[100,200],square+[200,200]])
        result=[]
        for i in range(n):
            transform=np.array([[1+i*.001,-i*.0005,i*2.],[i*.0005,1+i*.001,-i],[i*.000001,0,1.]])
            result.append(cv2.perspectiveTransform(base.reshape(1,-1,2),transform).reshape(4,4,2))
        return np.array(result)

    def test_common_view_motion_does_not_move_any_cube(self):
        evidence=relative_motion(self.quads())
        self.assertLess(float(np.nanmax(evidence['motion_px'])),.001)

    def test_one_moving_cube_does_not_accuse_its_stationary_references(self):
        quads=self.quads()
        quads[20:,0,:,0]+=np.arange(30)[:,None]*3.
        evidence=relative_motion(quads)
        self.assertGreater(float(np.nanmedian(evidence['motion_px'][30:,0])),15.)
        # Small perspective-fit uncertainty must stay below a meaningful
        # object-motion event; it need not be numerically zero.
        self.assertFalse(np.any((evidence['motion_px'][:,1:]>2.) &
                                (evidence['motion_tag_fraction'][:,1:]>.30)))

    def test_missing_reference_tags_are_unknown_not_stationary_measurements(self):
        quads=self.quads();quads[:,2:]=np.nan
        evidence=relative_motion(quads)
        self.assertTrue(np.isnan(evidence['motion_px']).all())
        self.assertTrue(np.all(evidence['reference_count']==0))


class FixedCameraCubeTests(unittest.TestCase):
    def scene(self,n=90):
        table=np.eye(4);edges=np.array([.05,.05,.07,.07]);poses=np.tile(np.eye(4),(n,4,1,1))
        for j,(x,y) in enumerate([(-.6,.2),(-.4,.2),(-.6,.4),(-.4,.4)]):
            poses[:,j,:3,3]=[x,y,edges[j]/2]
        cameras=np.tile(np.eye(4),(n,1,1));cameras[:,:3,:3]=np.diag([1.,-1.,-1.]);cameras[:,:3,3]=[-.5,.3,1.2]
        matrix=np.array([[800.,0,320],[0,800.,240],[0,0,1.]])
        return np.arange(n)/30,poses,cameras,matrix,table,edges

    def project_quads(self,poses,cameras,matrix,edges):
        q=np.empty((len(poses),4,4,2))
        for i in range(len(poses)):
            for j,e in enumerate(edges):
                points=np.array([[-.015,-.015,e/2+.00003],[.015,-.015,e/2+.00003],[.015,.015,e/2+.00003],[-.015,.015,e/2+.00003]])
                q[i,j]=project(points@poses[i,j,:3,:3].T+poses[i,j,:3,3],cameras[i],matrix)
        return q

    def test_stationary_images_reject_noisy_world_poses_and_single_frame_outlier(self):
        t,truth,camera,k,table,edges=self.scene();q=self.project_quads(truth,camera,k,edges)
        q[20,0,:,0]+=30
        measured=truth.copy();measured[:,:,:3,3]+=np.random.default_rng(42).normal(0,.1,(len(t),4,3))
        before=measured.copy();camera_before=camera.copy()
        out,_,_,events=reconstruct_tracks(t,measured,np.ones((len(t),4),bool),q,camera,k,table,edges,truth[0])
        np.testing.assert_array_equal(out,truth)
        np.testing.assert_array_equal(camera,camera_before);np.testing.assert_array_equal(measured,before)
        self.assertFalse(any(e['event']=='image motion confirmed' for e in events))

    def test_actual_lift_and_tilt_survive_quiet_airborne_frames_and_missing_data(self):
        t,truth,camera,k,table,edges=self.scene(100)
        for i in range(20,50):
            u=(i-20)/29
            truth[i,0,0,3]+=.14*u
            truth[i,0,2,3]+=.16*u
            truth[i,0,:3,:3]=Rotation.from_euler('y',20*u,degrees=True).as_matrix()
        truth[50:,0]=truth[49,0]
        q=self.project_quads(truth,camera,k,edges);valid=np.ones((len(t),4),bool)
        valid[85:95,0]=False;q[85:95,0]=np.nan
        out,states,_,events=reconstruct_tracks(t,truth,valid,q,camera,k,table,edges,truth[0])
        self.assertTrue(any(e['event']=='image motion confirmed' and e['cube']==0 for e in events))
        self.assertGreater(out[-1,0,2,3],.15)
        self.assertGreater(Rotation.from_matrix(out[-1,0,:3,:3]).magnitude(),np.radians(15))
        np.testing.assert_array_equal(out[:,1:],truth[:,1:])
        np.testing.assert_allclose(out[85:95,0],np.broadcast_to(out[85,0],out[85:95,0].shape),atol=1e-12)
        self.assertTrue(np.all(np.linalg.norm(np.diff(out[:,0,:3,3],axis=0),axis=-1)<=1/30+1e-10))


if __name__=='__main__':unittest.main()
