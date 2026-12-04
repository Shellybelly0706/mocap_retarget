"""Contact replay must keep resting objects still and allow observed manipulation."""
import sys,unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from utils.avatars.table_scene import load_table_reference
from utils.test_scene.contact_physics import simulate_contact_replay,resting_pose,fit_resting_segments

class ContactPhysicsTests(unittest.TestCase):
    def inputs(self,n=150):
        table=np.asarray(load_table_reference()['T_global_from_table']);edges=np.array([.05,.05,.07,.07])
        poses=np.tile(table,(n,4,1,1))
        for j,(x,y) in enumerate([(-.2,.2),(-.4,.2),(-.2,.4),(-.4,.4)]):
            poses[:,j,:3,3]=table[:3,3]+table[:3,:3]@np.array([x,y,edges[j]/2])
        return np.arange(n)/30,poses,np.zeros((n,4)),np.ones((n,4),bool),np.ones((n,4),bool),table,edges
    def gap(self,poses,table,edges):
        return np.einsum('j,nkj->nk',table[:3,2],poses[:,:,:3,3]-table[:3,3])-np.abs(np.einsum('j,nkjl->nkl',table[:3,2],poses[:,:,:3,:3])).sum(-1)*edges/2
    def test_rest_ignores_noisy_targets_and_missing_placeholders(self):
        args=list(self.inputs());rng=np.random.default_rng(42);args[1][:,:,:3,3]+=rng.normal(0,.01,args[1][:,:,:3,3].shape)
        args[4][50:]=False;args[3][50:]=False;args[1][50:,:,0,3]+=1
        poses,states=simulate_contact_replay(*args)
        self.assertTrue(np.all(states==1));np.testing.assert_allclose(poses,np.broadcast_to(poses[0],poses.shape),atol=1e-12)
        np.testing.assert_allclose(self.gap(poses,args[5],args[6]),0,atol=1e-12)
    def test_hand_lift_tilt_and_gravity_release(self):
        args=list(self.inputs());table=args[5];args[2][10:50,0]=1
        args[1][10:50,0,:3,3]+=table[:3,2]*.08
        args[1][10:50,0,:3,:3]=table[:3,:3]@Rotation.from_euler('y',20,degrees=True).as_matrix()
        poses,states=simulate_contact_replay(*args);gap=self.gap(poses,table,args[6])
        self.assertEqual(states[40,0],2);self.assertGreater(gap[40,0],.05)
        self.assertGreater(Rotation.from_matrix(table[:3,:3].T@poses[40,0,:3,:3]).magnitude(),.3)
        self.assertTrue(np.any(states[:,0]==3));self.assertEqual(states[-1,0],1)
        self.assertLess(abs(gap[-1,0]),1e-10)
        np.testing.assert_array_equal(poses[-10:,0],np.broadcast_to(poses[-1,0],poses[-10:,0].shape))
    def test_supported_pose_stays_on_observed_centre_ray(self):
        pose=np.eye(4);pose[:3,3]=[.2,.1,.2];camera=np.eye(4);camera[:3,3]=[0,0,1.]
        result=resting_pose(pose,np.eye(4),.05,camera)
        self.assertAlmostEqual(result[2,3],.025)
        np.testing.assert_allclose(np.cross(result[:3,3]-camera[:3,3],pose[:3,3]-camera[:3,3]),0,atol=1e-12)
        self.assertGreater(result[0,3],pose[0,3])

    def test_offline_rest_fit_prefers_anchored_camera_frames(self):
        times,poses,scores,visible,observed,table,edges=self.inputs(30)
        measurements=poses.copy();measurements[5:,:,:3,3]+=table[:3,0]*.15
        cameras=np.tile(table,(30,1,1));cameras[:,:3,3]+=table[:3,2]
        anchor=np.arange(30)<5;states=np.ones((30,4),np.uint8)
        result,fits=fit_resting_segments(poses,states,measurements,observed,cameras,table,edges,anchor)
        np.testing.assert_allclose(result,poses,atol=1e-12)
        self.assertTrue(all(f['full_outline_anchors'] for f in fits))
        self.assertTrue(all(f['observations']==5 for f in fits))

    def test_occluded_hand_object_holds_without_state_chatter(self):
        args=list(self.inputs());args[2][10:,0]=1;args[4][20:,0]=False;args[3][20:,0]=False
        args[1][10:,0,:3,3]+=args[5][:3,2]*.08
        poses,states=simulate_contact_replay(*args)
        self.assertTrue(np.all(states[35:,0]==4));np.testing.assert_array_equal(poses[35:,0],np.broadcast_to(poses[35,0],poses[35:,0].shape))

if __name__=='__main__':unittest.main()
