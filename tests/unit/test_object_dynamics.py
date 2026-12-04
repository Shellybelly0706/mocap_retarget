import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from utils.neon.real2sim.object_dynamics import reconstruct_object_dynamics,REST,INTERACTION,SETTLING


class ObjectDynamicsTests(unittest.TestCase):
    def data(self,n=90):
        poses=np.tile(np.eye(4),(n,4,1,1))
        poses[:,:,:3,3]=np.array([[-.7,.1,.025],[-.3,.1,.025],[-.7,.4,.035],[-.3,.4,.035]])
        return poses,np.ones((n,4),bool),np.ones((n,4),np.uint8),np.full((n,2,3,3),2.),np.arange(n)/30,np.eye(4),np.array([.05,.05,.07,.07])

    def test_uncontacted_noisy_tags_never_move_or_float(self):
        args=list(self.data());rng=np.random.default_rng(42)
        args[0][1:,:,:3,3]+=rng.normal(0,.035,args[0][1:,:,:3,3].shape)
        original=args[0].copy()
        poses,states,contacts,used,report=reconstruct_object_dynamics(*args)
        np.testing.assert_array_equal(poses,np.broadcast_to(poses[0],poses.shape))
        self.assertTrue(np.all(states==REST));self.assertFalse(used.any())
        self.assertLess(report['maximum_rest_gap_m'],.0001)
        np.testing.assert_array_equal(args[0],original)

    def test_camera_only_image_motion_does_not_activate_nearby_cube(self):
        from utils.neon.real2sim.motion_evidence import ImageObjectMotion
        squares=[np.array([[10+50*j,20],[30+50*j,20],[30+50*j,40],[10+50*j,40]],float) for j in range(4)]
        tracker=ImageObjectMotion(scale=1.)
        tracker.update([dict(id=j,corners=q) for j,q in enumerate(squares)],np.array([0,0,0,1]))
        moved=[dict(id=j,corners=q+[5,3]+([4,0] if j==3 else [0,0])) for j,q in enumerate(squares)]
        motion=tracker.update(moved,np.array([0,0,0,1]))
        np.testing.assert_allclose(motion[:3],0,atol=1e-5)
        self.assertGreater(motion[3],3.9)
        args=list(self.data())
        args[3][:,0]=args[0][:,0,None,:3,3]+[.01,0,.03]
        poses,states,*_=reconstruct_object_dynamics(*args,image_contact=np.ones((90,4),np.int8),image_motion=np.zeros((90,4)))
        self.assertTrue(np.all(states==REST))

    def test_lift_tilt_and_release_settle_without_changing_other_cubes(self):
        args=list(self.data());p=args[0];hands=args[3]
        for f in range(10,45):
            rise=min(.10,(f-10)*.008)
            p[f,0,2,3]=.025+rise
            p[f,0,:3,:3]=Rotation.from_euler('x',min(25,(f-10)*2),degrees=True).as_matrix()
            hands[f,0]=p[f,0,:3,3]+[.01,0,.03]
        p[45:,0,2,3]=.025;p[45:,0,:3,:3]=np.eye(3)
        poses,states,contacts,used,report=reconstruct_object_dynamics(*args)
        self.assertIn(INTERACTION,states[:,0]);self.assertIn(SETTLING,states[:,0])
        self.assertEqual(states[-1,0],REST)
        self.assertGreater(poses[35,0,2,3],.08)
        self.assertLess(poses[35,0,2,2],.99)
        self.assertLess(abs(poses[-1,0,2,3]-.025),.0001)
        for j in [1,2,3]:np.testing.assert_array_equal(poses[:,j],np.broadcast_to(poses[0,j],poses[:,j].shape))


if __name__=='__main__':unittest.main()
