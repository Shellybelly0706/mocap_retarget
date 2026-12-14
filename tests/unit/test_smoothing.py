"""Behavioural regression checks for causal replay filtering and world holds."""
import sys,unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from postprocessing.player.smoothing import smooth_track,CUBE_FILTER,CAMERA_FILTER

class SmoothingTests(unittest.TestCase):
    def poses(self,n):return np.tile(np.eye(4),(n,1,1))
    def test_stationary_noise_reduced_and_missing_target_stays_in_world(self):
        n=100;time=np.arange(n)/30;pose=self.poses(n)
        pose[:,:3,3]=np.random.default_rng(42).normal(0,.006,(n,3))
        valid=np.ones(n,bool);valid[50:80]=False
        # Stored placeholders can follow a camera wildly; missing objects must not.
        pose[50:80,0,3]=np.linspace(1,3,30)
        filtered,_=smooth_track(time,pose,valid,CUBE_FILTER)
        target=pose[49,:3,3]
        distance=np.linalg.norm(filtered[49:80,:3,3]-target,axis=1)
        self.assertTrue(np.all(np.diff(distance)<=1e-12))
        self.assertLess(distance[-1],CUBE_FILTER.deadband_m)
        self.assertLess(np.max(abs(filtered[50:80,:3,3])),.03)
        self.assertLess(np.std(filtered[10:45,:3,3]),np.std(pose[10:45,:3,3])*.6)
    def test_reacquisition_is_bounded_and_isolated_spike_rejected(self):
        pose=self.poses(60);time=np.arange(60)/30;valid=np.ones(60,bool)
        pose[10,0,3]=1
        valid[20:40]=False;pose[40:,0,3]=.25
        filtered,states=smooth_track(time,pose,valid,CUBE_FILTER)
        self.assertEqual(states[10],3);self.assertEqual(filtered[10,0,3],0)
        self.assertEqual(states[40],3)
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(filtered[:,:3,3],axis=0),axis=1)),CUBE_FILTER.max_speed_m_s/30+1e-12)
        self.assertGreater(filtered[-1,0,3],.15)
    def test_rotation_wrap_and_native_quaternion_preservation(self):
        poses=self.poses(30);poses[:,:3,:3]=Rotation.from_euler('z',np.linspace(179,181,30),degrees=True).as_matrix()
        times=np.arange(30)/30;valid=np.ones(30,bool)
        filtered,_=smooth_track(times,poses,valid,CAMERA_FILTER)
        self.assertTrue(np.all(filtered[:,0,0]<-.99))
        native,_=smooth_track(times,poses,valid,CAMERA_FILTER,preserve_rotation=True)
        np.testing.assert_array_equal(native[:,:3,:3],poses[:,:3,:3])
    def test_lift_and_tilt_preserved_while_box_stays_above_table(self):
        poses=self.poses(100);poses[:,:3,:3]=Rotation.from_euler('y',np.linspace(0,30,100),degrees=True).as_matrix()
        poses[:,2,3]=np.linspace(.025,.25,100)
        filtered,_=smooth_track(np.arange(100)/30,poses,np.ones(100,bool),CUBE_FILTER,table=np.eye(4),edge=.07)
        extent=np.abs(filtered[:,2,:3])@np.full(3,.035)
        self.assertGreaterEqual(np.min(filtered[:,2,3]-extent),-1e-10)
        self.assertGreater(filtered[-1,2,3],.2)
        self.assertGreater(Rotation.from_matrix(filtered[-1,:3,:3]).magnitude(),np.radians(20))
    def test_intermittent_reacquisition_finishes_easing_to_accepted_target(self):
        poses=self.poses(60);valid=np.zeros(60,bool);valid[0]=True
        poses[10:,0,3]=.2;valid[10]=True;valid[13]=True
        filtered,states=smooth_track(np.arange(60)/30,poses,valid,CUBE_FILTER)
        self.assertEqual(states[10],3);self.assertEqual(states[13],1)
        self.assertGreater(filtered[-1,0,3],.19)
        self.assertLessEqual(filtered[-1,0,3],.2)

    def test_future_observations_do_not_change_past_display(self):
        time=np.arange(60)/30;pose=self.poses(60);pose[:,0,3]=time*.1;valid=np.ones(60,bool)
        full,_=smooth_track(time,pose,valid,CUBE_FILTER)
        prefix,_=smooth_track(time[:30],pose[:30],valid[:30],CUBE_FILTER)
        np.testing.assert_allclose(full[:30],prefix,atol=1e-12)

if __name__=='__main__':unittest.main()
