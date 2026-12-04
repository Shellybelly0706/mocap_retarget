"""Measured head/Neon mounting, initial-window isolation and IMU-only rotation."""
import sys
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from utils.neon.head_calibration import calibrate_head_mount
from utils.neon.head_reconstruction import initial_tag_camera_poses
from utils.neon.imu_calibration import inverse_transform


class HeadMountCalibrationTests(unittest.TestCase):
    def fixture(self):
        n=60
        head=np.tile(np.eye(4),(n,1,1))
        head[:,:3,:3]=Rotation.from_euler('xyz',np.column_stack([
            np.linspace(0,.3,n),np.linspace(-.2,.1,n),np.linspace(0,1.4,n)])).as_matrix()
        head[:,:3,3]=np.column_stack([np.linspace(-.8,-.4,n),np.linspace(.1,.6,n),np.full(n,1.5)])
        mount=np.eye(4);mount[:3,:3]=Rotation.from_euler('xyz',[.2,-.3,.8]).as_matrix()
        mount[:3,3]=[-.1,.05,.07]
        imu=head@mount
        return head,imu,mount,np.arange(150,210),np.arange(n,dtype=np.int64)*33333333+1796396600000000000

    def test_recovers_moving_head_mount_and_rejects_bad_initial_pose(self):
        head,imu,expected,frames,stamps=self.fixture()
        imu[4,:3,3]+=[.3,.4,.5]
        imu[4,:3,:3]=Rotation.from_euler('z',1).as_matrix()@imu[4,:3,:3]
        result=calibrate_head_mount(head,imu,frames,stamps,frame_limit=12)
        np.testing.assert_allclose(result.transform_head_from_imu,expected,atol=1e-12)
        self.assertFalse(result.inliers[4])
        self.assertTrue(np.all(result.source_video_frames<162))

    def test_future_poses_cannot_change_calibration(self):
        head,imu,_,frames,stamps=self.fixture()
        before=calibrate_head_mount(head,imu,frames,stamps,frame_limit=12)
        imu[12:]=np.nan;head[12:]=np.nan
        after=calibrate_head_mount(head,imu,frames,stamps,frame_limit=12)
        np.testing.assert_array_equal(before.transform_head_from_imu,after.transform_head_from_imu)
        np.testing.assert_array_equal(before.inliers,after.inliers)

    def test_head_rotates_lever_arm_but_never_sensor_orientation(self):
        head,imu,mount,frames,stamps=self.fixture()
        result=calibrate_head_mount(head,imu,frames,stamps,frame_limit=12)
        independent_imu=Rotation.from_euler('xyz',np.tile([.5,-.4,1.8],(len(head),1))).as_matrix()
        poses,valid=result.apply(head,independent_imu)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(poses[:,:3,:3],independent_imu,atol=1e-12)
        np.testing.assert_allclose(poses[:,:3,3],head[:,:3,3]+head[:,:3,:3]@mount[:3,3],atol=1e-12)
        head[20]=np.nan
        poses,valid=result.apply(head,independent_imu)
        self.assertFalse(valid[20]);self.assertTrue(np.isnan(poses[20]).all())

    def test_initial_tag_pnp_uses_distortion_and_never_reads_later_tags(self):
        import cv2
        k=np.array([[883.,0,802.],[0,883.,599.],[0,0,1.]])
        d=np.array([-.129,.108,.0008,-.0007,.001,.169,.052,.027])
        points=np.array([[-.015,.015,0],[.015,.015,0],[.015,-.015,0],[-.015,-.015,0]])
        world_tag=np.eye(4);world_tag[:3,:3]=np.diag([1.,-1.,-1.]);world_tag[:3,3]=[-.5,.1,.86]
        expected=[];detections={}
        frames=np.array([150,151,152,153,154])
        for i in range(3):
            rv=np.array([.15,-.1,.05+i*.02]);tv=np.array([.2+i*.02,.25,.6])
            pixels=cv2.projectPoints(points,rv,tv,k,d)[0].reshape(4,2)
            ct=np.eye(4);ct[:3,:3]=cv2.Rodrigues(rv)[0];ct[:3,3]=tv
            expected.append(world_tag@inverse_transform(ct))
            detections[frames[i]]=[{'id':4,'hamming':0,'margin':100,'corners':pixels.tolist()}]
        class InitialOnly:
            def __getitem__(self,frame):
                if frame>=153:raise AssertionError('Accessed a table tag after calibration')
                return detections[frame]
        poses,errors=initial_tag_camera_poses(InitialOnly(),frames,k,d,world_tag,frame_limit=3)
        np.testing.assert_allclose(poses[:3],expected,atol=1e-8)
        self.assertTrue(np.isnan(poses[3:]).all())
        self.assertLess(float(np.max(errors[:3])),1e-7)

    def test_later_observations_cannot_rescue_missing_initial_calibration(self):
        head,imu,_,frames,stamps=self.fixture()
        imu[:12]=np.nan
        with self.assertRaisesRegex(ValueError,'simultaneous initial'):
            calibrate_head_mount(head,imu,frames,stamps,frame_limit=12)


if __name__=='__main__':unittest.main()
