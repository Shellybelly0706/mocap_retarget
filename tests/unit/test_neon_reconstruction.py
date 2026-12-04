"""Frame-chain and robust initial-world-calibration regression checks."""
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from utils.neon.imu_calibration import inverse_transform, calibrate_world, calibrate_initial_imu
from utils.neon.cube_reconstruction import prevent_table_penetration


class ImuCalibrationTests(unittest.TestCase):
    def test_world_alignment_recovers_known_transform_with_an_outlier(self):
        native=Rotation.from_euler('xyz',np.arange(30).reshape(10,3)*.035).as_matrix()
        expected=Rotation.from_euler('xyz',[.2,-.1,1.3]).as_matrix()
        visual=expected@native
        visual[-1]=Rotation.from_euler('x',1).as_matrix()@visual[-1]
        result,errors,inliers=calibrate_world(visual,native)
        np.testing.assert_allclose(result,expected,atol=1e-12)
        self.assertFalse(inliers[-1])
        self.assertGreater(errors[-1],50)
        self.assertEqual(int(inliers.sum()),9)

    def test_camera_tag_imu_chain_recovers_synthetic_world_pose(self):
        world_tag=np.eye(4)
        world_tag[:3,:3]=Rotation.from_euler('xyz',[.1,.2,-.6]).as_matrix()
        world_tag[:3,3]=[-.4,.2,.85]
        world_camera=np.eye(4)
        world_camera[:3,:3]=Rotation.from_euler('xyz',[.4,-.2,1.1]).as_matrix()
        world_camera[:3,3]=[-.7,.1,1.5]
        imu_camera=np.eye(4)
        imu_camera[:3,:3]=Rotation.from_euler('x',-102,degrees=True).as_matrix()
        imu_camera[:3,3]=[0,-.0013,-.00662]
        camera_tag=inverse_transform(world_camera)@world_tag
        actual=world_tag@inverse_transform(camera_tag)@inverse_transform(imu_camera)
        expected=world_camera@inverse_transform(imu_camera)
        np.testing.assert_allclose(actual,expected,atol=1e-12)
        np.testing.assert_allclose(actual@inverse_transform(actual),np.eye(4),atol=1e-12)

    def test_insufficient_consistent_calibration_is_rejected(self):
        with self.assertRaises(ValueError):
            calibrate_world(np.eye(3)[None],np.eye(3)[None])

    def test_only_initial_window_contributes_to_calibration(self):
        native=Rotation.from_euler('xyz',np.arange(36).reshape(12,3)*.035).as_matrix()
        expected=Rotation.from_euler('xyz',[.2,-.1,1.3]).as_matrix()
        cameras=np.tile(np.eye(4),(12,1,1))
        cameras[:,:3,:3]=expected@native
        cameras[:,:3,3]=[.3,-.4,1.5]
        # Later tag poses are deliberately contradictory and must be ignored.
        cameras[6:,:3,:3]=Rotation.from_euler('x',2).as_matrix()
        cameras[6:,:3,3]=100
        frames=np.arange(100,112)
        stamps=np.arange(12,dtype=np.int64)*33333333+1796389568427000000
        result=calibrate_initial_imu(cameras,native,np.eye(4),frames,stamps,frame_limit=6)
        np.testing.assert_allclose(result.rotation_global_from_native_imu_world,expected,atol=1e-12)
        np.testing.assert_allclose(result.initial_imu_position_global_m,[.3,-.4,1.5],atol=1e-12)
        np.testing.assert_array_equal(result.source_video_frames,frames[:6])
        np.testing.assert_array_equal(result.source_timestamps_ns,stamps[:6])
        self.assertFalse(result.to_dict()['head_attachment_used'])
        self.assertFalse(result.to_dict()['table_tag_used_after_initial_calibration'])

    def test_support_uses_rotated_cube_lowest_vertex_and_keeps_raw_pose(self):
        table=np.eye(4)
        pose=np.eye(4)
        pose[:3,:3]=Rotation.from_euler('x',45,degrees=True).as_matrix()
        pose[:3,3]=[-.4,.3,.03]
        raw=pose.copy()
        adjusted,correction,valid=prevent_table_penetration(pose,.05,table)
        self.assertTrue(valid)
        self.assertGreater(correction,0)
        vertices=np.array([[x,y,z] for x in [-.025,.025] for y in [-.025,.025] for z in [-.025,.025]])
        world=vertices@adjusted[:3,:3].T+adjusted[:3,3]
        self.assertGreaterEqual(float(world[:,2].min()),0)
        np.testing.assert_array_equal(pose,raw)

    def test_large_penetration_is_rejected(self):
        pose=np.eye(4);pose[:3,3]=[-.4,.3,-.2]
        _,_,valid=prevent_table_penetration(pose,.07,np.eye(4))
        self.assertFalse(valid)

    def test_lifting_and_tilting_are_preserved(self):
        pose=np.eye(4)
        pose[:3,:3]=Rotation.from_euler('xyz',[35,20,60],degrees=True).as_matrix()
        pose[:3,3]=[-.4,.3,.4]
        adjusted,correction,valid=prevent_table_penetration(pose,.07,np.eye(4),max_correction=np.inf,plane_extends=True)
        self.assertTrue(valid)
        self.assertEqual(correction,0)
        np.testing.assert_array_equal(adjusted,pose)


if __name__=='__main__':unittest.main()
