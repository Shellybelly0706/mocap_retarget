"""Shared processing stages must be used by raw runs, adapters and renderers."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from reconstruction.objects.processing import tracking_layer
from common.camera.calibration import SceneCameraCalibration
from common.camera.mount import mount_reference
from preprocessing.markers.mount import reconstruct_marker_poses
from reconstruction.camera.mounted import finalize_mounted_motion


class SharedProcessingTests(unittest.TestCase):
    def test_table_status_reports_coverage_without_a_pixel_cutoff(self):
        from postprocessing.scene import _table_status
        self.assertEqual(_table_status(dict(count=0, median=None)), 'NO_OBSERVATIONS')
        for median in (1., 5., 6.41, 50.):
            self.assertEqual(_table_status(dict(count=294, median=median)), 'MEASURED')

    def inputs(self):
        n=35
        poses=np.tile(np.eye(4),(n,4,1,1))
        poses[:,:,:3,3]=[[[-.6,.2,.025],[-.4,.2,.025],[-.6,.4,.035],[-.4,.4,.035]]]
        cameras=np.tile(np.eye(4),(n,1,1))
        arrays=dict(timestamp_ns=np.arange(n,dtype=np.int64)*33333333,
            calibrated_camera=cameras,mocap_cube_raw=poses.copy(),mocap_cube_valid=np.ones((n,4),bool),
            mocap_cube_rgb_sources=np.ones((n,4),np.uint8),cube_initial_pose=poses[0].copy())
        square=np.array([[-5,-5],[5,-5],[5,5],[-5,5]])
        detections=[[dict(id=j,hamming=0,margin=60.,corners=(square+[150+(j%2)*100,150+(j//2)*100]).tolist()) for j in range(4)] for _ in range(n)]
        calibration=SceneCameraCalibration('test',np.array([[200.,0,320],[0,200.,240],[0,0,1.]]),np.zeros(8),(640,480))
        return arrays,detections,calibration

    def test_shared_stage_preserves_all_inputs_and_source_camera(self):
        arrays,detections,calibration=self.inputs();before={k:v.copy() for k,v in arrays.items()}
        additions,report=tracking_layer(arrays,detections,calibration,np.eye(4),[.05,.05,.07,.07])
        for key in before:np.testing.assert_array_equal(arrays[key],before[key],err_msg=key)
        np.testing.assert_array_equal(additions['mocap_cube_tracking'],arrays['mocap_cube_raw'])
        self.assertFalse(report['contact_mask_used'])
        self.assertEqual(report['camera_array_sha256'],hashlib.sha256(arrays['calibrated_camera'].tobytes()).hexdigest())

    def test_shared_stage_rejects_camera_writes(self):
        arrays,detections,calibration=self.inputs()
        def illegal_write(times,measurements,valid,quads,cameras,*args):
            cameras[0,0,3]=100
        with patch('reconstruction.objects.processing.reconstruct_tracks',side_effect=illegal_write):
            with self.assertRaises(ValueError):
                tracking_layer(arrays,detections,calibration,np.eye(4),[.05,.05,.07,.07])
        self.assertEqual(arrays['calibrated_camera'][0,0,3],0)

    def test_mount_only_input_cannot_drive_cube_tracking(self):
        arrays, detections, calibration = self.inputs()
        arrays['mocap_camera'] = arrays.pop('calibrated_camera')
        with self.assertRaisesRegex(ValueError, 'vision_calibration'):
            tracking_layer(arrays, detections, calibration, np.eye(4), [.05,.05,.07,.07])

    def test_raw_gap_policy_preserves_valid_poses_and_excludes_deformed_triplets(self):
        _,reference,camera=mount_reference()
        poses=np.tile(np.eye(4),(8,1,1));poses[:,:3,:3]=Rotation.from_euler('z',np.arange(8)*3,degrees=True).as_matrix()
        poses[:,:3,3]=np.c_[np.arange(8)*.01,np.zeros(8),np.ones(8)*1.5]
        solved=np.einsum('nij,mj->nmi',poses[:,:3,:3],reference[[2,0,1]])+poses[:,None,:3,3]
        measured_points=solved.copy()
        measured_points[4]=np.nan
        measured_points[5,0]+=[.025,0,0]
        # Motive can return a geometrically rigid but incorrect solve for a bad raw triplet.
        solved[5]=solved[5]@Rotation.from_euler('y',25,degrees=True).as_matrix().T
        mounted,report=reconstruct_marker_poses(solved,['M1','M2','M3'],point_group='Rigid Body Marker')
        measured,_=reconstruct_marker_poses(measured_points,['M1','M2','M3'])
        original_points=measured_points.copy()
        local_head=np.array([[0,.12,0],[.03,.08,.04],[-.02,.08,.01]])
        heads=np.einsum('nij,mj->nmi',poses[:,:3,:3],local_head)+poses[:,None,:3,3]
        result,summary=finalize_mounted_motion(
            mounted,measured_points,['S:HeadTop','S:HeadFront','S:HeadSide'],heads,
            np.arange(8)*33333333,report['marker_mapping'],measured_valid=measured['mocap_pose_valid'])
        supported=measured['mocap_pose_valid']
        self.assertTrue(mounted['mocap_pose_valid'][5])
        self.assertTrue(measured['mocap_marker_valid'][5].all())
        np.testing.assert_array_equal(result['mocap_glasses'][supported],mounted['mocap_glasses'][supported])
        np.testing.assert_array_equal(result['mocap_camera'][supported],mounted['mocap_camera'][supported])
        np.testing.assert_array_equal(result['motive_camera_original'],mounted['mocap_camera'])
        np.testing.assert_array_equal(measured_points,original_points)
        np.testing.assert_allclose(result['mocap_camera'],poses@camera,atol=1e-12)
        np.testing.assert_array_equal(result['mocap_pose_source_code'],[3,3,3,3,4,4,3,3])
        self.assertEqual(summary['rejected_complete_geometry_rows'],[5])
        self.assertFalse(summary['body_used']);self.assertFalse(summary['visual_camera_used'])

    def test_fusion_rebuilds_derived_tracks_instead_of_copying_them(self):
        from pipeline.rebuild_objects import run_fusion
        n=2;poses=np.tile(np.eye(4),(n,4,1,1));camera=np.tile(np.eye(4),(n,1,1))
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'source';source.mkdir();out=Path(folder)/'out'
            np.savez(source/'poses.npz',calibrated_camera=camera,mocap_cube=poses,
                mocap_cube_tracking=poses*99,mocap_cube_contact_raw=poses*88,
                cube_tracking_motion_px=np.ones((n,4))*77,
                source_video_frames=np.arange(n),cube_initial_pose=poses[0])
            (source/'report.json').write_text(json.dumps(dict(recording='unused',video='unused',vision_calibration={},contact_replay={'stale':True})))
            (source/'detections.json').write_text('[[],[]]')
            calibration=SceneCameraCalibration('test',np.eye(3),np.zeros(8))
            def fresh_stage(z,*args):
                self.assertNotIn('mocap_cube_tracking',z)
                self.assertNotIn('mocap_cube_contact_raw',z)
                self.assertNotIn('cube_tracking_motion_px',z)
                return {'mocap_cube_tracking':poses*3},{'fresh':True}
            reconstructed=(poses,poses,np.ones((n,4),bool),np.zeros((n,4)),np.zeros((n,4)),{})
            with patch('pipeline.rebuild_objects.fuse_tag_observations',return_value=([[],[]],np.ones((n,4),np.uint8),np.ones((n,4)))), \
                 patch('pipeline.rebuild_objects.load_recording_camera_calibration',return_value=calibration), \
                 patch('pipeline.rebuild_objects.load_table_reference',return_value={'T_global_from_table':np.eye(4).tolist()}), \
                 patch('pipeline.rebuild_objects.cube_tag_references',return_value=[{'cube_edge_m':.05}]*4), \
                 patch('pipeline.rebuild_objects.reconstruct_cubes',return_value=reconstructed), \
                 patch('reconstruction.objects.processing.tracking_layer',side_effect=fresh_stage):
                run_fusion(source,out)
            with np.load(out/'poses.npz') as z:np.testing.assert_array_equal(z['mocap_cube_tracking'],poses*3)
            with np.load(source/'poses.npz') as z:np.testing.assert_array_equal(z['mocap_cube_tracking'],poses*99)
            self.assertNotIn('contact_replay',json.loads((out/'report.json').read_text()))


RUN = os.environ.get('MOCAP_RECONSTRUCTION_RUN')
REFERENCE = Path(os.environ['MOCAP_REFERENCE_SCENE']) if 'MOCAP_REFERENCE_SCENE' in os.environ else None


@unittest.skipUnless(RUN and REFERENCE and (REFERENCE / 'poses.npz').is_file(), 'requires a fresh local Neon 3 raw run')
class RawRecordingPipelineTests(unittest.TestCase):
    def test_stage_outputs_match_the_reference_trajectories(self):
        folder = Path(RUN)
        with np.load(folder/'scene/poses.npz') as fresh, np.load(REFERENCE/'poses.npz') as reference:
            for key in ('calibrated_camera', 'calibrated_glasses', 'mocap_camera', 'mocap_glasses',
                        'timestamp_ns', 'source_video_frames', 'mocap_raw_markers', 'mocap_raw_marker_valid', 'imu_native'):
                np.testing.assert_array_equal(fresh[key], reference[key], err_msg=key)
            # Kalman has a different reference policy now. Recompute from raw data
            # and compare it to the exported estimates, including the backward prefix.
            from preprocessing.recording import prepare_recording
            from reconstruction.camera.trajectories import sensor_diagnostics
            inputs = prepare_recording(ROOT/'data/1210/Neon/3', folder/'aligned', kalman_fusion=True)
            rebuilt, _ = sensor_diagnostics(inputs)
            for key in ('kalman_camera', 'kalman_glasses', 'world_camera', 'imu_reference_used',
                        'mount_reference_valid', 'kalman_head_estimate'):
                np.testing.assert_array_equal(fresh[key], rebuilt[key], err_msg=key)
            self.assertFalse(fresh['imu_reference_used'][:30].any())
            self.assertEqual(int(fresh['imu_reference_used'].sum()), 30)
            np.testing.assert_array_equal(fresh['wear_registration_inlier'],
                                          np.isin(fresh['source_video_frames'], [512, 883]))
            camera_hash = hashlib.sha256(fresh['calibrated_camera'].tobytes()).hexdigest()
            self.assertEqual(fresh['source_video_frames'][fresh['imu_reference_used']][0], 286)
        report = json.loads((folder/'scene/report.json').read_text())
        self.assertEqual(list(report['processing_pipeline']['stages']), ['preprocessing', 'reconstruction', 'postprocessing'])
        self.assertEqual(report['default_camera_pose'], 'vision_calibration')
        self.assertEqual(report['available_camera_modes'], ['vision_calibration'])
        self.assertEqual(report['object_tracking']['camera_array_sha256'], camera_hash)
        self.assertFalse(report['object_tracking']['contact_mask_used'])
        self.assertGreaterEqual(sum(event['event'] == 'image motion confirmed' for event in report['object_tracking']['events']), 4)
        self.assertFalse((folder/'INCOMPLETE').exists())


if __name__=='__main__':unittest.main()
