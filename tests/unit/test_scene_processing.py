"""Shared processing stages must be used by raw runs, adapters and renderers."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from utils.test_scene.cube_processing import tracking_layer,mocap_cube_layer
from utils.neon.camera import SceneCameraCalibration
from utils.neon.marker_pose import mount_reference,reconstruct_marker_poses,finalize_mounted_motion


class SharedProcessingTests(unittest.TestCase):
    def inputs(self):
        n=35
        poses=np.tile(np.eye(4),(n,4,1,1))
        poses[:,:,:3,3]=[[[-.6,.2,.025],[-.4,.2,.025],[-.6,.4,.035],[-.4,.4,.035]]]
        cameras=np.tile(np.eye(4),(n,1,1))
        arrays=dict(timestamp_ns=np.arange(n,dtype=np.int64)*33333333,
            mocap_camera=cameras,mocap_cube_raw=poses.copy(),mocap_cube_valid=np.ones((n,4),bool),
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
        self.assertEqual(report['camera_array_sha256'],hashlib.sha256(arrays['mocap_camera'].tobytes()).hexdigest())

    def test_shared_stage_rejects_camera_writes(self):
        arrays,detections,calibration=self.inputs()
        def illegal_write(times,measurements,valid,quads,cameras,*args):
            cameras[0,0,3]=100
        with patch('utils.test_scene.cube_processing.reconstruct_tracks',side_effect=illegal_write):
            with self.assertRaises(ValueError):
                tracking_layer(arrays,detections,calibration,np.eye(4),[.05,.05,.07,.07])
        self.assertEqual(arrays['mocap_camera'][0,0,3],0)

    def test_render_selection_prefers_processed_tracks_over_stale_contact_cache(self):
        raw=np.full((2,4,4,4),1.);contact=raw*2;tracked=raw*3
        arrays=dict(mocap_cube=raw,mocap_cube_contact_raw=contact,mocap_cube_tracking=tracked)
        selected,label=mocap_cube_layer(arrays,tracking=True,contact=True)
        self.assertIs(selected,tracked);self.assertIn('image-evidence',label)
        self.assertIs(mocap_cube_layer(arrays,tracking=False,contact=False)[0],raw)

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
        from utils.test_scene.fusion import run_fusion
        n=2;poses=np.tile(np.eye(4),(n,4,1,1));camera=np.tile(np.eye(4),(n,1,1))
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'source';source.mkdir();out=Path(folder)/'out'
            np.savez(source/'poses.npz',mocap_camera=camera,mocap_cube=poses,
                mocap_cube_tracking=poses*99,mocap_cube_contact_raw=poses*88,
                cube_tracking_motion_px=np.ones((n,4))*77,
                source_video_frames=np.arange(n),cube_initial_pose=poses[0])
            (source/'report.json').write_text(json.dumps(dict(recording='unused',video='unused',contact_replay={'stale':True})))
            (source/'detections.json').write_text('[[],[]]')
            calibration=SceneCameraCalibration('test',np.eye(3),np.zeros(8))
            def fresh_stage(z,*args):
                self.assertNotIn('mocap_cube_tracking',z)
                self.assertNotIn('mocap_cube_contact_raw',z)
                self.assertNotIn('cube_tracking_motion_px',z)
                return {'mocap_cube_tracking':poses*3},{'fresh':True}
            reconstructed=(poses,poses,np.ones((n,4),bool),np.zeros((n,4)),np.zeros((n,4)),{})
            with patch('utils.test_scene.fusion.fuse_tag_observations',return_value=([[],[]],np.ones((n,4),np.uint8),np.ones((n,4)))), \
                 patch('utils.test_scene.fusion.load_recording_camera_calibration',return_value=calibration), \
                 patch('utils.test_scene.fusion.load_table_reference',return_value={'T_global_from_table':np.eye(4).tolist()}), \
                 patch('utils.test_scene.fusion.cube_tag_references',return_value=[{'cube_edge_m':.05}]*4), \
                 patch('utils.test_scene.fusion.reconstruct_cubes',return_value=reconstructed), \
                 patch('utils.test_scene.cube_processing.tracking_layer',side_effect=fresh_stage):
                run_fusion(source,out,'mocap')
            with np.load(out/'poses.npz') as z:np.testing.assert_array_equal(z['mocap_cube_tracking'],poses*3)
            with np.load(source/'poses.npz') as z:np.testing.assert_array_equal(z['mocap_cube_tracking'],poses*99)
            self.assertNotIn('contact_replay',json.loads((out/'report.json').read_text()))


RUN=ROOT/'data/1210/reconstruction/neon_3_pipeline_v20_verified'
REFERENCE=ROOT/'data/1210/reconstruction/neon_3_hands_v18/scene'
@unittest.skipUnless((RUN/'processing.json').is_file() and (REFERENCE/'poses.npz').is_file(),
                     'requires complete local raw-input pipeline validation run')
class RawRecordingPipelineTests(unittest.TestCase):
    def test_raw_run_preserves_ground_truth_camera_and_source_timeline(self):
        with np.load(RUN/'scene/poses.npz') as fresh,np.load(REFERENCE/'poses.npz') as reference:
            np.testing.assert_allclose(fresh['mocap_camera'],reference['mocap_camera'],rtol=0,atol=1e-12)
            np.testing.assert_allclose(fresh['imu_native'],reference['imu_native'],rtol=0,atol=1e-14)
            for key in ('timestamp_ns','source_video_frames','mocap_raw_markers','mocap_raw_marker_valid'):
                np.testing.assert_array_equal(fresh[key],reference[key],err_msg=key)
            np.testing.assert_array_equal(fresh['mocap_cube_tracking'][:300],np.broadcast_to(fresh['cube_initial_pose'],(300,4,4,4)))
            self.assertNotIn('mocap_cube_contact_raw',fresh.files)
        report=json.loads((RUN/'scene/report.json').read_text())
        self.assertFalse(report['processing_pipeline']['cached_scene_input'])
        self.assertFalse(report['object_tracking']['contact_mask_used'])
        self.assertGreaterEqual(sum(e['event']=='image motion confirmed' for e in report['object_tracking']['events']),4)
        self.assertTrue((RUN/'scene/mocap/comparison.mp4').is_file())
        self.assertFalse((RUN/'INCOMPLETE').exists())


if __name__=='__main__':unittest.main()
