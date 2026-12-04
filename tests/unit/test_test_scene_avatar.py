"""Neutral hand placeholders and exact source mapping for the combined scene."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from utils.smplx.neutral import NeutralAvatar, retarget_neutral
from utils.avatars.pose import anatomical_frames
from utils.recording.test_scene_avatar import match_session_frames


class TestSceneAvatarTests(unittest.TestCase):
    def test_dummy_fingers_need_no_finger_tracks_and_follow_their_wrist(self):
        rng = np.random.default_rng(16)
        joints = rng.normal(0,.15,(55,3))
        joints[0] = [0,0,.9]
        joints[15] = [0,0,1.5]
        joints[13],joints[14] = [.15,0,1.35],[-.15,0,1.35]
        parents = np.zeros(55,dtype=int);parents[0]=-1
        for start,wrist in [(25,20),(40,21)]:
            for finger in range(5):
                first=start+finger*3;parents[first:first+3]=[wrist,first,first+1]
        mapping={0:'Root',3:'Ab',9:'Chest',12:'Neck',13:'LShoulder',14:'RShoulder',
                 15:'Head',16:'LUArm',17:'RUArm',18:'LFArm',19:'RFArm',20:'LHand',21:'RHand'}
        rotation=Rotation.from_euler('z',[0,.2]);mat=rotation.as_matrix()
        positions=np.einsum('fij,bj->fbi',mat,joints)
        bones={name:np.column_stack((rotation.as_quat(),positions[:,j])) for j,name in mapping.items()}
        body=anatomical_frames(joints[13]-joints[14],joints[15]-joints[0])[0]
        top=positions[:,15]+np.einsum('fij,j->fi',mat,body[:,2]*.15)
        front=positions[:,15]+np.einsum('fij,j->fi',mat,body[:,0]*.1)
        front[1]=np.nan  # Outside the chosen reference; do not invent that marker.
        avatar=NeutralAvatar(np.array([[0,0,1.65]]),np.empty((0,3),int),
                             np.empty((1,55)),joints,parents,np.zeros(3))
        p,r,scale=retarget_neutral(avatar,bones,top,front,0,hand_mode='neutral')
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(np.isnan(front[1]).all())
        for start,wrist in [(25,20),(40,21)]:
            for j in range(start,start+15):
                np.testing.assert_allclose(r[:,j],r[:,wrist],atol=1e-12)
                parent=parents[j]
                actual=np.einsum('fji,fj->fi',r[:,parent],p[:,j]-p[:,parent])
                np.testing.assert_allclose(actual,np.tile(scale*(joints[j]-joints[parent]),(2,1)),atol=1e-12)
        # Placeholder mode ignores even contradictory exported finger channels.
        extra=dict(bones);extra['LIndex1']=np.full((2,7),np.nan)
        p2,r2,_=retarget_neutral(avatar,extra,top,front,0,hand_mode='neutral')
        np.testing.assert_array_equal(p,p2);np.testing.assert_array_equal(r,r2)
        # A wrong/missing HeadFront name must not determine facing when Neon
        # supplies the head orientation. Face children follow that orientation.
        parents[22:25]=15
        front[:]=np.nan
        top[1]=np.nan
        neon_head=Rotation.from_euler('xyz',[[.2,-.1,.7],[.3,.1,-.8]]).as_matrix()
        pe,re,_=retarget_neutral(avatar,extra,top,front,0,hand_mode='neutral',
                                 head_rotations_world=neon_head)
        self.assertTrue(np.isfinite(pe).all())
        self.assertTrue(np.isnan(top[1]).all())
        np.testing.assert_allclose(re[:,15],neon_head,atol=1e-12)
        for joint in [22,23,24]:np.testing.assert_allclose(re[:,joint],neon_head,atol=1e-12)

    def test_pairing_requires_matching_recording_ids_and_exact_native_timestamps(self):
        stamps=np.array([100,130,165,190],dtype=np.int64)
        session=SimpleNamespace(report={'sources':{'neon_video':{'path':'/recording/video.mp4'}}},
                                mapping=[{'neon_source_frame':1,'timestamp_ns':130},
                                         {'neon_source_frame':3,'timestamp_ns':190}])
        report={'video_file':'/recording/video.mp4'}
        np.testing.assert_array_equal(match_session_frames(session,report,stamps),[1,3])
        with self.assertRaisesRegex(ValueError,'different recordings'):
            match_session_frames(session,{'video_file':'/other/video.mp4'},stamps)
        session.mapping[1]['timestamp_ns']=191
        with self.assertRaisesRegex(ValueError,'timestamps'):
            match_session_frames(session,report,stamps)

    def test_saved_cube_scales_allow_missing_tags_without_inventing_cube_poses(self):
        from utils.neon.cube_reconstruction import reconstruct_cubes
        edges=[.05,.05,.07,.07]
        reference=[{'tag_id':i,'cube_edge_m':edge,'detection_boundary_m':.03,
                    'estimated_printed_pattern_width_m':.05} for i,edge in enumerate(edges)]
        cameras=np.tile(np.eye(4),(3,1,1))
        poses,raw,valid,_,_,report=reconstruct_cubes(
            [[],[],[]],cameras,cameras,np.eye(3),np.zeros(8),np.eye(4),edges,
            frame_limit=3,boundary_reference=reference)
        self.assertFalse(valid.any())
        self.assertTrue(np.isnan(poses).all() and np.isnan(raw).all())
        self.assertFalse(report['initial_resting_setting_assumed'])
        self.assertIsNone(report['max_correction_m']['2'])


if __name__=='__main__':unittest.main()
