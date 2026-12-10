"""Actual-recording arm regression checks without claiming independent pose accuracy."""
import json,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
CURRENT=ROOT/'data/1210/reconstruction/neon_3_hands_v18'
BEFORE=ROOT/'data/1210/reconstruction/neon_3_hands_v17'


@unittest.skipUnless((CURRENT/'body/smplx_fit.npz').exists() and not (CURRENT/'body/INCOMPLETE').exists(),
                     'requires complete local wrist/forearm reconstruction')
class ArmRefinementTests(unittest.TestCase):
    def test_explicit_association_and_unchanged_source_tracks(self):
        with np.load(CURRENT/'body/smplx_fit.npz') as new,np.load(BEFORE/'body/smplx_fit.npz') as old:
            for key in ('markers','marker_valid','labels','timestamp_ns','source_frame_numbers','source_sample_rows',
                        'pose_body','pose_hand','root_orient','trans','betas'):
                np.testing.assert_array_equal(new[key],old[key],err_msg=key)
            labels=list(new['staged_hand_association_labels']);sources=new['staged_hand_association_source_labels']
            mapping=new['staged_hand_association_source_columns']
            self.assertEqual(str(sources[mapping[312,labels.index('RWristOut')]]),'Skeleton_Wen:CustomMarker7')
            self.assertEqual(str(sources[mapping[312,labels.index('CustomMarker7')]]),'Skeleton_Wen:RWristOut')
            for name in ('RWristOut','CustomMarker7'):
                self.assertEqual(str(sources[mapping[728,labels.index(name)]]),'Skeleton_Wen:'+name)

    def test_refinement_preserves_torso_head_and_stable_hand_positions(self):
        with np.load(CURRENT/'body/smplx_fit.npz') as fit:
            source=fit['staged_hand_pose_body_before_arm_refinement'].reshape(-1,21,3)
            final=fit['staged_hand_pose_body'].reshape(-1,21,3)
            untouched=[i for i in range(21) if i not in (15,16,17,18,19,20)]
            np.testing.assert_array_equal(final[:,untouched],source[:,untouched])
            self.assertTrue(np.isfinite(final).all())
        with np.load(CURRENT/'body/body_global.npz') as new,np.load(BEFORE/'body/body_global.npz') as old:
            np.testing.assert_array_equal(new['head_pose_world'],old['head_pose_world'])
            # The user's good above-table snapshots should retain the tracked wrist trajectory.
            for frame,wrist in ((351,20),(728,21)):
                self.assertLess(float(np.linalg.norm(new['joints'][frame,wrist]-old['joints'][frame,wrist])),.003)
            for indices in ([16,18,20],[17,19,21]):
                a=np.linalg.norm(np.diff(old['joints'][:,indices],axis=1),axis=-1)
                b=np.linalg.norm(np.diff(new['joints'][:,indices],axis=1),axis=-1)
                np.testing.assert_allclose(a,b,atol=2e-6)

    def test_reference_glasses_camera_and_cube_replay_are_identical(self):
        with np.load(CURRENT/'scene/poses.npz') as new,np.load(BEFORE/'scene/poses.npz') as old:
            self.assertEqual(set(new.files),set(old.files))
            for key in old.files:np.testing.assert_array_equal(new[key],old[key],err_msg=key)


if __name__=='__main__':unittest.main()
