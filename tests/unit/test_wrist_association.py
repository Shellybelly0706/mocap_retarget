"""A derived track exchange must preserve raw identities and missing masks."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from preprocessing.markers.wrist_association import resolve_right_wrist_exchange


class WristAssociationTests(unittest.TestCase):
    def test_confident_exchange_moves_source_masks_without_modifying_raw(self):
        names=['RWristIn','RElbowOut','RWristOut','CustomMarker7']
        xyz=np.broadcast_to([[0.,0.,0.],[0.,.26,0.],[.064,0.,0.],[.05,-.08,.04]],(100,4,3)).copy()
        xyz[30:45,[2,3]]=xyz[30:45,[3,2]]
        valid=np.ones((100,4),bool);valid[35,2]=False;xyz[35,2]=np.nan
        original=xyz.copy();original_valid=valid.copy()
        corrected,mask,sources,report=resolve_right_wrist_exchange(xyz,valid,names)
        np.testing.assert_array_equal(xyz,original);np.testing.assert_array_equal(valid,original_valid)
        self.assertEqual(report['selected_frame_ranges'],[[30,44]])
        np.testing.assert_array_equal(sources[30:45,2:],[ [3,2] ]*15)
        np.testing.assert_allclose(corrected[30:45,2],[.064,0.,0.]+np.zeros((15,3)))
        self.assertTrue(mask[35,2]);self.assertFalse(mask[35,3]);self.assertTrue(np.isnan(corrected[35,3]).all())
        for frame in range(100):
            np.testing.assert_array_equal(corrected[frame],original[frame,sources[frame]])
            np.testing.assert_array_equal(mask[frame],original_valid[frame,sources[frame]])

    def test_ambiguous_nearby_candidates_keep_raw_names(self):
        names=['RWristIn','RElbowOut','RWristOut','CustomMarker7']
        xyz=np.broadcast_to([[0.,0.,0.],[0.,.26,0.],[.064,0.,0.],[.063,.002,0.]],(50,4,3)).copy()
        corrected,mask,sources,report=resolve_right_wrist_exchange(xyz,np.ones((50,4),bool),names)
        self.assertEqual(report['selected_frames'],0)
        np.testing.assert_array_equal(corrected,xyz)


if __name__=='__main__':unittest.main()
