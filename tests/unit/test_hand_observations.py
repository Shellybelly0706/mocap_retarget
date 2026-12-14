import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from utils.neon.hand_observations import (HandObservationSettings,visible_hand,hand_crop,consecutive_evidence,validate_pair)


class HandObservationTests(unittest.TestCase):
    def points(self):
        return np.c_[np.linspace(200,280,21),np.linspace(250,110,21)]

    def test_out_of_view_hand_is_never_visual_evidence(self):
        points=self.points()+[1000,0]
        self.assertFalse(visible_hand(points,(640,480)))
        self.assertFalse(validate_pair(points,np.stack([points,points]),[1,1],(640,480))[0])

    def test_failed_or_nonfinite_presence_is_rejected(self):
        points=self.points();prediction=np.stack([points,points])
        for scores in ([.99,.1],[.99,np.nan],[0,0]):
            self.assertFalse(validate_pair(points,prediction,scores,(640,480))[0])

    def test_inconsistent_crop_predictions_are_rejected(self):
        points=self.points()
        self.assertFalse(validate_pair(points,np.stack([points,points+[90,0]]),[1,1],(640,480))[0])
        self.assertTrue(validate_pair(points,np.stack([points,points+[1,0]]),[1,1],(640,480))[0])

    def test_missing_frames_break_persistence_without_holds(self):
        mask=np.zeros((10,2),bool);mask[:2,0]=True;mask[3:7,0]=True;mask[8:,0]=True
        accepted=consecutive_evidence(mask,3)
        np.testing.assert_array_equal(np.flatnonzero(accepted[:,0]),[3,4,5,6])
        self.assertFalse(accepted[2].any());self.assertFalse(accepted[:,1].any())

    def test_upright_crop_retains_source_pixel_coordinates(self):
        points=self.points();matrix=hand_crop(points,1.6)
        projected=np.c_[points,np.ones(21)]@matrix.T
        inverse=np.linalg.inv(np.vstack([matrix,[0,0,1]]))[:2]
        np.testing.assert_allclose(np.c_[projected,np.ones(21)]@inverse.T,points,atol=1e-10)
        self.assertLess(projected[[5,9,13,17],1].mean(),projected[0,1])

    def test_invalid_settings_are_rejected(self):
        with self.assertRaises(ValueError):HandObservationSettings(presence_threshold=0).validate()
        with self.assertRaises(ValueError):HandObservationSettings(crop_scales=(1.6,)).validate()


if __name__=='__main__':unittest.main()
