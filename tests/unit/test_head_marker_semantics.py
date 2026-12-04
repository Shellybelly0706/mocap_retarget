"""Marker XYZ is trusted; only clearly inconsistent anatomical meanings change."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from utils.recording.head_marker_semantics import associate_head_markers


class HeadMarkerSemanticsTests(unittest.TestCase):
    def data(self):
        names=['HeadTop','HeadFront','HeadSide','CustomMarker1']
        top=[0,0,.1];front=[0,.10,.01];side=[.08,0,0]
        points=np.tile(np.array([top,side,front,[1,2,3.]]),(6,1,1))
        return names,points,np.tile(np.eye(3),(6,1,1))

    def test_corrects_swapped_meanings_without_moving_points_or_changing_tracks(self):
        names,points,rotation=self.data();original=points.copy()
        result=associate_head_markers(names,points,rotation)
        np.testing.assert_array_equal(result.source_indices,np.tile([0,2,1],(6,1)))
        np.testing.assert_array_equal(result.positions[:,1],points[:,2])
        np.testing.assert_array_equal(points,original)
        self.assertNotIn(3,result.source_indices)
        self.assertEqual(result.source_names,tuple(names))

    def test_tracks_changed_label_assignment_and_preserves_partial_gaps(self):
        names,points,rotation=self.data()
        points[1,1]=np.nan  # The physically side marker is missing.
        points[3:,1:3]=points[3:,[2,1]]  # Exported meaning becomes correct later.
        result=associate_head_markers(names,points,rotation)
        self.assertTrue(np.isnan(result.positions[1,2]).all())
        np.testing.assert_array_equal(result.positions[1,1],points[1,2])
        np.testing.assert_array_equal(result.source_indices[:3],np.tile([0,2,1],(3,1)))
        np.testing.assert_array_equal(result.source_indices[3:],np.tile([0,1,2],(3,1)))
        report=result.to_dict(np.arange(100,106),np.arange(1000,1006))
        self.assertEqual([x['playback_frame'] for x in report['association_events']],[0,3])
        self.assertEqual(report['association_events'][1]['neon_source_frame'],103)

    def test_ambiguous_geometry_is_not_relabelled_from_future_frames(self):
        names,points,rotation=self.data();points[0,:3,2]=0
        result=associate_head_markers(names,points,rotation)
        np.testing.assert_array_equal(result.source_indices[0],[0,1,2])
        self.assertFalse(result.geometry_confirmed[0])
        np.testing.assert_array_equal(result.source_indices[1],[0,2,1])


if __name__=='__main__':unittest.main()
