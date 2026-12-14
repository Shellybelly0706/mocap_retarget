"""Upper-body visibility and initial-only box priors must not constrain motion."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from reconstruction.smplx.anatomy import upper_body_faces
from reconstruction.objects.initial_layout import seed_world_holds


class UpperBodyAndInitialPriorTests(unittest.TestCase):
    def test_lower_body_faces_removed_and_lowered_hands_preserved(self):
        vertices=np.array([[0,0,1],[1,0,1],[0,1,1],
                           [0,0,-1],[1,0,-1],[0,1,-1],
                           [2,0,-1],[3,0,-1],[2,1,-1]],float)
        faces=np.arange(9).reshape(3,3)
        weights=np.zeros((9,55));weights[:3,3]=1
        weights[3:6,4]=1;weights[6:,20]=1
        selected=upper_body_faces(vertices,faces,np.zeros((55,3)),weights)
        np.testing.assert_array_equal(selected,faces[[0,2]])

    def test_grid_seeds_first_frame_only_and_off_grid_motion_is_preserved(self):
        measurements=np.tile(np.eye(4),(5,4,1,1))
        measurements[:,:,:3,3]=np.arange(5)[:,None,None]+np.array([.123,.234,.345])
        valid=np.ones((5,4),bool);valid[2]=False
        initial=np.tile(np.eye(4),(4,1,1));initial[:,:3,3]=[-.55,.2,.025]
        result=seed_world_holds(measurements,valid,initial)
        np.testing.assert_array_equal(result[0],initial)
        np.testing.assert_array_equal(result[1],measurements[1])
        np.testing.assert_array_equal(result[2],measurements[1])
        np.testing.assert_array_equal(result[3:],measurements[3:])
        np.testing.assert_array_equal(measurements[0,0,:3,3],[.123,.234,.345])


if __name__=='__main__':unittest.main()
