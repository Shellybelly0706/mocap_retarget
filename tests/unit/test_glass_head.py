"""Glass-supported head supervision and labelled partial/gap estimates."""
import sys
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from reconstruction.camera.head_motion import marker_supported_gap_poses, continuous_head_marker_bridge


class GlassHeadTests(unittest.TestCase):
    def test_full_glasses_exact_partial_markers_constrain_marker_motion_prior(self):
        local=np.array([[.09,.05,-.02],[.09,.02,-.04],[.09,.04,-.08]])
        original=np.tile(np.eye(4),(4,1,1))
        original[:,:3,3]=[[0,0,1.4],[.1,0,1.4],[.2,0,1.4],[.3,0,1.4]]
        original[:,:3,:3]=Rotation.from_euler('z',[0,10,20,30],degrees=True).as_matrix()
        points=np.einsum('nij,mj->nmi',original[:,:3,:3],local)+original[:,None,:3,3]
        points[1,2]=np.nan;points[2,1:]=np.nan;points[3]=np.nan
        prior=original.copy()
        # A wrong held original pose in a gap must not enter the estimate.
        original[1:,:3,3]=999
        out,source=marker_supported_gap_poses(original,points,local,prior)
        np.testing.assert_array_equal(out[0],original[0])
        np.testing.assert_array_equal(source,[3,2,1,4])
        for i in [1,2]:
            valid=np.isfinite(points[i]).all(axis=1)
            np.testing.assert_allclose(local[valid]@out[i,:3,:3].T+out[i,:3,3],points[i,valid],atol=1e-12)
        np.testing.assert_allclose(out[3,:3,3],[.3,0,1.4],atol=1e-12)
        complete=np.tile(np.eye(4),(1,1,1))
        point=local[None]
        fixed,code=marker_supported_gap_poses(complete,point,local,prior[:1])
        np.testing.assert_array_equal(fixed,complete)
        self.assertEqual(code[0],3)

    def test_missing_motion_prior_and_markers_stays_missing(self):
        original=np.tile(np.eye(4),(1,1,1));head=np.full_like(original,np.nan)
        out,source=marker_supported_gap_poses(original,np.full((1,3,3),np.nan),np.eye(3),head)
        self.assertTrue(np.isnan(out).all());self.assertEqual(source[0],0)

    def test_constant_attachment_head_motion_fills_gaps_without_plateaus(self):
        n=30;times=np.arange(n,dtype=np.int64)*33_000_000
        glasses=np.tile(np.eye(4),(n,1,1))
        glasses[:,:3,3]=np.c_[np.arange(n)*.01,np.zeros(n),np.full(n,1.4)]
        glasses[:,:3,:3]=Rotation.from_euler('y',np.arange(n),degrees=True).as_matrix()
        reference=np.array([[0,.1,0],[0,.05,.1],[-.07,.05,0]])
        points=np.einsum('nij,mj->nmi',glasses[:,:3,:3],reference)+glasses[:,None,:3,3]
        measured=np.ones(n,bool);measured[8:21]=False
        original=glasses.copy();original[8:21]=glasses[7]  # held export
        filled,_=continuous_head_marker_bridge(original,measured,points,times)
        np.testing.assert_array_equal(filled[measured],original[measured])
        np.testing.assert_allclose(filled,glasses,atol=1e-12)
        self.assertTrue(np.all(np.linalg.norm(np.diff(filled[:,:3,3],axis=0),axis=1)>.009))


if __name__=='__main__':unittest.main()
