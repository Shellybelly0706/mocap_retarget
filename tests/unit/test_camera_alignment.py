import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from utils.neon.real2sim.camera_alignment import fit_fixed_camera_alignment,camera_corner_errors
from utils.neon.real2sim.projection import project


class FixedCameraAlignmentTests(unittest.TestCase):
    def test_fixed_calibration_recovers_pose_and_holds_out_whole_time_blocks(self):
        n=90;times=np.arange(n)*.1
        true_r=Rotation.from_euler('xyz',np.c_[.07*np.sin(times),.08*np.cos(times*.7),.12*times]).as_matrix()
        true_p=np.c_[.05*np.sin(times),.03*np.cos(times),np.full(n,-1.)]
        offsets=np.array([[.02,.04,.12],[.08,.06,.02],[-.04,.02,.05]])
        markers=true_p[:,None]+np.einsum('nij,mj->nmi',true_r,offsets)
        world_error=Rotation.from_euler('xyz',[1.,-1.5,2.],degrees=True).as_matrix()
        supplied=world_error.T@true_r
        guessed=offsets+[.02,-.01,.01]
        camera=np.tile(np.eye(4),(n,1,1));camera[:,:3,:3]=true_r;camera[:,:3,3]=true_p
        k=np.array([[400.,0,320],[0,410.,240],[0,0,1.]])
        corners=np.array([[-.45,-.3,0],[.45,-.3,0],[.45,.3,0],[-.45,.3,0]])
        observed=np.array([project(corners,pose,k) for pose in camera])
        fit=fit_fixed_camera_alignment(markers,supplied,guessed,np.eye(4),corners,observed,np.arange(n),k,times)
        sensor,predicted=fit.apply(markers,supplied,np.eye(4))
        self.assertLess(np.median(camera_corner_errors(predicted,corners,observed,fit.evaluation_rows,k)),.1)
        self.assertTrue(np.all((np.floor(times[fit.training_rows]/2).astype(int)%2)==0))
        self.assertTrue(np.all((np.floor(times[fit.evaluation_rows]/2).astype(int)%2)==1))
        np.testing.assert_allclose(sensor[:,:3,:3],fit.world_rotation_correction@supplied,atol=1e-12)
        changed=observed.copy();changed[fit.evaluation_rows]=1e8
        repeated=fit_fixed_camera_alignment(markers,supplied,guessed,np.eye(4),corners,changed,np.arange(n),k,times)
        np.testing.assert_array_equal(repeated.parameter_delta,fit.parameter_delta)
        self.assertFalse(fit.at_bound)


if __name__=='__main__':unittest.main()
