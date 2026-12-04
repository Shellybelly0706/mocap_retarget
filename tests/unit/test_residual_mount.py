"""Legacy face pivot and a bounded residual; live orientation is always IMU."""
import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from utils.neon.residual_mount import calibrate_residual_mount,fusion_sensor_positions
from utils.neon.mount import CAD_BRIDGE_M,mount_transform
from utils.neon.imu_calibration import inverse_transform


class ResidualMountTests(unittest.TestCase):
    def inputs(self,shift=(.004,-.003,.002),turn=2.):
        head=np.tile(np.eye(4),(30,1,1))
        head[:,:3,3]=np.column_stack([np.linspace(0,.1,30),np.zeros(30),np.full(30,1.5)])
        head[:,:3,:3]=Rotation.from_euler('z',np.linspace(0,.3,30)).as_matrix()
        legacy=np.eye(4);p,q=mount_transform(np.array([0.,-.1,.08]),{})
        legacy[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();legacy[:3,3]=p
        calibrated=legacy.copy();calibrated[:3,:3]=Rotation.from_euler('z',turn,degrees=True).as_matrix()@legacy[:3,:3]
        anchor=legacy[:3,3]+legacy[:3,:3]@CAD_BRIDGE_M+shift
        calibrated[:3,3]=anchor-calibrated[:3,:3]@CAD_BRIDGE_M
        cad_imu=np.eye(4);cad_imu[:3,3]=[0,.045,.02]
        cad_imu[:3,:3]=Rotation.from_euler('x',.4).as_matrix()
        observed=head@calibrated@cad_imu
        return head,observed,legacy,cad_imu,calibrated

    def test_recovers_small_residual_and_ignores_future_observations(self):
        head,imu,legacy,gi,expected=self.inputs()
        args=(head,imu,legacy,gi,np.arange(30),np.arange(30,dtype=np.int64)+1000)
        result=calibrate_residual_mount(*args,frame_limit=10)
        self.assertTrue(result.accepted)
        np.testing.assert_allclose(result.calibrated,expected,atol=1e-12)
        np.testing.assert_allclose(result.residual@legacy,expected,atol=1e-12)
        imu[10:]=np.nan
        again=calibrate_residual_mount(*args,frame_limit=10)
        np.testing.assert_array_equal(again.residual,result.residual)

    def test_large_correction_is_reported_as_rejected(self):
        head,imu,legacy,gi,_=self.inputs(shift=(.15,0,0))
        result=calibrate_residual_mount(head,imu,legacy,gi,np.arange(30),np.arange(30)+1000)
        self.assertFalse(result.accepted)
        self.assertIn('exceeds',result.rejection_reasons[0])

    def test_legacy_sensor_positions_match_original_face_anchor_equation(self):
        head,_,legacy,gi,_=self.inputs()
        imu_rotation=Rotation.from_euler('xyz',np.tile([.3,-.2,1.1],(len(head),1))).as_matrix()
        actual=fusion_sensor_positions(head,imu_rotation,legacy,gi[:3,3],gi[:3,:3])
        world_cad=imu_rotation@gi[:3,:3].T
        anchor_head=legacy[:3,3]+legacy[:3,:3]@CAD_BRIDGE_M
        world_anchor=head[:,:3,3]+head[:,:3,:3]@anchor_head
        expected_origin=world_anchor-world_cad@CAD_BRIDGE_M
        np.testing.assert_allclose(actual,expected_origin+world_cad@gi[:3,3],atol=1e-12)


if __name__=='__main__':unittest.main()
