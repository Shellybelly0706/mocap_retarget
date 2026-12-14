"""Upper-body priors discourage counterrotation without flattening timed motion."""
import sys,unittest
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from reconstruction.smplx.torch_fitting import upper_body_joint_limit_loss,acceleration_loss,SurfaceMarkerModel,FitSettings

class UpperBodyPoseTests(unittest.TestCase):
    def test_counterrotated_neck_head_costs_more_than_shared_rotation(self):
        base=np.tile(np.eye(3),(1,21,1,1))
        bad=base.copy();bad[0,11]=Rotation.from_euler('z',-33,degrees=True).as_matrix();bad[0,14]=Rotation.from_euler('z',51,degrees=True).as_matrix()
        good=base.copy();good[0,11]=Rotation.from_euler('z',8,degrees=True).as_matrix();good[0,14]=Rotation.from_euler('z',10,degrees=True).as_matrix()
        self.assertGreater(float(upper_body_joint_limit_loss(torch.tensor(bad))),float(upper_body_joint_limit_loss(torch.tensor(good)))+.1)
        neutral=torch.tensor(base,requires_grad=True);upper_body_joint_limit_loss(neutral).backward()
        self.assertTrue(torch.isfinite(neutral.grad).all())

    def test_acceleration_uses_source_time_and_detects_spikes(self):
        times=torch.tensor([0.,.03,.10,.14])
        r=torch.eye(3).repeat(4,21,1,1);p=torch.stack((times,2*times,0*times),dim=1)
        self.assertLess(float(acceleration_loss(r,p,times)),1e-8)
        spike=p.clone();spike[2,0]+=.05
        self.assertGreater(float(acceleration_loss(r,spike,times)),1)

    def test_scalp_markers_can_lie_slightly_inside_without_barrier(self):
        from types import SimpleNamespace
        model=SimpleNamespace(head_surface_faces=torch.tensor([[0,1,2]]),labels=['HeadTop'],
            anatomical_constraints={'HeadTop':{'region':'crown','surface_tolerance_m':.005}})
        vertices=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
        valid=torch.tensor([[True]])
        shallow=torch.tensor([[[1/3,1/3,-.003]]])
        deep=shallow.clone();deep[:,:,2]=-.02
        loss=lambda observed:SurfaceMarkerModel.outside_head_loss(model,vertices,observed,valid,FitSettings())
        self.assertEqual(float(loss(shallow)),0.)
        self.assertGreater(float(loss(deep)),0.)
        self.assertLess(float(loss(deep)),1.)

if __name__=='__main__':unittest.main()
