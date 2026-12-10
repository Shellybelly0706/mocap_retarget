"""Actual-recording checks of neutral upper-body head/glasses reconstruction."""
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
RESULT=ROOT/'data/1210/reconstruction/neon_3_coupled_v14/scene'


@unittest.skipUnless(os.environ.get('MOCAP_GUI_TESTS')=='1' and (RESULT/'poses.npz').exists(),
                    'requires GUI opt-in and the current coupled Neon 3 result')
class CoupledReplayTests(unittest.TestCase):
    def test_skeleton_toggle_uses_fitted_upper_body_joints_only(self):
        import mujoco
        from utils.test_scene.player import Player
        from utils.smplx.skeleton import upper_body_bones
        from utils.smplx.anatomy import LOWER_BODY_JOINTS
        p=Player(RESULT,57,'mocap')
        try:
            p.body.set(False);p.raw.set(False);p.glasses.set(False);p.refresh();p.root.update();p.mujoco_window.draw()
            image=p.mujoco_window.frame.copy();sensor=p.sim_window.frame.copy()
            base=p.mujoco_window.renderer.scene.ngeom
            bones=upper_body_bones();indices=sorted({j for pair in bones for j in pair})
            self.assertTrue(set(indices).isdisjoint(LOWER_BODY_JOINTS))
            p.skeleton.set(True);p.refresh();p.root.update();p.mujoco_window.draw()
            self.assertEqual(p.mujoco_window.renderer.scene.ngeom,base+len(bones)+len(indices))
            self.assertFalse(np.array_equal(image,p.mujoco_window.frame))
            np.testing.assert_array_equal(sensor,p.sim_window.frame)
            for frame in (57,250,773):
                p.seek(frame);p.root.update();p.mujoco_window.draw()
                scene=p.mujoco_window.renderer.scene
                dots=[g.pos.copy() for g in scene.geoms[:scene.ngeom] if g.type==mujoco.mjtGeom.mjGEOM_SPHERE and np.allclose(g.rgba,[1.,.75,.1,1.])]
                np.testing.assert_allclose(dots,p.scene.renderer.body_mesh.joints[frame,indices],atol=1e-7)
            p.skeleton.set(False);p.refresh();p.mujoco_window.draw()
            self.assertFalse(p.scene.show_skeleton)
        finally:p.close()

    def test_reference_preserved_estimates_labelled_and_no_extra_camera_smoothing(self):
        from utils.test_scene.player import Player
        p=Player(RESULT,0,'mocap')
        try:
            z=p.scene.z
            measured=z['mocap_raw_marker_valid'].all(axis=1)
            np.testing.assert_array_equal(z['mocap_glasses'][measured],z['motive_glasses_original'][measured])
            self.assertTrue(np.all(z['mocap_pose_source_code'][measured]==3))
            self.assertTrue(np.all(z['mocap_pose_source_code'][~measured]==4))
            self.assertTrue(np.isfinite(z['mocap_camera']).all())
            self.assertTrue(p.scene.renderer.body_mesh.upper_body_only)
            self.assertNotIn('mocap_cube_layout',z.files)
            self.assertEqual(p.scene.report['cube_layout_prior']['policy'],'initial_only')
            for frame in [0,73,100,130,131,228,250,272,273,len(p.times)-1]:
                p.seek(frame);p.root.update()
                if measured[frame]:self.assertNotIn('HEAD-BASED ESTIMATE',p.root.title())
                else:self.assertIn('HEAD-BASED ESTIMATE',p.root.title())
                actual=p.scene.data.xpos[p.scene.model.body('neon_glasses').id]
                np.testing.assert_allclose(actual,z['mocap_glasses'][frame,:3,3],atol=1e-10)
            p.smoothing.set(True);p.refresh()
            np.testing.assert_array_equal(p.scene.display_poses()[0],z['mocap_camera'])
            p.mode.set('imu');p.seek(57);p.refresh()
            body=p.scene.model.body('neon_glasses').id
            np.testing.assert_allclose(p.scene.data.xpos[body],z['mocap_glasses'][57,:3,3],atol=1e-10)
            np.testing.assert_allclose(p.scene.data.xmat[body].reshape(3,3),z['mocap_glasses'][57,:3,:3],atol=1e-10)
            body_path=Path(p.scene.report['body_mesh'])
            with np.load(body_path.parent/'smplx_fit.npz') as fit:
                self.assertEqual(str(fit['gender']),'neutral')
        finally:p.close()


if __name__=='__main__':unittest.main()
