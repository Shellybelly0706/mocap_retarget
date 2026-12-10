"""Mounted glasses, fitted body and source frames must stay in one global frame."""
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))


class TargetGeometryTests(unittest.TestCase):
    def test_operator_grid_has_specified_origin_spacing_and_order(self):
        layout=json.loads((ROOT/'assets/background/test_scene/neon3_targets.json').read_text())
        p={k:np.array(v) for k,v in layout['positions_table_m'].items()}
        np.testing.assert_array_equal(p['A'],[-.25,.20,0])
        for a,b in [('C','B'),('B','A'),('F','E'),('E','D')]:
            np.testing.assert_allclose(p[b]-p[a],[.15,0,0],atol=1e-12)
        for a,b in [('C','F'),('B','E'),('A','D')]:
            np.testing.assert_allclose(p[b]-p[a],[0,.15,0],atol=1e-12)


RESULT=ROOT/'data/1210/reconstruction/neon_3_coupled_v14/scene'
@unittest.skipUnless(os.environ.get('MOCAP_GUI_TESTS')=='1' and (RESULT/'poses.npz').exists(),
                     'requires GUI opt-in and the local Neon 3 body cache')
class MountedReplayTests(unittest.TestCase):
    def test_body_and_glasses_use_exact_global_frames_and_cad_offsets(self):
        from utils.test_scene.player import Player
        p=Player(RESULT,0,'mocap')
        try:
            self.assertFalse(p.scene.smooth)
            mesh=p.scene.renderer.body_mesh
            np.testing.assert_array_equal(mesh.timestamps,p.scene.z['timestamp_ns'])
            for frame in [0,300,len(p.times)-1]:
                p.seek(frame);p.root.update()
                body=p.scene.model.body('neon_glasses').id
                expected=p.scene.z['mocap_glasses'][frame]
                np.testing.assert_allclose(p.scene.data.xpos[body],expected[:3,3],atol=1e-10)
                np.testing.assert_allclose(p.scene.data.xmat[body].reshape(3,3),expected[:3,:3],atol=1e-10)
                np.testing.assert_array_equal(p.scene.model.skin_vert,mesh.vertices[frame])
                self.assertEqual(p.video_window.frame.shape,p.sim_window.frame.shape)
            p.mode.set('imu');p.refresh()
            np.testing.assert_allclose(p.scene.display_poses()[0],p.scene.z['world_camera'],equal_nan=True)
            p.mode.set('mocap mount');p.refresh()
            np.testing.assert_array_equal(p.scene.display_poses()[0],p.scene.z['mocap_camera'])
            np.testing.assert_array_equal(p.scene.display_poses()[1],p.scene.z['mocap_cube_contact_raw'])
            table=np.array(json.loads((ROOT/'assets/background/test_scene/table_reference.json').read_text())['T_global_from_table'])
            centres=(p.scene.z['cube_initial_pose'][:,:3,3]-table[:3,3])@table[:3,:3]
            np.testing.assert_allclose(centres,[[-.55,.20,.025],[-.40,.20,.025],[-.55,.35,.035],[-.40,.35,.035]],atol=1e-12)
            self.assertTrue(mesh.upper_body_only)
            self.assertLess(len(mesh.faces),20908)
            p.physics.set(False);p.refresh()
            np.testing.assert_array_equal(p.scene.display_poses()[1],p.scene.z['mocap_cube'])
        finally:p.close()


if __name__=='__main__':
    unittest.main()
