"""Actual-take checks for confirmed hand identities, exported poses and overlays."""
import json,sys,unittest,os,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
BODY=Path(os.environ['MOCAP_HAND_FIT']) if 'MOCAP_HAND_FIT' in os.environ else None


@unittest.skipUnless(BODY and (BODY/'smplx_fit.npz').exists() and not (BODY/'INCOMPLETE').exists(),
                     'requires completed local confirmed-hands reconstruction')
class HandMarkerFitTests(unittest.TestCase):
    def test_wrong_capture_is_rejected_before_output_or_fitting(self):
        from reconstruction.smplx.aligned_hands import reconstruct_aligned_hands
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);wrong=path/'wrong.c3d';wrong.write_bytes(b'wrong capture')
            output=path/'output'
            with self.assertRaisesRegex(ValueError,'C3D does not match'):
                reconstruct_aligned_hands(BODY,wrong,
                    BODY/'marker_layout.json',output,device='cpu')
            self.assertFalse(output.exists())

    def test_confirmed_identities_and_separate_source_estimate_layers(self):
        report=json.loads((BODY/'fitting_report.json').read_text())
        self.assertEqual(report['finger_optimization_active'],[True,True])
        layout=json.loads((BODY/'marker_layout.json').read_text())
        semantics=layout['layout_metadata']['semantic_label_map']
        for raw,semantic in [('RHandOut','RPinky'),('CustomMarker7','RHandOut'),('CustomMarker3','RHandIn'),('CustomMarker10','LPinky')]:
            self.assertEqual(semantics[raw],semantic)
        self.assertTrue(all(g['distance_from_skin']==.01 for g in layout['markersets']))
        with np.load(BODY/'smplx_fit.npz') as z:
            self.assertEqual(str(z['gender']),'neutral')
            hands=z['staged_hand_pose_hand'].reshape(-1,2,45)
            self.assertTrue(np.isfinite(hands).all())
            for side in range(2):self.assertGreater(float(np.max(hands[:,side].std(axis=0))),.02)
            source=z['pose_body'].reshape(-1,21,3);derived=z['staged_hand_pose_body'].reshape(-1,21,3)
            unchanged=[j-1 for j in range(1,22) if j not in (16,17,18,19,20,21)]
            np.testing.assert_array_equal(source[:,unchanged],derived[:,unchanged])
            valid=z['staged_hand_observed_valid'];observed=z['staged_hand_observed_positions']
            self.assertEqual(int(valid.sum()),10676)
            self.assertEqual(int((~valid).sum()),160)
            self.assertTrue(np.isnan(observed[~valid]).all())
            self.assertTrue(np.isfinite(z['staged_hand_model_marker_positions']).all())

    def test_exported_skin_matches_fitted_marker_surface_plus_one_cm(self):
        from reconstruction.smplx.models import SMPLX_TO_MUJOCO
        layout=json.loads((BODY/'marker_layout.json').read_text())
        ids={k:v for g in layout['markersets'] for k,v in g['indices'].items()}
        with np.load(ROOT/'assets/avatar/smplx/SMPLX_NEUTRAL.npz') as model:faces=model['f']
        with np.load(BODY/'body_global.npz') as mesh,np.load(BODY/'smplx_fit.npz') as fit:
            registration=mesh['C3D_to_Motive_global']
            for frame in (351, 728, 744):
                vertices=mesh['vertices'][frame]
                for col,label in enumerate(fit['staged_hand_marker_labels']):
                    vertex=ids[str(label)];tri=vertices[faces[np.flatnonzero(np.any(faces==vertex,axis=1))[0]]]
                    normal=np.cross(tri[1]-tri[0],tri[2]-tri[0]);normal/=np.linalg.norm(normal)
                    skin_marker=vertices[vertex]+.01*normal
                    predicted=fit['staged_hand_model_marker_positions'][frame,col]
                    world=(predicted@SMPLX_TO_MUJOCO.T)@registration[:3,:3].T+registration[:3,3]
                    np.testing.assert_allclose(skin_marker,world,atol=2e-5)
                    self.assertAlmostEqual(float(np.linalg.norm(vertices[vertex] - world)), .01, places=5)

    @unittest.skipUnless(os.environ.get('MOCAP_GUI_TESTS')=='1','requires GUI opt-in')
    def test_translucent_hand_skeleton_toggle_controls_both_views(self):
        from postprocessing.player.scene import Player
        from postprocessing.rendering.skeleton import draw_hand_skeleton
        p=Player(BODY.parent/'scene',351,'vision_calibration')
        try:
            for frame,focus,wrist in ((351,p.focus_left_hand,20),(728,p.focus_right_hand,21)):
                p.seek(frame);focus();p.root.update();p.mujoco_window.draw()
                np.testing.assert_array_equal(p.scene.camera.lookat,p.scene.renderer.body_mesh.joints[frame,wrist])
                self.assertFalse(p.scene.show_skeleton)
                self.assertTrue(p.hand_skeleton.get())
                self.assertIn('left fitted estimate',str(p.status.cget('text')))
                self.assertIn('right fitted estimate',str(p.status.cget('text')))
                for show_skin in (True,False):
                    p.body.set(show_skin);p.hand_skeleton.set(False);p.refresh();p.mujoco_window.draw()
                    base=[p.mujoco_window.frame.copy(),p.sim_window.frame.copy()];real=p.video_window.frame.copy()
                    p.hand_skeleton.set(True);p.refresh();p.mujoco_window.draw()
                    translucent=[p.mujoco_window.frame.copy(),p.sim_window.frame.copy()]
                    with patch('postprocessing.rendering.skeleton.draw_hand_skeleton',side_effect=lambda image,*a,**k:draw_hand_skeleton(image,*a,**k,opacity=1.)):
                        p.mujoco_window._signature=None;p.refresh();p.mujoco_window.draw()
                        for background,soft,opaque in zip(base,translucent,(p.mujoco_window.frame,p.sim_window.frame)):
                            soft_change=np.abs(soft.astype(float)-background).sum()
                            opaque_change=np.abs(opaque.astype(float)-background).sum()
                            self.assertGreater(soft_change,0)
                            self.assertLess(soft_change,opaque_change*.6)
                        np.testing.assert_array_equal(real,p.video_window.frame)
                    p.mujoco_window._signature=None;p.refresh()
        finally:p.close()


if __name__=='__main__':unittest.main()
