"""Marker centres must be offset above skin, including back-of-hand markers."""
import sys,unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from reconstruction.smplx.marker_offsets import with_marker_standoff
from reconstruction.smplx.torch_data import fit_triangle_attachment

class MarkerStandoffTests(unittest.TestCase):
    def test_body_head_and_dorsal_hand_groups_receive_centimetre_without_mutating_reference(self):
        layout={'markersets':[{'type':'body','distance_from_skin':0.,'indices':{'Chest':1,'RHandOut':2}},
            {'type':'body','distance_from_skin':.001,'indices':{'HeadTop':3}},
            {'type':'finger_right','distance_from_skin':.0002,'indices':{'RIndex':4}}]}
        corrected=with_marker_standoff(layout)
        self.assertEqual([g['distance_from_skin'] for g in corrected['markersets']],[.01,.01,.01])
        self.assertEqual([g['distance_from_skin'] for g in layout['markersets']],[0.,.001,.0002])
        self.assertFalse(corrected['marker_standoff']['raw_marker_coordinates_changed'])
        for bad in (-.01,np.nan,.2):
            with self.assertRaises(ValueError):with_marker_standoff(layout,bad)

    def test_dorsal_offset_follows_surface_normal_instead_of_global_vertical(self):
        triangle=np.array([[0.,0.,0.],[.05,0.,0.],[0.,.05,0.]])
        bary=np.array([.2,.3,.5])
        rotation=Rotation.from_euler('xyz',[70,15,-25],degrees=True).as_matrix()
        triangles=np.stack([triangle,triangle@rotation.T+[.2,.1,.4]])[:,None]
        normal=np.cross(triangles[:,:,1]-triangles[:,:,0],triangles[:,:,2]-triangles[:,:,0]);normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
        centres=(triangles*bary[None,None,:,None]).sum(axis=2)+.01*normal
        observed=centres[:,0].copy()
        face,weights,error=fit_triangle_attachment(triangles,observed,.01)
        self.assertEqual(face,0);np.testing.assert_allclose(weights,bary,atol=1e-12);self.assertLess(error,1e-20)
        np.testing.assert_array_equal(observed,centres[:,0])
        self.assertLess(float(normal[1,0,2]),.5)

if __name__=='__main__':unittest.main()
