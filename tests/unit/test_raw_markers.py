"""Raw marker display preserves measured positions and hides missing samples."""
import sys
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from utils.recording.raw_markers import RawMarkerLayer


class RawMarkerTests(unittest.TestCase):
    def test_exact_positions_missing_gaps_and_backward_seeks(self):
        points=np.array([[[1.,2.,3.],[4.,5.,6.]],[[np.nan]*3,[7.,8.,9.]]])
        original=points.copy()
        layer=RawMarkerLayer(['HeadFront','HeadSide'],points)
        xml=ET.fromstring('<mujoco><worldbody/></mujoco>');layer.add_to_xml(xml)
        model=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));data=mujoco.MjData(model)
        layer.bind(model,data)
        for frame in [0,1,0,1]:
            layer.set_frame(frame)
            for i,(body,geom) in enumerate(layer.ids):
                self.assertEqual(model.geom_group[geom],3)
                observed=np.isfinite(points[frame,i]).all()
                self.assertEqual(model.geom_rgba[geom,3],float(observed))
                if observed:np.testing.assert_array_equal(data.mocap_pos[body],points[frame,i])
        np.testing.assert_array_equal(points,original)
        scene=mujoco.MjvScene(model,maxgeom=10)
        layer.add_head_labels(scene,1)
        self.assertEqual(scene.ngeom,1)
        self.assertEqual(scene.geoms[0].label,'HeadSide')


if __name__=='__main__':unittest.main()
