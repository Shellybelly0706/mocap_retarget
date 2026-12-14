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


if __name__=='__main__':unittest.main()
