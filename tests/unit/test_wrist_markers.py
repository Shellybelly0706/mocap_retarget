"""Arm IK preserves rigid segment lengths and source measurements."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from reconstruction.smplx.wrist_markers import two_bone_target


class ArmIKTests(unittest.TestCase):
    def test_reachable_and_unreachable_targets_preserve_bone_lengths(self):
        shoulder=np.array([.1,.2,.3]);elbow=shoulder+[.3,0,0];wrist=elbow+[0,.25,0]
        originals=[x.copy() for x in (shoulder,elbow,wrist)]
        for offset in ([.2,.1,.1],[1.,0.,0.],[0,0,0],[.4,0,0]):
            e,w=two_bone_target(shoulder,elbow,wrist,shoulder+offset)
            self.assertAlmostEqual(np.linalg.norm(e-shoulder),.3,places=10)
            self.assertAlmostEqual(np.linalg.norm(w-e),.25,places=10)
            if .05<np.linalg.norm(offset)<.55:np.testing.assert_allclose(w,shoulder+offset,atol=1e-12)
            self.assertTrue(np.isfinite([e,w]).all())
        for actual,original in zip((shoulder,elbow,wrist),originals):np.testing.assert_array_equal(actual,original)


if __name__=='__main__':unittest.main()
