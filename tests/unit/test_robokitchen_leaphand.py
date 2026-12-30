"""Integration checks for the open stage and the displaced trial assets."""
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from common.paths import SCENE_ASSETS_DIR, TRIAL_SCENES_DIR, saved_scene_path


class SceneLayoutTests(unittest.TestCase):
    def test_saved_recordings_resolve_pre_move_paths(self):
        for name in ("bag_packing", "cup_carrot", "paper_folding"):
            old = SCENE_ASSETS_DIR / name / "scene.json"
            self.assertEqual(saved_scene_path(old), TRIAL_SCENES_DIR / name / "scene.json")
        old = SCENE_ASSETS_DIR / "test_scene/neon3_targets.json"
        self.assertEqual(saved_scene_path(old), TRIAL_SCENES_DIR / "cube_placing/neon3_targets.json")


class RoboKitchenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = SCENE_ASSETS_DIR / "robokitchen_leaphand/scene.xml"
        cls.model = mujoco.MjModel.from_xml_path(str(path))

    def setUp(self):
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        mujoco.mj_forward(self.model, self.data)

    def test_open_stage_and_mounts(self):
        m, d = self.model, self.data
        self.assertEqual((m.nu, m.nsensor, m.neq, d.ncon), (59, 32, 0, 0))
        for fragment in (b"robotiq", b"knuckle", b"/RoboKitchen_1/", b"_024_0_Holzverkleidung_"):
            self.assertNotIn(fragment, m.names)
        for arm, side, sign in ((1, "right", 1), (2, "left", -1)):
            wrist = m.body(f"/World/Robots/Arm_{arm}/root_joint/end_effector_link")
            palm = m.body(f"/World/Robots/Arm_{arm}/LEAP_{side}/palm")
            self.assertEqual(palm.parentid[0], wrist.id)
            self.assertGreater(sign * (d.body(wrist.id).xpos[1] - .1), .2)
            self.assertGreater(d.geom(side + "_th_tip").xpos[2], d.geom(side + "_mf_tip").xpos[2])

    def test_independent_finger_actuators(self):
        m, d = self.model, self.data
        for side in ("left", "right"):
            names = [m.actuator(i).name for i in range(m.nu)]
            self.assertEqual(sum(name.startswith(side + "_") for name in names), 16)
            d.actuator(side + "_if_pip").ctrl[0] += .4
        mujoco.mj_step(m, d, nstep=500)
        self.assertFalse(d.warning.number.any())
        self.assertTrue(np.isfinite(d.qpos).all())
        for side in ("left", "right"):
            name = side + "_if_pip"
            self.assertAlmostEqual(d.joint(name).qpos[0], d.actuator(name).ctrl[0], delta=.04)
