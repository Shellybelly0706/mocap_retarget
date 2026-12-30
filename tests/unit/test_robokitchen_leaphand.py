"""Integration checks for the open stage and the displaced trial assets."""
import json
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
        mujoco.mj_forward(self.model, self.data)

    def test_drag_and_drop_defaults(self):
        m, d = self.model, self.data
        np.testing.assert_array_equal(d.ctrl, 0.)
        np.testing.assert_allclose(d.qpos, m.key("home").qpos)
        self.assertFalse(m.light_castshadow.any())
        for arm, x in ((1, -1.030), (2, -.580)):
            wrist = d.body(f"/World/Robots/Arm_{arm}/root_joint/end_effector_link")
            np.testing.assert_allclose(wrist.xpos, [x, .280, 1.245], atol=1e-5)
        mujoco.mj_step(m, d, nstep=500)
        self.assertFalse(d.warning.number.any())
        self.assertLess(float(np.max(np.abs(d.qpos - m.qpos0))), .05)

    def test_recording_table_at_floor_centre(self):
        m, d = self.model, self.data
        trial = mujoco.MjModel.from_xml_path(str(TRIAL_SCENES_DIR / "cube_placing/scene.xml"))
        ref = mujoco.MjData(trial)
        mujoco.mj_forward(trial, ref)
        table = d.body("test_table")
        self.assertEqual(m.body("test_table").jntnum[0], 0)
        np.testing.assert_allclose(table.xpos[:2], d.geom("/World/Ground").xpos[:2])
        self.assertAlmostEqual(table.xpos[2], ref.body("test_table").xpos[2])
        # The operator faces -Y here, a clockwise quarter-turn from the recording.
        turn = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        recorded = ref.body("test_table").xmat.reshape(3, 3)
        np.testing.assert_allclose(table.xmat.reshape(3, 3), turn @ recorded, atol=1e-10)
        np.testing.assert_allclose(m.geom("table_top").size, [.45, .30, .015])
        np.testing.assert_allclose(m.geom("table_apriltag_4").pos, trial.geom("table_apriltag_4").pos)

    def test_recorded_targets(self):
        m, d = self.model, self.data
        spec = json.loads((TRIAL_SCENES_DIR / "cube_placing/neon3_targets.json").read_text())
        origin = d.site("table_frame")
        self.assertEqual(set(spec["positions_table_m"]), set("ABCDEF"))
        for letter, expected in spec["positions_table_m"].items():
            for axis in (0, 1):
                name = f"target_{letter}_{axis}"
                stroke = m.geom(name)
                self.assertEqual(stroke.bodyid[0], m.body("test_table").id)
                self.assertEqual((stroke.contype[0], stroke.conaffinity[0]), (0, 0))
                local = (d.geom(name).xpos - origin.xpos) @ origin.xmat.reshape(3, 3)
                np.testing.assert_allclose(local[:2], expected[:2], atol=1e-8)
                self.assertGreater(local[2], 0.)
                self.assertLess(local[2], .001)

    def test_recorded_cube_start_and_support(self):
        m, d = self.model, self.data
        start = (("cube_red_5cm", "C", .025), ("cube_blue_5cm", "B", .025),
                 ("cube_red_7cm", "F", .035), ("cube_blue_7cm", "E", .035))
        table = d.site("table_frame")
        normal = table.xmat.reshape(3, 3)[:, 2]
        support = set()
        for tag, (name, slot, half) in enumerate(start):
            self.assertEqual(m.joint(name + "_joint").type[0], mujoco.mjtJoint.mjJNT_FREE)
            self.assertEqual(m.geom(f"{name}_apriltag_{tag}").bodyid[0], m.body(name).id)
            np.testing.assert_allclose(m.geom(name + "_geom").size, half)
            centre = d.geom(f"target_{slot}_0").xpos
            delta = d.body(name).xpos - centre
            np.testing.assert_allclose(delta, normal * (half - .00015), atol=1e-8)
            support.add(frozenset((m.geom("table_top").id, m.geom(name + "_geom").id)))
        self.assertTrue({frozenset(c.geom) for c in d.contact} <= support)
        mujoco.mj_step(m, d, nstep=500)
        self.assertFalse(d.warning.number.any())
        self.assertEqual({frozenset(c.geom) for c in d.contact}, support)
        for name, slot, _ in start:
            delta = d.body(name).xpos - d.geom(f"target_{slot}_0").xpos
            local = delta @ table.xmat.reshape(3, 3)
            np.testing.assert_allclose(local[:2], 0., atol=.00005)

    def test_open_stage_and_mounts(self):
        m, d = self.model, self.data
        self.assertEqual((m.nu, m.nsensor, m.neq), (59, 32, 0))
        for fragment in (b"robotiq", b"knuckle", b"/RoboKitchen_1/", b"_024_0_Holzverkleidung_",
                         b"Vangsta_", b"IKEA_Tobias_Chair_"):
            self.assertNotIn(fragment, m.names)
        top = d.geom("table_top")
        half_size = m.geom("table_top").size
        carriages = [d.body(f"/World/Elmo/Arm_{arm}/Carriage").xpos for arm in (1, 2)]
        self.assertAlmostEqual(np.linalg.norm(carriages[1] - carriages[0]), .76, delta=.001)
        for arm, side in ((1, "right"), (2, "left")):
            wrist = m.body(f"/World/Robots/Arm_{arm}/root_joint/end_effector_link")
            palm = m.body(f"/World/Robots/Arm_{arm}/LEAP_{side}/palm")
            self.assertEqual(palm.parentid[0], wrist.id)
            wrist_pos = d.body(wrist.id).xpos
            self.assertGreater(carriages[arm - 1][1], wrist_pos[1])
            self.assertGreater(wrist_pos[1], top.xpos[1])
            for finger in ("if", "mf", "rf", "th"):
                tip = d.geom(f"{side}_{finger}_tip").xpos
                local = (tip - top.xpos) @ top.xmat.reshape(3, 3)
                self.assertTrue(np.all(np.abs(local[:2]) < half_size[:2]))
                self.assertGreater(local[2], half_size[2])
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
