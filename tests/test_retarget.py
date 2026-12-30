"""Reproduce the 1210/3 task hand gestures on the fixed-base MuJoCo rig.

Run from mocap_torch with
    python tests/test_retarget.py
    python tests/test_retarget.py --pipeline table-cubes-demo --headless
"""
import argparse
from datetime import datetime
import os
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "glfw")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mujoco as mj
import numpy as np

from common.paths import DATA_DIR
from pipeline.cli import recording_paths, select_result
from retargeting.mappings.robokitchen import CUBES, SPACING, task_xml, vector
from retargeting.evaluation import evaluate
from retargeting.neon import skin_hit
from retargeting.physics import Dynamics, PhysicsStop
from retargeting.recording import retarget
from retargeting.solvers.hand_ik import wrist_path
from retargeting.sources.cube_placing import windows


def check_rig(model):
    """Probe each pad against every cube on disposable data."""
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    if model.nmocap or any("LiftJoint" in model.joint(j).name for j in range(model.njnt)):
        raise AssertionError("Carriages or lifts are still movable")
    carts = [data.body(f"/World/Elmo/Arm_{i}/Carriage").xpos.copy() for i in (1, 2)]
    np.testing.assert_allclose(np.linalg.norm(carts[1] - carts[0]), SPACING, atol=.001)
    for side in ("left", "right"):
        for digit in ("if", "mf", "rf", "th"):
            tip = model.geom(f"{side}_{digit}_tip").id
            for name in CUBES:
                mj.mj_resetData(model, data)
                mj.mj_forward(model, data)
                cube = model.geom(name + "_geom").id
                q = data.joint(name + "_joint").qpos
                q[:3] = data.geom_xpos[tip] + [0, 0, model.geom_size[cube, 2] + .003]
                q[3:] = [1, 0, 0, 0]
                mj.mj_forward(model, data)
                if not any(set(c.geom) == {tip, cube} for c in data.contact):
                    raise AssertionError(f"Missing collision between {model.geom(tip).name} and {name}")


def check_motion(scene, output):
    model = mj.MjModel.from_xml_path(str(output / "hand_motion.xml"))
    check_rig(model)
    with np.load(output / "hand_motion.npz") as result, np.load(scene / "poses.npz") as original:
        rows = result["source_rows"]
        if not np.all(np.diff(rows) == 1):
            raise AssertionError("Retargeting must keep every source row between tasks")
        np.testing.assert_array_equal(result["timestamp_ns"], original["timestamp_ns"][rows])
        np.testing.assert_array_equal(result["source_video_frames"], original["source_video_frames"][rows])
        np.testing.assert_allclose(model.key_qpos[1:], result["sim_reference_qpos"], atol=1e-10)
        channels = [model.actuator(name).id for name in result["actuator_names"]]
        if len(channels) != 44 or any("lift" in name.lower() for name in result["actuator_names"]):
            raise AssertionError("Expected 12 arm and 32 LEAP channels only")
        joints = model.actuator_trnid[channels, 0]
        limited = model.jnt_limited[joints].astype(bool)
        qpos = result["robot_qpos_rad"]
        np.testing.assert_allclose(model.key_ctrl[1:, channels], qpos, atol=1e-10)
        speeds = np.abs(np.diff(qpos, axis=0)) / (np.diff(result["timestamp_ns"])[:, None] * 1e-9)
        arm = np.char.startswith(result["actuator_names"], "Arm_")
        if np.max(speeds[:, arm]) > 3.01 or np.max(speeds[:, ~arm]) > 5.01:
            raise AssertionError("Discontinuous servo targets")
        low, high = model.jnt_range[joints[limited]].T
        if not np.isfinite(qpos).all() or np.any((qpos[:, limited] < low - 1e-8) | (qpos[:, limited] > high + 1e-8)):
            raise AssertionError("Invalid joint targets")
        for segment in np.unique(result["clip_id"]):
            mask = result["clip_id"] == segment
            side = result["active_hand"][mask][0]
            fingers = np.char.startswith(result["actuator_names"], side + "_")
            if np.ptp(qpos[mask][:, fingers], axis=0).max() < .05:
                raise AssertionError(f"Static fingers in clip {segment}")
        if np.max(result["max_overlap_m"]) > .001:
            raise AssertionError("Robot penetration exceeds 1 mm")


class RetargetTests(unittest.TestCase):
    def test_wrist_smoothing_uses_source_intervals(self):
        dt = np.array([.02, .04, .03, .03])
        fitted = wrist_path([0., .1, 1., .3, -.5], dt)
        self.assertTrue(np.all(np.abs(np.diff(fitted)) <= 3.6 * dt + 1e-10))

    def test_locked_rig_and_collisions(self):
        with tempfile.TemporaryDirectory() as folder:
            xml = Path(folder) / "hand_motion.xml"
            task_xml(xml)
            model = mj.MjModel.from_xml_path(str(xml))
            check_rig(model)
            data = mj.MjData(model)
            mj.mj_forward(model, data)
            plates = [g for g in range(model.ngeom) if "_0_Montageplatte_" in model.geom(g).name
                      and "/Carriage/Geometry/" in model.geom(g).name]
            self.assertEqual(len(plates), 2)
            np.testing.assert_allclose(data.geom_xmat[plates[0]], data.geom_xmat[plates[1]], atol=1e-8)
            self.assertAlmostEqual(abs(np.diff(data.geom_xpos[plates, 0]).item()), SPACING, places=3)

    def test_gaze_intersects_nearest_visible_skin(self):
        triangle = np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]])
        vertices = np.vstack((triangle + [0., 0., -1.], triangle, triangle + [0., 0., 2.]))
        faces = np.arange(9).reshape(3, 3)
        ray = np.array([0., 0., -1.])
        self.assertAlmostEqual(skin_hit(vertices, faces, np.array([0., 0., .5]), ray), .5)
        self.assertTrue(np.isinf(skin_hit(vertices, faces, np.array([2., 0., .5]), ray)))

    def test_dynamic_scrub_and_gravity(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            xml = path / "hand_motion.xml"
            root = task_xml(xml)
            model = mj.MjModel.from_xml_path(str(xml))
            z = model.joint(CUBES[0] + "_joint").qposadr[0] + 2
            # The second clip begins with an impossible jump for the cube and
            # arm. Its key pose must never be copied into the physical state.
            joint = model.actuator("Arm_1_joint_1").trnid[0]
            shoulder = model.jnt_qposadr[joint]
            for i, height in enumerate((.05, .25, .35)):
                q = model.qpos0.copy()
                q[z] += height
                if i == 2:
                    q[shoulder] = 1.5
                ET.SubElement(root.find("keyframe"), "key", qpos=vector(q), ctrl=vector(np.zeros(model.nu)))
            ET.ElementTree(root).write(xml)
            np.savez(path / "hand_motion.npz", clip_id=[0, 0, 1], timestamp_ns=np.arange(3) * 30_000_000)
            sim = Dynamics(path)
            sim.seek(0)
            start = sim.data.qpos[z]
            sim.seek(2)
            falling = sim.data.qpos.copy()
            self.assertLess(falling[z], start - .01)
            self.assertLess(abs(falling[shoulder]), .05)
            self.assertAlmostEqual(sim.data.time, .06)
            self.assertEqual(sim.substeps, round(.06 / sim.model.opt.timestep))
            sim.seek(1)
            sim.seek(2)
            np.testing.assert_array_equal(sim.data.qpos, falling)
            self.assertGreaterEqual(sim.min_distance, 0.)
            # Simulate corrupt incoming state on a disposable copy.
            sim.data.qpos[z] = model.qpos0[z] - .005
            mj.mj_forward(sim.model, sim.data)
            with self.assertRaises(PhysicsStop):
                sim._check()

    def test_slow_redraw_and_end_of_playback(self):
        from retargeting.player import Player
        player = Player.__new__(Player)
        player.mode, player.fault, player.rate = "Play", "", 1.
        player.times = np.array([0., .033, .066])
        player.index, player.playhead = 0, 0.
        player.seek = lambda frame: setattr(player, "index", frame)
        for expected in [1, 2, 2]:
            player.last = 0.
            player.tick()
            self.assertEqual(player.index, expected)
        self.assertEqual(player.mode, "Pause")

    def test_missing_object_observations_do_not_choose_a_hand(self):
        times = np.arange(20) * 33_333_333
        events = [dict(cube=0, row=3, event="image motion confirmed"),
                  dict(cube=0, row=11, event="image-stationary supported placement")]
        with self.assertRaisesRegex(ValueError, "No supported motion"):
            list(windows(events, times, np.zeros((20, 2, 4, 3)), np.zeros((20, 4, 3)), np.full((20, 4), 4)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", choices=["table-cubes-demo"], help="build from a completed recording")
    parser.add_argument("--play", type=Path, help="play a previously exported folder")
    parser.add_argument("--headless", action="store_true", help="verify the export without opening any window")
    parser.add_argument("--result", type=Path, help="completed 1210/3 reconstruction directory")
    parser.add_argument("--output", type=Path, help="fresh folder under data by default")
    parser.add_argument("--video", action="store_true", help="also export a side-by-side MP4")
    args = parser.parse_args()
    if args.play or not args.pipeline:
        if args.result or args.output or args.video:
            parser.error("Use --pipeline table-cubes-demo to create a fresh export")
        folder = args.play
        if folder is None:
            reports = list((DATA_DIR / "1210/retargeting").glob("*/report.json"))
            if not reports:
                parser.error("Run once with --pipeline table-cubes-demo to build the motion")
            folder = max(reports, key=lambda p: p.stat().st_mtime_ns).parent
        if args.headless:
            info = evaluate(folder)
            print(f"Checked {info['frames']} frames, {info['substeps']} physics steps and {info['warnings']} warnings.")
        else:
            from retargeting.player import Player
            Player(folder).run()
        return
    recording, _, runs = recording_paths("1210/3")
    scene = select_result(recording, runs, args.result)
    output = (args.output or DATA_DIR / "1210/retargeting" / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    report = retarget(scene, output)
    check_motion(scene, output)
    print(f"{len(report['clips'])} clips, {report['frames']} frames, 32 contact probes passed", flush=True)
    physics = evaluate(output, save=True)
    print(f"Checked {physics['substeps']} physics steps, {physics['warnings']} warnings. Output in {output}",
          flush=True)
    if args.video:
        from retargeting.preview import render
        render(scene, output)
    if not args.headless:
        from retargeting.player import Player
        Player(output).run()


if __name__ == "__main__":
    main()
