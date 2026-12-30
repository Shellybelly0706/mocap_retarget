"""Offline 1210/3 hand motion on the fixed-base Kinova and LEAP simulation."""
from dataclasses import asdict, replace
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d

from common.reporting import write_json
from retargeting.mappings.robokitchen import task_xml, vector, SPACING, TABLE_ADVANCE
from retargeting.solvers.hand_ik import HandIK, cube_reference, wrist_path
from retargeting.sources.cube_placing import load


def continuous_ik(model, clips, source):
    """Solve each arm across the task, including the observed handover."""
    rows = np.arange(clips[0].start, clips[-1].stop)
    segments = np.searchsorted([c.start for c in clips], rows, side="right") - 1
    states = np.tile(model.qpos0, (len(rows), 1))
    solvers = {}
    for side in dict.fromkeys(c.side for c in clips):
        indices = [i for i, c in enumerate(clips) if c.side == side]
        first, last = indices[0], indices[-1]
        # Both arms move during the switch. Outside its active span, hold the
        # nearest solved pose, avoiding an excursion to the default posture.
        start = clips[first-1].stop if first else rows[0]
        stop = clips[last+1].start if last+1 < len(clips) else rows[-1]+1
        span = replace(clips[first], start=start, stop=stop)
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        solver = solvers[side] = HandIK(model, data, side)
        for row, _ in solver.clip(span, source):
            states[row-rows[0], solver.q] = data.qpos[solver.q]
        lo, hi = start-rows[0], stop-rows[0]
        states[:lo, solver.q] = states[lo, solver.q]
        states[hi:, solver.q] = states[hi-1, solver.q]

    # Recheck both chains together, including the otherwise stationary hand.
    tips, depths = [], []
    for i, row in enumerate(rows):
        solver = solvers[clips[segments[i]].side]
        data = solver.data
        data.qpos[:] = states[i]
        cube_reference(data, source["cube_reference"][row])
        mj.mj_forward(model, data)
        if data.warning.number.any() or not np.isfinite(data.qpos).all():
            raise RuntimeError(f"Invalid MuJoCo state at source row {row}")
        states[i] = data.qpos
        tips.append((data.geom_xpos[solver.tips] - solver.origin) @ solver.frame)
        depths.append(max((-c.dist for c in data.contact if c.dist < 0 and
                           any(h.active[model.geom_bodyid[c.geom]].any() for h in solvers.values())), default=0.))
    return rows, segments, states, tips, depths


def servo_targets(reference, names, stamps):
    """Limit target motion across the entire take without moving timestamps."""
    dt = np.diff(stamps) * 1e-9
    targets = reference.copy()
    for j, name in enumerate(names):
        if not name.startswith(("Arm_", "left_", "right_")):
            continue
        speed, sigma = (3., 1.5) if name.startswith("Arm_") else (5., 1.)
        path = targets[:, j]
        if np.any(np.abs(np.diff(path)) > speed * dt):
            path = wrist_path(path, dt, max_speed=speed)
        targets[:, j] = gaussian_filter1d(path, sigma, mode="nearest")
    return targets


def retarget(scene, output):
    """Emit a continuous task trajectory with six navigation markers. No control loop or hardware connection."""
    scene, output = Path(scene).resolve(), Path(output).resolve()
    clips, source = load(scene)
    output.mkdir(parents=True, exist_ok=False)
    xml = output / "hand_motion.xml"
    root = task_xml(xml)
    spec = mj.MjSpec.from_file(str(xml))
    # Clearance used by the final IK projection only. The physical contact
    # model has its own smaller margins and is compiled independently.
    spec.geom("table_top").margin = .0025
    model = spec.compile()
    keys = root.find("keyframe")
    rows, segments, states, tips, depths = continuous_ik(model, clips, source)
    selected = {k: v[rows] for k, v in source.items()}
    stamps = selected["timestamp_ns"]
    # key_qpos preserves the geometric IK solution and observed cubes.
    # key_ctrl is the smooth servo target. Only the very first pose initializes physics.
    actuator_names = [model.actuator(i).name for i in range(model.nu)]
    robot = [i for i, n in enumerate(actuator_names) if n.startswith(("Arm_", "left_", "right_"))]
    indices = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    controls = servo_targets(states[:, indices], actuator_names, stamps)
    if len(robot) != 44 or not np.isfinite(controls).all():
        raise ValueError("Unexpected output channels or invalid targets")
    controls = np.clip(controls, *model.actuator_ctrlrange.T)
    for i, (q, u) in enumerate(zip(states, controls)):
        frame = selected["source_video_frames"][i]
        name = f"{segments[i] + 1}_{clips[segments[i]].side}_neon_{frame}"
        ET.SubElement(keys, "key", name=name, time=str((int(stamps[i]) - int(stamps[0])) * 1e-9),
                      qpos=vector(q), ctrl=vector(u))
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(xml, encoding="utf-8", xml_declaration=True)
    offsets = model.numeric("joint_home_offsets").data[indices[robot]]
    np.savez_compressed(output / "hand_motion.npz", **selected, source_rows=rows, clip_id=segments,
                        active_hand=[clips[k].side for k in segments], actuator_names=np.array(actuator_names)[robot],
                        joint_names=[model.joint(model.actuator_trnid[i, 0]).name for i in robot],
                        robot_qpos_rad=controls[:, robot], native_joint_offsets_rad=offsets,
                        sim_reference_qpos=states, robot_tips_table_m=tips,
                        max_overlap_m=depths)
    report = dict(source=str(scene), mode="Continuous dual-arm tracking with clip markers. See physics.json and physics.npz for simulated motion.",
                  frames=len(rows), clips=[asdict(c) for c in clips], tip_order=["index", "middle", "ring", "thumb"],
                  shoulder_spacing_m=SPACING, fixed_lift_m=.5, table_advance_m=TABLE_ADVANCE,
                  peak_overlap_mm=float(max(depths)*1000))
    write_json(output / "report.json", report)
    return report
