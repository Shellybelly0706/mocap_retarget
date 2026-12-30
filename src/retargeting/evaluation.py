"""Measure simulated motion and contact separately from the human and IK priors."""
from pathlib import Path

import mujoco as mj
import numpy as np

from common.reporting import write_json
from retargeting.mappings.robokitchen import CUBES
from retargeting.physics import Dynamics


def evaluate(folder, save=False):
    """Integrate all the original intervals. No grasp or lift is required to pass."""
    folder = Path(folder)
    sim = Dynamics(folder)
    m, d = sim.model, sim.data
    with np.load(folder / "hand_motion.npz") as f:
        rows, frames = f["source_rows"], f["source_video_frames"]
        side = f["active_hand"]
    cube_ids = [m.geom(name + "_geom").id for name in CUBES]
    cube_idx = np.full(m.ngeom, -1, dtype=int)
    cube_idx[cube_ids] = np.arange(len(CUBES))
    hand = np.array([m.geom(j).name.startswith(("left_", "right_")) for j in range(m.ngeom)])
    # Accumulate normal impulses over every substep, including contacts between
    # source frames. Row i covers (i-1, i]. Only the initial frame has no preceding interval.
    impulse = np.zeros((len(rows), len(CUBES)))
    peak = np.zeros_like(impulse)
    wrench = np.empty(6)

    def contacts(model, data):
        pairs = data.contact.geom
        cubes = cube_idx[pairs]
        mask = ((cubes[:, 0] >= 0) & hand[pairs[:, 1]]) | ((cubes[:, 1] >= 0) & hand[pairs[:, 0]])
        for contact in np.flatnonzero(mask):
            j = cubes[contact].max()
            mj.mj_contactForce(model, data, contact, wrench)
            impulse[i, j] += wrench[0] * model.opt.timestep
            peak[i, j] = max(peak[i, j], wrench[0])

    sim.on_step = contacts
    qpos, qvel, ctrl, cubes = [], [], [], []
    for i in range(len(rows)):
        sim.seek(i)
        qpos.append(d.qpos.copy())
        qvel.append(d.qvel.copy())
        ctrl.append(d.ctrl.copy())
        table = d.site("table_frame")
        axes = table.xmat.reshape(3, 3)
        cubes.append((d.geom_xpos[cube_ids] - table.xpos) @ axes)
    if sim.substeps != round((sim.stamps[-1] - sim.stamps[0]) * 1e-9 / m.opt.timestep):
        raise AssertionError("Simulation time is discontinuous")
    arms = [sim.q[j] for j in range(m.nu) if m.actuator(j).name.startswith("Arm_")]
    changes = np.abs(np.diff(np.asarray(qpos)[:, arms], axis=0))
    report = dict(max_arm_step_rad=float(changes.max()),
                  max_arm_step_at_clip_change_rad=float(changes[np.diff(sim.clips) != 0].max(initial=0.)),
                  frames=len(rows), substeps=sim.substeps, timestep_s=m.opt.timestep,
                  min_contact_distance_mm=1000 * sim.min_distance, warnings=int(d.warning.number.sum()),
                  hand_cube_intervals=int(np.count_nonzero(impulse.sum(axis=1) > 0)),
                  hand_cube_peak_point_force_N=peak.max())
    if save:
        np.savez_compressed(folder / "physics.npz", timestamp_ns=sim.stamps, source_rows=rows,
                            source_video_frames=frames, clip_id=sim.clips, active_hand=side,
                            qpos=qpos, qvel=qvel, ctrl=ctrl, cube_names=CUBES, cube_centres_table_m=cubes,
                            hand_cube_normal_impulse_Ns=impulse, hand_cube_peak_point_force_N=peak)
        write_json(folder / "physics.json", report)
    return report
