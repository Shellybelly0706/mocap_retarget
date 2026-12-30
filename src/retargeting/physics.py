"""Actuator-driven, checkpointable MuJoCo replay on the original timeline."""
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator

from retargeting.mappings.robokitchen import CUBES
from retargeting.solvers.hand_ik import HandIK

STATE = mj.mjtState.mjSTATE_INTEGRATION


class PhysicsStop(RuntimeError):
    """Stop at a safe checkpoint instead of displaying an invalid step."""


def physical_model(path):
    # Margins must be present when compiling the collision acceleration tree.
    spec = mj.MjSpec.from_file(str(path))
    for geom in spec.geoms:
        if not (geom.contype or geom.conaffinity):
            continue
        if geom.name.startswith(("left_", "right_", "/World/Robots/Arm_")):
            geom.margin = .0012
        elif geom.name.startswith("cube_") or geom.name in ("table_top", "/World/Ground"):
            geom.margin = .004 if geom.name == "/World/Ground" else .00065
        else:
            continue
        geom.solref[:] = [.002, 1.]
        geom.solimp[:3] = [.97, .995, .001]
    model = spec.compile()
    model.opt.timestep = .00075
    model.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    model.opt.impratio = 10
    disabled = mj.mjtDisableBit
    if (model.opt.disableflags & (disabled.mjDSBL_GRAVITY | disabled.mjDSBL_CONTACT |
                                  disabled.mjDSBL_CONSTRAINT | disabled.mjDSBL_ACTUATION)
            or model.opt.gravity[2] >= 0):
        raise ValueError("This player requires gravity, constraints, contacts and actuators")
    return model


class Dynamics:
    """Initialize once. Clip markers never change the physical state."""
    def __init__(self, folder, on_step=None):
        self.on_step = on_step
        folder = Path(folder).resolve()
        self.model = model = physical_model(folder / "hand_motion.xml")
        self.data = mj.MjData(model)
        with np.load(folder / "hand_motion.npz") as f:
            self.clips = f["clip_id"]
            self.stamps = f["timestamp_ns"]
        if model.nkey != len(self.stamps) + 1 or np.any(np.diff(self.stamps) <= 0):
            raise ValueError("Inconsistent motion keys or timestamps")
        joints = model.actuator_trnid[:, 0]
        self.q = model.jnt_qposadr[joints]
        self.v = model.jnt_dofadr[joints]
        self.kp = model.actuator_gainprm[:, 0]
        self.max_error = np.array([.50 if model.actuator(i).name.startswith("Arm_") else .19
                                   for i in range(model.nu)])
        damping = model.dof_damping[self.v] - model.actuator_biasprm[:, 2]
        self.starts = np.r_[0, np.flatnonzero(np.diff(self.clips)) + 1]
        self.commands = [None] * len(self.stamps)
        dt = model.opt.timestep
        times = (self.stamps - self.stamps[0]) * 1e-9
        curve = PchipInterpolator(times, model.key_ctrl[1:], axis=0)
        steps = np.rint(times / dt).astype(int)
        t = np.arange(steps[-1]) * dt
        # Velocity feed-forward compensates for joint and servo damping.
        u = curve(t) + np.clip(curve(t, 1), -5., 5.) * damping / self.kp
        for i, (a, b) in enumerate(zip(steps, steps[1:]), 1):
            self.commands[i] = u[a:b]
        self.checkpoints = []
        self.substeps = 0
        self.min_distance = np.inf

    def snapshot(self):
        state = np.empty(mj.mj_stateSize(self.model, STATE))
        mj.mj_getState(self.model, self.data, state, STATE)
        return state

    def restore(self, state):
        mj.mj_setState(self.model, self.data, state, STATE)
        mj.mj_forward(self.model, self.data)

    def _initialize(self):
        m, d = self.model, self.data
        mj.mj_resetDataKeyframe(m, d, 1)
        d.time = 0.
        mj.mj_forward(m, d)
        # Reconstructed objects may start a fraction of a millimetre below
        # the surface. Correct only the initial height along the table normal.
        table = d.geom("table_top")
        n = table.xmat.reshape(3, 3)[:, 2]
        for name in CUBES:
            g = d.geom(name + "_geom")
            extent = abs(n @ g.xmat.reshape(3, 3)) @ m.geom_size[g.id]
            gap = (g.xpos - table.xpos) @ n - m.geom_size[table.id, 2] - extent
            clearance = m.geom_margin[table.id] + m.geom_margin[g.id]
            d.joint(name + "_joint").qpos[:3] += n * max(0., clearance - gap)
        mj.mj_forward(m, d)
        for side in ("left", "right"):
            HandIK(m, d, side).separate(tolerance=1e-10)
        mj.mj_forward(m, d)
        self._check()

    def _check(self):
        d = self.data
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise PhysicsStop("Invalid MuJoCo state")
        if d.ncon:
            distance = d.contact.dist.min()
            self.min_distance = min(self.min_distance, distance)
            if distance < 0:
                a, b = d.contact[int(d.contact.dist.argmin())].geom
                names = [self.model.geom(i).name for i in (a, b)]
                raise PhysicsStop(f"{names[0]} / {names[1]} overlap {-1000*distance:.4f} mm")

    def _advance(self, commands):
        m, d = self.model, self.data
        lo, hi = m.actuator_ctrlrange.T
        for target in commands:
            q = d.qpos[self.q]
            error = target + d.qfrc_bias[self.v] / self.kp - q
            d.ctrl[:] = np.clip(q + np.clip(error, -self.max_error, self.max_error), lo, hi)
            mj.mj_step(m, d)
            # mj_step reports contacts at the beginning of each step. Also
            # evaluate the final integrated state before caching or rendering.
            self._check()
            self.substeps += 1
            if self.on_step is not None:
                self.on_step(m, d)
        mj.mj_forward(m, d)
        self._check()

    def seek(self, index):
        """Every cached frame has a single history starting at frame zero."""
        if not 0 <= index < len(self.stamps):
            raise IndexError(index)
        if index < len(self.checkpoints):
            self.restore(self.checkpoints[index])
            return
        previous = self.snapshot()
        try:
            if not self.checkpoints:
                self._initialize()
                self.checkpoints.append(self.snapshot())
            else:
                self.restore(self.checkpoints[-1])
            while len(self.checkpoints) <= index:
                self._advance(self.commands[len(self.checkpoints)])
                self.checkpoints.append(self.snapshot())
        except PhysicsStop:
            self.restore(previous)
            raise
