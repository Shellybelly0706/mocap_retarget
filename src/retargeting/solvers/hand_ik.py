"""Simultaneous bounded wrist and four-finger IK for one Kinova/LEAP chain."""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear

from retargeting.mappings.hand import hand_goals
from retargeting.mappings.robokitchen import CUBES


def cube_reference(data, poses):
    """Place tracked reference objects for offline IK and visual comparison only."""
    table = data.site("table_frame")
    R = table.xmat.reshape(3, 3)
    for name, pose in zip(CUBES, poses, strict=True):
        joint = data.joint(name + "_joint")
        joint.qpos[:3] = table.xpos + R @ pose[:3, 3]
        mj.mju_mat2Quat(joint.qpos[3:], (R @ pose[:3, :3]).ravel())


def wrist_path(q, dt, max_speed=3.6):
    """Fit a smooth reference in the original time base, limiting wrist speed."""
    # The unknowns are the first position and the subsequent increments.
    # The wrist motors have 9 Nm torque limits and 2 Nms/rad damping.
    # Leave headroom for gravity and contact below the 4.5 rad/s no-load rate.
    cumulative = np.tri(len(q))
    matrix = np.vstack((cumulative, 1.5 * np.diff(cumulative, n=2, axis=0)))
    bound = np.r_[np.inf, dt * max_speed]
    fit = lsq_linear(matrix, np.r_[q, np.zeros(len(q)-2)], bounds=(-bound, bound), method="bvls")
    if not fit.success:
        raise RuntimeError(f"Wrist smoothing failed: {fit.message}")
    return fit.x.cumsum()


class HandIK:
    def __init__(self, model, data, side):
        self.model, self.data, self.side = model, data, side
        arm = "Arm_1" if side == "right" else "Arm_2"
        robot = f"/World/Robots/{arm}"
        self.table = model.geom("table_top").id
        self.palm = model.body(f"{robot}/LEAP_{side}/palm").id
        self.wrist = model.body(f"{robot}/root_joint/end_effector_link").id
        self.tips = [model.geom(f"{side}_{digit}_tip").id for digit in ("if", "mf", "rf", "th")]
        self.dips = model.geom_bodyid[self.tips]
        names = [f"{arm}_joint_{i}" for i in range(1, 7)]
        names.extend(model.actuator(i).name for i in range(model.nu)
                     if model.actuator(i).name.startswith(side + "_"))
        actuators = [model.actuator(name).id for name in names]
        joints = model.actuator_trnid[actuators, 0]
        self.q = model.jnt_qposadr[joints]
        self.v = model.jnt_dofadr[joints]
        self.offset = model.numeric("joint_home_offsets").data[self.q]
        self.lo, self.hi = model.actuator_ctrlrange[actuators].T.copy()
        limited = model.jnt_limited[joints].astype(bool)
        self.lo[limited] = np.maximum(self.lo[limited], model.jnt_range[joints[limited], 0])
        self.hi[limited] = np.minimum(self.hi[limited], model.jnt_range[joints[limited], 1])
        self.active = np.array([model.body(i).name.startswith(robot + "/") for i in range(model.nbody)])
        self.J = np.zeros((6, model.nv))
        self.I = np.eye(len(joints))
        self.origin = data.site("table_frame").xpos.copy()
        self.frame = data.site("table_frame").xmat.reshape(3, 3).copy()

    def jac(self, body, point):
        mj.mj_jac(self.model, self.data, self.J[:3], self.J[3:], point, body)
        return self.J[:, self.v]

    def collision_rows(self, table_clearance=0.):
        rows, errors = [], []
        for c in self.data.contact:
            body1, body2 = self.model.geom_bodyid[c.geom]
            gap = table_clearance if self.table in c.geom else 0.
            if c.dist >= gap or not (self.active[body1] or self.active[body2]):
                continue
            normal = c.frame[:3]
            J = self.jac(body2, c.pos)[:3] - self.jac(body1, c.pos)[:3]
            rows.append(normal @ J)
            errors.append(gap - c.dist)
        return rows, errors

    def solve(self, wrist, palm, fingers, angles, valid, wrist_valid, first):
        d, m = self.data, self.model
        previous = d.qpos[self.q].copy()
        q = previous.copy()
        prior = np.clip(angles - self.offset[6:], self.lo[6:], self.hi[6:])
        if first:
            q[6:] = prior
        # Landmarks remain in metric table space. A modest wrist clearance
        # accommodates the larger Kinova flange and the LEAP distal pads.
        wrist_world = self.origin + self.frame @ (wrist + [0, 0, .045])
        palm_world = self.frame @ palm
        tips = fingers[:, -1].copy()
        tips[:, 2] += .006
        tips[:, 2] = np.maximum(tips[:, 2], .018)
        targets = self.origin + tips @ self.frame.T
        distal = self.origin + (fingers[:, -2] + [0, 0, .018]) @ self.frame.T
        weights = np.where(valid, 1., .35)
        for iteration in range(40 if first else 12):
            d.qpos[self.q] = q
            mj.mj_fwdPosition(m, d)
            jw = self.jac(self.wrist, d.xpos[self.wrist])
            rot = Rotation.from_matrix(palm_world @ d.xmat[self.palm].reshape(3, 3).T)
            w = .6 if wrist_valid else .25
            rows = [w * jw[:3], .060 * jw[3:], .023 * self.I[6:]]
            rhs = [w * (wrist_world - d.xpos[self.wrist]), .060 * rot.as_rotvec(), .023 * (prior - q[6:])]
            for i, g in enumerate(self.tips):
                body = self.dips[i]
                for point, target, weight in ((d.geom_xpos[g], targets[i], weights[i]),
                                              (d.xpos[body], distal[i], .3 * weights[i])):
                    rows.append(weight * self.jac(body, point)[:3])
                    rhs.append(weight * (target - point))
            if not first:
                rows.append(.040 * self.I)
                rhs.append(.040 * (previous - q))
            contacts, depth = self.collision_rows()
            if contacts and (not first or iteration >= 16):
                rows.append(3. * np.asarray(contacts))
                rhs.append(3. * np.asarray(depth))
            J = np.vstack(rows)
            H = J.T @ J + .025**2 * self.I
            b = J.T @ np.concatenate(rhs)
            step = np.linalg.solve(H, b)
            # Re-solve at an active bound rather than repeatedly asking a
            # saturated joint to account for motion along another axis.
            fixed = ((q <= self.lo + 1e-6) & (step < 0)) | ((q >= self.hi - 1e-6) & (step > 0))
            if fixed.any():
                H[fixed, :] = self.I[fixed, :]
                b[fixed] = 0
                step = np.linalg.solve(H, b)
            q = np.clip(q + step * min(.75, .24 / max(abs(step).max(), 1e-8)), self.lo, self.hi)
            if np.linalg.norm(step) < .0005:
                break
        d.qpos[self.q] = q
        return q

    def separate(self, tolerance=.00005, table_clearance=0.):
        """Project residual overlaps out of the hand. Objects remain observations."""
        for _ in range(24):
            mj.mj_fwdPosition(self.model, self.data)
            rows, depth = self.collision_rows(table_clearance)
            if max(depth, default=0.) < tolerance:
                break
            J = np.asarray(rows)
            # Prefer local finger corrections over sweeping the whole arm.
            metric = np.diag([.035] * 6 + [.006] * 16)
            step = np.linalg.solve(J.T @ J + metric**2, J.T @ (np.array(depth) + .00004))
            q = self.data.qpos[self.q]
            self.data.qpos[self.q] = np.clip(q + np.clip(step, -.08, .08), self.lo, self.hi)
        mj.mj_fwdPosition(self.model, self.data)

    def clip(self, clip, source):
        index = 0 if self.side == "left" else 1
        part = slice(clip.start, clip.stop)
        wrist, fingers = (source[k][part, index] for k in ("wrist", "fingers"))
        palms, angles = hand_goals(wrist, fingers, self.side)
        raw = []
        for t, row in enumerate(range(clip.start, clip.stop)):
            cube_reference(self.data, source["cube_reference"][row])
            q = self.solve(wrist[t], palms[t], fingers[t], angles[t],
                              source["tip_valid"][row, index], source["wrist_valid"][row, index], t == 0)
            raw.append(q)
        # Symmetric refinement avoids carrying a causal lag through each transfer.
        smooth = gaussian_filter1d(raw, 1.4, axis=0, mode="nearest")
        refined = []
        for t, q in enumerate(smooth):
            row = t + clip.start
            cube_reference(self.data, source["cube_reference"][row])
            self.data.qpos[self.q] = q
            refined.append(self.solve(wrist[t], palms[t], fingers[t], angles[t],
                                      source["tip_valid"][row, index], source["wrist_valid"][row, index], False))
        # A low Cartesian error can hide a wrist flip. Fit a reachable roll
        # trajectory and let the other joints recover the fingertip targets.
        smooth = gaussian_filter1d(refined, 1., axis=0, mode="nearest")
        dt = np.diff(source["timestamp_ns"][part]) * 1e-9
        for t, q in enumerate(smooth):
            cube_reference(self.data, source["cube_reference"][clip.start + t])
            self.data.qpos[self.q] = q
            self.separate()
            smooth[t] = self.data.qpos[self.q]
        for j in (3, 4, 5):
            smooth[:, j] = wrist_path(smooth[:, j], dt)
        bounded = []
        roll_bounds = self.lo[3], self.hi[3]
        try:
            for t, q in enumerate(smooth):
                row = clip.start + t
                cube_reference(self.data, source["cube_reference"][row])
                self.data.qpos[self.q] = q
                self.lo[3] = self.hi[3] = np.clip(q[3], *roll_bounds)
                bounded.append(self.solve(wrist[t], palms[t], fingers[t], angles[t],
                                          source["tip_valid"][row, index], source["wrist_valid"][row, index], False))
        finally:
            self.lo[3], self.hi[3] = roll_bounds
        for row, q in enumerate(gaussian_filter1d(bounded, .9, axis=0, mode="nearest"), clip.start):
            cube_reference(self.data, source["cube_reference"][row])
            self.data.qpos[self.q] = q
            self.separate()
            # Keep the servo reference off the table's contact margin.
            self.separate(table_clearance=self.model.geom_margin[self.table])
            yield row, (self.data.geom_xpos[self.tips] - self.origin) @ self.frame
