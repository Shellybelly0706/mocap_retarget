"""Recorded Neon glasses and gaze in the human observer viewport."""
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from common.camera.calibration import load_recording_camera_calibration
from postprocessing.rendering.gaze import GazeOverlay


def skin_hit(vertices, faces, origin, ray):
    """First intersection with the fitted skin, which mj_ray ignores."""
    a, b, c = vertices[faces].transpose(1, 0, 2)
    edge, other = b - a, c - a
    cross = np.cross(ray, other)
    det = np.einsum("ij,ij->i", edge, cross)
    inv = np.divide(1., det, out=np.zeros_like(det), where=abs(det) > 1e-12)
    offset = origin - a
    u = np.einsum("ij,ij->i", offset, cross) * inv
    normal = np.cross(offset, edge)
    v = (normal @ ray) * inv
    t = np.einsum("ij,ij->i", other, normal) * inv
    valid = (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    return t[valid].min(initial=np.inf)


class Neon:
    def __init__(self, source, model, mesh):
        report = json.loads((source / "report.json").read_text())
        if "vision_calibration" not in report:
            raise ValueError("Neon playback requires vision_calibration")
        with np.load(source / "poses.npz") as poses:
            if not (np.array_equal(poses["timestamp_ns"], mesh.timestamps) and
                    np.array_equal(poses["source_video_frames"], mesh.source_frames)):
                raise ValueError("Neon and SMPL-X timelines differ")
            self.glasses = poses["calibrated_glasses"]
            camera = poses["calibrated_camera"]
            self.worn_pose = poses["wear_head_valid"] & np.isfinite(self.glasses).all(axis=(1, 2))
        calibration = load_recording_camera_calibration(Path(report["recording"]))
        samples = GazeOverlay(source, report["recording"], mesh.timestamps, calibration).samples
        valid = self.worn_pose & samples["valid"] & np.isfinite(camera).all(axis=(1, 2))
        self.origins = np.ascontiguousarray(camera[:, :3, 3])
        self.rays = np.full_like(self.origins, np.nan)
        if valid.any():
            xy = cv2.undistortPointsIter(samples["native_xy"][valid, None, :], calibration.matrix,
                                         calibration.distortion, None, None,
                                         (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-12))
            directions = np.column_stack((xy[:, 0], np.ones(len(xy))))
            directions /= np.linalg.norm(directions, axis=1, keepdims=True)
            self.rays[valid] = np.einsum("nij,nj->ni", camera[valid, :3, :3], directions)
        self.id = int(model.body("neon_glasses").mocapid[0])
        self.geoms = np.flatnonzero(model.geom_group == 3)
        self.alpha = model.geom_rgba[self.geoms, 3].copy()
        self.segment = None

    def update(self, model, data, mesh, row):
        self.segment = None
        model.geom_rgba[self.geoms, 3] = self.alpha if self.worn_pose[row] else 0
        if self.worn_pose[row]:
            pose = self.glasses[row]
            data.mocap_pos[self.id] = pose[:3, 3]
            mj.mju_mat2Quat(data.mocap_quat[self.id], pose[:3, :3].ravel())
        mj.mj_forward(model, data)
        origin, ray = self.origins[row], self.rays[row]
        if not np.isfinite(ray).all():
            return
        # The Neon sample is a pixel, not a measured depth. Intersect visible
        # surfaces and exclude the eyewear itself from the scene-camera ray.
        groups = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        distance = mj.mj_ray(model, data, origin, ray, groups, True, -1, None)
        skin = skin_hit(mesh.vertices[row], mesh.faces, origin, ray)
        distance = min(skin, distance if distance >= 0 else np.inf)
        if np.isfinite(distance):
            self.segment = origin, origin + distance * ray

    def draw(self, scene):
        if self.segment is None or scene.ngeom + 2 > scene.maxgeom:
            return
        start, end = self.segment
        line, dot = scene.geoms[scene.ngeom], scene.geoms[scene.ngeom+1]
        mj.mjv_initGeom(line, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), start, np.eye(3).ravel(),
                        np.array([1., .16, .08, .68]))
        mj.mjv_connector(line, mj.mjtGeom.mjGEOM_CAPSULE, .00165, start, end)
        mj.mjv_initGeom(dot, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, .009), end, np.eye(3).ravel(),
                        np.array([1., .025, .015, 1.]))
        dot.emission = .65
        scene.ngeom += 2
