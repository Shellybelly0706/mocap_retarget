"""Synthetic C3D captures written through the independent ezc3d API."""

import ezc3d
import numpy as np


def write_capture(path, labels, frames, units="mm", rate=120, first_frame=1):
    points = np.asarray(frames, dtype=float)
    capture = ezc3d.c3d()
    capture["parameters"]["POINT"]["RATE"]["value"] = [float(rate)]
    capture["parameters"]["POINT"]["LABELS"]["value"] = list(labels)
    capture["parameters"]["POINT"]["UNITS"]["value"] = [units]
    xyz = np.ones((4, len(labels), len(points)))
    xyz[:3] = points[:, :, :3].transpose(2, 1, 0)
    capture["data"]["points"] = xyz
    capture["data"]["meta_points"]["residuals"] = points[:, :, 3].T[None].copy()
    capture["header"]["points"]["first_frame"] = first_frame
    capture.write(str(path))
    return path
