"""Rigid CAD glasses attached to the selected reconstructed optical frame."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from utils.paths import ASSETS_DIR
from utils.test_scene.xml import _expanded_xml


def attach_glasses_to_camera(scene_root, camera_body):
    """Append CAD meshes under MuJoCo's camera body, expressed in OpenGL axes.

    T_world_CAD = T_world_CV @ inverse(T_CAD_CV). The parent camera body uses
    OpenGL axes, so its fixed child transform also includes CV_from_GL.
    The CAD lens-opening origin is a visual approximation, not a new calibration.
    """
    directory = ASSETS_DIR / "neon"
    reference = json.loads((directory / "geometry.json").read_text())["camera_reference"]
    cad_from_cv = np.eye(4)
    cad_from_cv[:3, :3] = reference["rotation_cad_from_opencv"]
    cad_from_cv[:3, 3] = reference["position_cad_m"]
    gl_from_cv = np.diag([1., -1., -1., 1.])
    gl_from_cad = gl_from_cv @ np.linalg.inv(cad_from_cv)
    neon = _expanded_xml(directory / "neon.xml")
    for mesh in neon.find("asset"):
        scene_root.find("asset").append(mesh)
    body = neon.find("worldbody/body")
    body.set("pos", " ".join(map(str, gl_from_cad[:3, 3])))
    quat = Rotation.from_matrix(gl_from_cad[:3, :3]).as_quat()[[3, 0, 1, 2]]
    body.set("quat", " ".join(map(str, quat)))
    for geom in body.iter("geom"):
        geom.set("group", "3")
    # Keep optical/IMU reference bodies, without a second camera or debug sites.
    for node in body.iter("body"):
        for child in list(node):
            if child.tag in ("site", "camera"):
                node.remove(child)
    camera_body.append(body)
