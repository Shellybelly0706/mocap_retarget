"""Two MuJoCo viewports, registered by their tabletop frames."""
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from common.paths import CUBE_PLACING_DIR
from common.scene.geometry import add_table_targets
from postprocessing.rendering.body_mesh import WorldBodyMesh
from postprocessing.rendering.glasses import add_marker_glasses
from postprocessing.rendering.xml import _expanded_xml


def human_model(source):
    mesh = WorldBodyMesh(source.parent / "hands/body_global.npz")
    root = _expanded_xml(CUBE_PLACING_DIR / "scene.xml")
    add_table_targets(root, CUBE_PLACING_DIR / "neon3_targets.json")
    add_marker_glasses(root)
    mesh.add_to_xml(root)
    root.find(".//skin[@name='fitted_body_skin']").set("rgba", ".48 .66 .76 1")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return model, mesh


class LinkedCameras:
    """The original and translated task tables share tilt but differ in yaw."""
    def __init__(self, models, states):
        self.cams = [mj.MjvCamera(), mj.MjvCamera()]
        self.sites = [d.site("table_frame") for d in states]
        self.axes = [s.xmat.reshape(3, 3).copy() for s in self.sites]
        for m, cam in zip(models, self.cams):
            m.vis.global_.fovy = 45
            mj.mjv_defaultFreeCamera(m, cam)
        self.reset()

    def reset(self, close=False):
        camera = self.cams[1]
        camera.lookat[:] = self.sites[1].xpos + self.axes[1] @ [-.45, .30, .11 if close else .32]
        camera.distance = 1.05 if close else 1.62
        camera.azimuth = 90.
        camera.elevation = -34. if close else -20.
        self.sync(1)

    def sync(self, index):
        other = 1 - index
        transform = self.axes[other] @ self.axes[index].T
        a, b = self.cams[index], self.cams[other]
        b.lookat[:] = self.sites[other].xpos + transform @ (a.lookat - self.sites[index].xpos)
        b.azimuth = a.azimuth + np.degrees(np.arctan2(transform[1, 0], transform[0, 0]))
        b.elevation, b.distance = a.elevation, a.distance


class View:
    """One pane of the shared OpenGL window."""

    def __init__(self, model, data, camera, neon=None):
        self.neon = neon
        self.model, self.data, self.camera = model, data, camera
        self.context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
        self.scene = mj.MjvScene(model, maxgeom=max(2000, model.ngeom + 200))
        self.options = mj.MjvOption()
        self.options.skingroup[4] = 1
        self.options.geomgroup[3] = int(neon is not None)

    def draw(self, rect):
        mj.mjv_updateScene(self.model, self.data, self.options, None, self.camera, mj.mjtCatBit.mjCAT_ALL, self.scene)
        self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        if self.neon is not None:
            self.neon.draw(self.scene)
        mj.mjr_render(rect, self.scene, self.context)
