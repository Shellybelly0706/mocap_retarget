"""Independent CAD glasses driven only by the mounted-marker world pose."""
from common.paths import ASSETS_DIR
from postprocessing.rendering.xml import _expanded_xml


def add_marker_glasses(scene_root):
    """Add a world mocap body; no camera-to-glasses or face attachment."""
    directory = ASSETS_DIR / "neon"
    neon = _expanded_xml(directory / "neon_with_markers.xml")
    for mesh in neon.find("asset"):
        scene_root.find("asset").append(mesh)
    body = neon.find("worldbody/body")
    body.set("pos", "0 0 0")
    body.set("quat", "1 0 0 0")
    body.set("mocap", "true")
    for geom in body.iter("geom"):
        geom.set("group", "3")
    # Keep optical/IMU reference bodies, without a second camera or debug sites.
    for node in body.iter("body"):
        for child in list(node):
            if child.tag in ("site", "camera"):
                node.remove(child)
    scene_root.find('worldbody').append(body)
