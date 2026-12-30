"""Fixed-base RoboKitchen variant for the 1210/3 simulation only."""
from copy import deepcopy
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from common.paths import SCENE_ASSETS_DIR

SCENE = SCENE_ASSETS_DIR / "robokitchen_leaphand/scene.xml"
CUBES = ("cube_red_5cm", "cube_blue_5cm", "cube_red_7cm", "cube_blue_7cm")
# Native Kinova joint angles (rad) for symmetric clear poses above the work surface.
PARK = {
    "Arm_1": [1.47258099, .26592909, 1.99878604, -.06189898, -1.15817569, 1.67887930],
    "Arm_2": [-1.50765272, -.26984876, -1.94499750, .03524255, 1.09829808, -1.63885991],
}
SPACING = .46
TABLE_ADVANCE = .54


def vector(values):
    return " ".join(f"{v:.14g}" for v in values)


def _shift(node, delta):
    node.set("pos", vector(np.fromstring(node.get("pos"), sep=" ") + delta))


def _park_joint(body, joint, actuator, angle):
    # The six arm hinges all pivot at the body origin. Rebase so zero controls
    # are safe on a direct XML load, preserving the original physical stops.
    axis = np.fromstring(joint.get("axis"), sep=" ")
    rotation = np.empty(4)
    mujoco.mju_axisAngle2Quat(rotation, axis, angle)
    quat = np.empty(4)
    mujoco.mju_mulQuat(quat, np.fromstring(body.get("quat", "1 0 0 0"), sep=" "), rotation)
    body.set("quat", vector(quat))
    for node, attr in ((joint, "range"), (actuator, "ctrlrange")):
        if attr in node.attrib:
            node.set(attr, vector(np.fromstring(node.get(attr), sep=" ") - angle))


def task_xml(path):
    """Build a separate native MJCF, leaving the free-control kitchen intact."""
    root = ET.parse(SCENE).getroot()
    world, actuators = root.find("worldbody"), root.find("actuator")
    custom = root.find("custom")
    offsets = custom.find("numeric[@name='joint_home_offsets']")
    home = dict(zip((j.get("name") for j in world.iter("joint")),
                    np.fromstring(offsets.get("data"), sep=" "), strict=True))
    rail = custom.find("numeric[@name='rail_home_m']")
    rail_pos = np.fromstring(rail.get("data"), sep=" ")
    dx = (np.diff(rail_pos).item() - SPACING) / 2
    rail.set("data", vector(rail_pos + [dx, -dx]))
    # Use the straight-rail CAD shoes, mounting plate and rollers for both
    # stations. The second imported carriage frame has a 135 degree yaw.
    # Its lift and robot already compensate for that yaw in their local poses.
    first = world.find("body[@name='/World/Elmo/Arm_1/Carriage']")
    parts = ("_Platte_", "_0_Montageplatte_", "_Gewindeplatte_", "_Achse_", "NADELLA_Euroroller",
             "_Halter_", "NEUGART_Getribe_")
    hardware = [g for g in first.findall("geom") if g.get("mesh") and g.get("group", "0") == "0"
                and any(part in g.get("name") for part in parts)]
    reference_z = float(first.find("body[@name='/World/Elmo/Arm_1/Lift']").get("pos").split()[2])
    for (arm, angles), shift in zip(PARK.items(), (dx, -dx)):
        prefix = f"/World/Elmo/{arm}"
        mount = world.find(f"body[@name='{prefix}/Carriage']")
        _shift(mount, [shift, 0, 0])
        mount.attrib.pop("mocap")
        lift = mount.find(f"body[@name='{prefix}/Lift']")
        # Keep the fixed collision proxy. Omit the oversized cable trays and
        # side enclosures, which would intersect at the 46 cm shoulder spacing.
        for geom in mount.findall("geom"):
            if geom.get("mesh"):
                mount.remove(geom)
            else:
                geom.set("rgba", "0 0 0 0")
        inverse = np.fromstring(mount.get("quat"), sep=" ")
        inverse[1:] *= -1
        dz = float(lift.get("pos").split()[2]) - reference_z
        frame = ET.SubElement(mount, "frame", quat=vector(inverse), pos=vector([0., 0., dz]))
        for original in hardware:
            geom = deepcopy(original)
            geom.set("name", original.get("name").replace("/Arm_1/", f"/{arm}/"))
            frame.append(geom)
        lift_joint = lift.find("joint")
        if not np.isclose(home.pop(lift_joint.get("name")), .50):
            raise ValueError("Expected the calibrated 0.50 m lift placement")
        lift.remove(lift_joint)
        # With the base welded to world, preserve the original adjacent-link filter.
        robot = f"/World/Robots/{arm}/root_joint"
        ET.SubElement(root.find("contact"), "exclude", body1=robot + "/base_link",
                      body2=robot + "/shoulder_link")
        actuators.remove(actuators.find(f"position[@name='{arm}_lift']"))
        for index, angle in enumerate(angles, 1):
            act = actuators.find(f"position[@name='{arm}_joint_{index}']")
            name = act.get("joint")
            body = lift.find(f".//joint[@name='{name}']/..")
            _park_joint(body, body.find("joint"), act, angle - home[name])
            home[name] = angle
    offsets.set("data", vector(home.values()))
    _shift(world.find("frame[@name='kitchen_table_placement']"), [0, TABLE_ADVANCE, 0])
    _shift(world.find("camera[@name='Hands']"), [0, TABLE_ADVANCE, 0])
    root.find("statistic").attrib.update(center="-.805 .53 .94", extent=".65")
    root.find("visual/global").attrib.update(azimuth="-90", elevation="-58")
    # Keep the original LEAP pad material and enable contact on both hands.
    for side in ("left", "right"):
        for digit in ("if", "mf", "rf", "th"):
            tip = world.find(f".//geom[@name='{side}_{digit}_tip']")
            tip.attrib.update(contype="1", conaffinity="1")
    assets = root.find("asset")
    meshes = {g.get("mesh") for g in root.iter("geom")}
    for mesh in assets.findall("mesh"):
        if mesh.get("name") not in meshes:
            assets.remove(mesh)
    for node, attr in [(root.find("compiler"), "meshdir"), *((n, "file") for n in root.iter("include"))]:
        node.set(attr, os.path.relpath(SCENE.parent / node.get(attr), Path(path).parent))
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return root
