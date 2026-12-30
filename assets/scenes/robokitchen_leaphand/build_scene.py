"""Rebuild the open RoboKitchen scene from the local MJCF assets."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SETUP = HERE.parents[1] / "setup"
KITCHEN = SETUP / "RoboKitchen/mujoco"
sys.path.insert(0, str(KITCHEN))
from kitchen_control import KitchenController, rail_frame, quat_wxyz

# Face -X from Workcell. +Y is the operator's right. Joint angles are the
# two IK solutions for inward-facing palms, with the thumbs pointing up.
# (side, rail metres, six Kinova radians, palm-frame rear face centre in metres)
MOUNTS = {
    "Arm_1": ("right", 2.04185,
              [1.6327492, -1.3340844, -.7721162, -1.3553571, 1.0974946, .5739456],
              [-.1000, -.0373, -.0117]),
    "Arm_2": ("left", 7.101687061435917,
              [-1.4393463, 1.2631771, .6474411, 1.2064862, -.9793479, -.5978790],
              [-.1755, -.0552, .0147]),
}
# Palm +X (finger direction) follows tool +Z. This is a nominal flush mount.
TOOL_FROM_PALM = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
CURL = dict(if_mcp=.16, if_pip=.24, if_dip=.12, mf_mcp=.20, mf_pip=.28,
            mf_dip=.14, rf_mcp=.24, rf_pip=.33, rf_dip=.16,
            th_cmc=.52, th_axl=.42, th_mcp=.23, th_ipl=.12)


def vector(values):
    return " ".join(f"{n:.12g}" for n in values)


def open_stage(root):
    # The CAD room includes the building shell, wall sockets, window, door
    # and radiator. Its convex hulls and split material faces share the prefix.
    world = root.find("worldbody")
    for geom in world.findall("geom"):
        name = geom.get("name", "")
        if (name.startswith("/World/RoboKitchen/RoboKitchen_1/")
                or "_024_0_Holzverkleidung_" in name
                or "/Solid1_4794/Solid1_663" in name):
            world.remove(geom)
    # Use one continuous ground surface instead of the indoor floor overlay.
    world.remove(world.find("geom[@name='usd_match_floor']"))
    world.find("geom[@name='/World/Ground']").set("material", "usd_match_interior_floor")
    ET.SubElement(world, "camera", name="Stage", pos="5.6 -5.8 3.65",
                  xyaxes=".707107 .707107 0 -.205 .205 .957")
    ET.SubElement(world, "camera", name="Hands", pos="1.06 .1 1.63",
                  xyaxes="0 1 0 -.344 0 .939")


def replace_tool(root, arm, side, rear):
    wrist = root.find(f".//body[@name='/World/Robots/{arm}/root_joint/end_effector_link']")
    grip = wrist.find(f"body[@name='/World/Robots/{arm}/root_joint/robotiq_base_link']")
    wrist.remove(grip)
    hand = ET.parse(SETUP / "leaphand" / f"{side}_hand.xml").getroot()
    prefix = side + "_"
    body_prefix = f"/World/Robots/{arm}/LEAP_{side}/"
    # Name every reference as well as every declaration. MJCF defaults for
    # the hand must not inherit the arm's damping, armature or position gains.
    for node in hand.iter():
        for attr in ("name", "class", "childclass", "joint", "mesh", "material", "body1", "body2"):
            if attr in node.attrib:
                body_ref = (node.tag == "body" and attr == "name") or attr in ("body1", "body2")
                node.set(attr, (body_prefix if body_ref else prefix) + node.get(attr))
    defaults = hand.find("default")
    defaults.set("class", prefix + "hand")
    root.find("default").append(defaults)
    palm = hand.find("worldbody/body")
    palm.set("childclass", defaults.get("class"))
    palm.set("quat", vector(quat_wxyz(TOOL_FROM_PALM)))
    palm.set("pos", vector(-TOOL_FROM_PALM @ rear))
    wrist.append(palm)
    for mesh in hand.findall("asset/mesh"):
        mesh.set("file", "leaphand/assets/" + mesh.get("file"))
    for actuator in hand.find("actuator"):
        actuator.set("name", actuator.get("joint"))
    for section in ("asset", "contact", "actuator", "sensor"):
        root.find(section).extend(hand.find(section))


def set_home(root, model, data, controller):
    # Preserve the measured rail calibration and recompute the full mocap pose.
    rail_positions = []
    targets = {}
    for arm, (side, rail, angles, _) in MOUNTS.items():
        state = controller.rails[arm]
        transform = rail_frame(rail) @ state["calibration"]
        position, rotation = transform[:3, 3], quat_wxyz(transform)
        mid = state["mocap_id"]
        data.mocap_pos[mid], data.mocap_quat[mid] = position, rotation
        axes = controller.axes[arm]
        carriage = root.find(f".//body[@name='{axes['carriage_path']}']")
        carriage.set("pos", vector(position))
        carriage.set("quat", vector(rotation))
        rail_positions.append(rail)
        data.joint(axes["lift_joint_path"]).qpos[0] = .50
        for i, angle in enumerate(angles, 1):
            data.joint(f"/World/Robots/{arm}/root_joint/joints/joint_{i}").qpos[0] = angle
        targets.update({side + "_" + name: angle for name, angle in CURL.items()})
    ET.SubElement(root.find("custom"), "numeric", name="rail_home_m", data=vector(rail_positions))
    controller.sync_visuals()
    bodies = {b.get("name"): b for b in root.iter("body")}
    for _, _, bid, _ in controller.scissors:
        b = bodies[model.body(bid).name]
        b.set("pos", vector(model.body_pos[bid]))
        b.set("quat", vector(model.body_quat[bid]))
    targets.update({model.joint(i).name: data.joint(i).qpos[0] for i in range(model.njnt)})
    joints = root.findall("worldbody//joint")
    controls = root.findall("actuator/position")
    key = root.find("keyframe/key")
    key.set("qpos", vector(targets.get(j.get("name"), 0.) for j in joints))
    key.set("ctrl", vector(targets.get(a.get("joint"), 0.) for a in controls))
    key.set("mpos", vector(data.mocap_pos.flat))
    key.set("mquat", vector(data.mocap_quat.flat))


def build():
    source = KITCHEN / "robokitchen.xml"
    model = mujoco.MjModel.from_xml_path(str(source))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    controller = KitchenController(model, data)
    root = ET.parse(source).getroot()
    root.set("model", "robokitchen_leaphand")
    root.find("compiler").set("meshdir", "../../setup")
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", "RoboKitchen/mujoco/assets/" + mesh.get("file"))
    open_stage(root)
    root.remove(root.find("equality"))  # All ten equalities are Robotiq followers.
    robot = root.find("default/default")
    for child in robot.findall("default"):
        if child.get("class", "").startswith("kinova_gripper"):
            robot.remove(child)
    actuators = root.find("actuator")
    ET.SubElement(root, "sensor")
    for arm, (side, _, _, rear) in MOUNTS.items():
        actuators.remove(actuators.find(f"position[@name='{arm}_gripper']"))
        replace_tool(root, arm, side, rear)
    assets = root.find("asset")
    for tag in ("mesh", "material"):
        used = {e.get(tag) for e in root.iter() if tag in e.attrib}
        for item in assets.findall(tag):
            if item.get("name") not in used:
                assets.remove(item)
    set_home(root, model, data, controller)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


if __name__ == "__main__":
    xml = build()
    output = HERE / "scene.xml"
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=HERE.parent) as temp:
        candidate = Path(temp) / "scene.xml"
        candidate.write_bytes(xml)
        model = mujoco.MjModel.from_xml_path(str(candidate))
        if (model.njnt, model.nu, model.nsensor) != (59, 59, 32):
            raise ValueError("Unexpected RoboKitchen or LEAP Hand model layout")
        candidate.replace(output)
    print(f"{output}   {model.njnt} joints, {model.nu} actuators")
