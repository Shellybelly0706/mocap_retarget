"""Rebuild the open RoboKitchen scene from the local MJCF assets."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SETUP = HERE.parents[1] / "setup"
KITCHEN = SETUP / "RoboKitchen/mujoco"
sys.path.insert(0, str(HERE.parents[2] / "src"))
sys.path.insert(0, str(KITCHEN))
from common.scene.geometry import add_table_targets
from kitchen_control import KitchenController, rail_frame, quat_wxyz

# Both carriages share the cabinet-side straight. Facing -Y, the operator's
# right is -X. The IK targets are 22.5 cm either side of the table centre.
# (side, rail metres, six Kinova radians, palm-frame rear face centre in metres)
MOUNTS = {
    "Arm_1": ("right", .59185,
              [1.755733520, -.811881908, .471948445, -.327421065, -.365240028, .891504494],
              [-.1000, -.0373, -.0117]),
    "Arm_2": ("left", 1.35185,
              [-1.754861473, .868689267, -.293288237, .479597653, .253148150, -1.051287498],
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
        if (name.startswith(("/World/RoboKitchen/RoboKitchen_1/",
                             "/World/RoboKitchen/Vangsta_",
                             "/World/RoboKitchen/IKEA_Tobias_Chair_"))
                or "_024_0_Holzverkleidung_" in name
                or "/Solid1_4794/Solid1_663" in name):
            world.remove(geom)
    # Use one continuous ground surface instead of the indoor floor overlay.
    world.remove(world.find("geom[@name='usd_match_floor']"))
    world.find("geom[@name='/World/Ground']").set("material", "usd_match_interior_floor")
    ET.SubElement(world, "camera", name="Stage", pos="5.6 -5.8 3.65",
                  xyaxes=".707107 .707107 0 -.205 .205 .957")
    ET.SubElement(world, "camera", name="Hands", pos="-.805 -.70 1.54",
                  xyaxes="1 0 0 0 .447214 .894427")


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


def native_defaults(root):
    """Make zero controls reproduce the assembled pose on a plain XML load."""
    compiler = root.find("compiler")
    compiler.set("meshdir", str(SETUP))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    compiler.set("meshdir", "../../setup")
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)

    # These are single-axis, directly position-controlled joints. Bake the
    # home rotation/translation into each body, preserving the physical stops.
    for body in root.iter("body"):
        joint = body.find("joint")
        if joint is None:
            continue
        j = model.joint(joint.get("name"))
        offset = data.qpos[j.qposadr[0]]
        if offset == 0 and model.qpos0[j.qposadr[0]] == 0:
            continue
        bid = j.bodyid[0]
        parent = model.body_parentid[bid]
        inv = data.xmat[parent].reshape(3, 3).T
        body.set("pos", vector(inv @ (data.xpos[bid] - data.xpos[parent])))
        body.attrib.pop("euler", None)
        body.set("quat", vector(quat_wxyz(inv @ data.xmat[bid].reshape(3, 3))))
        joint.set("ref", "0")
        if j.limited[0]:
            joint.set("range", vector(j.range - offset))
    for node in root.findall("actuator/position"):
        actuator = model.actuator(node.get("name"))
        node.set("ctrlrange", vector(actuator.ctrlrange - data.ctrl[actuator.id]))
    ET.SubElement(root.find("custom"), "numeric", name="joint_home_offsets", data=vector(data.qpos))
    # With all positions relative to home, the default key needs no overrides.
    key = root.find("keyframe/key")
    key.attrib.clear()
    key.set("name", "home")

    # Fine fasteners on the gantry are still in the model. Enable geom
    # group 4 in Simulate to see them. Collision flags stay unchanged.
    for geom in root.iter("geom"):
        name = geom.get("name", "")
        if not any(part in name for part in ("Grundgestell", "Schienensystem", "/World/Elmo/")):
            continue
        gid = model.geom(name).id
        if model.geom_group[gid] == 0 and max(model.geom_aabb[gid, 3:]) < .025:
            geom.set("group", "4")
    for light in root.findall("worldbody/light"):
        light.set("castshadow", "false")
        if light.get("cutoff") == "170":
            light.set("cutoff", "180")
    root.find("visual/quality").set("shadowsize", "1024")
    root.find("visual/global").attrib.update(azimuth="-90", elevation="-30")
    ET.SubElement(root, "statistic", center="-.805 .035 .96", extent=".82")


# 1210/3 cube_layout_prior.initial_tag_to_slot and table-relative yaw (radians)
# from cube_initial_pose in neon_3_2026-12-30_14-24-24_CET/scene/poses.npz.
CUBE_START = {
    "cube_red_5cm": ("C", .0344560073),
    "cube_blue_5cm": ("B", 1.6588500226),
    "cube_red_7cm": ("F", -.0057090618),
    "cube_blue_7cm": ("E", -1.4959785555),
}


def add_cubes(frame, table, targets_path):
    """Reposition shared MJCF includes without modifying their free bodies."""
    targets = json.loads(targets_path.read_text())["positions_table_m"]
    origin = np.fromstring(table.find(".//site[@name='table_frame']").get("pos"), sep=" ")
    for name, (slot, yaw) in CUBE_START.items():
        path = f"../../objects/cubes/{name}.xml"
        body = ET.parse(HERE / path).find("body")
        source = np.fromstring(body.get("pos"), sep=" ")
        half_height = float(body.find(f"geom[@name='{name}_geom']").get("size").split()[2])
        centre = origin + targets[slot] + [0., 0., half_height]
        # Rotate about the cube centre, cancelling the asset's sample placement.
        offset = np.empty(3)
        quat = np.array([np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)])
        mujoco.mju_rotVecQuat(offset, source, quat)
        placement = ET.SubElement(frame, "frame", pos=vector(centre - offset), quat=vector(quat))
        ET.SubElement(placement, "include", file=path)


def add_recording_table(root):
    """Place the recorded tabletop, tag and six target crosses as one rigid unit."""
    world = root.find("worldbody")
    trial = HERE.parent / "trial_scenes/cube_placing"
    baseline = ET.parse(trial / "scene.xml").find("worldbody/frame[@name='baseline_table_placement']")
    ground = world.find("geom[@name='/World/Ground']")
    xy = ground.get("pos").split()[:2]
    # The recorded operator faces +X. Rotate the whole setup to face -Y
    # from the cabinet rail, keeping the measured tilt and tag on the right.
    yaw = np.array([1., 0., 0., -1.]) / np.sqrt(2)
    orientation = np.empty(4)
    mujoco.mju_mulQuat(orientation, yaw, np.fromstring(baseline.get("quat"), sep=" "))
    frame = ET.SubElement(world, "frame", name="kitchen_table_placement",
                          pos=" ".join([*xy, baseline.get("pos").split()[2]]),
                          quat=vector(orientation))
    table = ET.parse(trial / "table.xml").getroot()
    targets_path = trial / "neon3_targets.json"
    add_table_targets(table, targets_path)
    frame.append(table.find("body"))
    add_cubes(frame, table, targets_path)
    # Reduce slow frictional drift of the free cubes on the measured incline.
    root.find("option").set("noslip_iterations", "2")
    ET.SubElement(root, "include", file="../../tools/apriltags/apriltags.xml")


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
    native_defaults(root)
    add_recording_table(root)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


if __name__ == "__main__":
    xml = build()
    output = HERE / "scene.xml"
    with TemporaryDirectory(dir=HERE.parent) as temp:
        candidate = Path(temp) / "scene.xml"
        candidate.write_bytes(xml)
        model = mujoco.MjModel.from_xml_path(str(candidate))
        if (model.njnt, model.nu, model.nsensor) != (59 + len(CUBE_START), 59, 32):
            raise ValueError("Unexpected RoboKitchen or LEAP Hand model layout")
        candidate.replace(output)
    print(f"{output}   {model.njnt} joints, {model.nu} actuators")
