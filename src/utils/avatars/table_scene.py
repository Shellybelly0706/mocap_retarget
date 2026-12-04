"""Load, validate and inspect the standalone metric table test scene."""

from __future__ import annotations

import json
import time
from pathlib import Path

from utils.paths import BACKGROUND_ASSETS_DIR

TABLE_SCENE_DIR = BACKGROUND_ASSETS_DIR / "test_scene"


def load_table_reference() -> dict:
    """Return the recorded fixed baseline pose and its calibration provenance."""
    return json.loads((TABLE_SCENE_DIR / "table_reference.json").read_text())


def load_table_scene():
    """Compile the reusable asset and floor without capture/fitting inputs."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(TABLE_SCENE_DIR / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def validate_table_scene() -> dict:
    """Check fixed world registration, local dimensions and dynamic contacts."""
    import mujoco
    import numpy as np

    model, data = load_table_scene()
    reference = load_table_reference()
    expected_world_from_table = np.asarray(reference["T_global_from_table"])
    if (expected_world_from_table.shape != (4, 4) or
            not np.isfinite(expected_world_from_table).all() or
            not np.allclose(expected_world_from_table[3], [0, 0, 0, 1]) or
            not np.allclose(expected_world_from_table[:3, :3].T @
                            expected_world_from_table[:3, :3], np.eye(3)) or
            not np.isclose(np.linalg.det(expected_world_from_table[:3, :3]), 1)):
        raise ValueError("Invalid fixed baseline rigid transform")
    body = model.body("test_table").id
    body_position = data.xpos[body].copy()
    body_rotation = data.xmat[body].reshape(3, 3).copy()

    def table_local(world_position):
        return (np.asarray(world_position) - body_position) @ body_rotation

    top = model.geom("table_top").id
    legs = [
        model.geom(f"table_leg_{side}").id
        for side in ("front_left", "front_right", "back_left", "back_right")
    ]
    for geom in [top, *legs]:
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError("Table collision geometry must be boxes")
        if not (model.geom_contype[geom] and model.geom_conaffinity[geom]):
            raise ValueError("Table collision geometry is disabled")
    dimensions = model.geom_size[top] * 2
    top_height = model.geom_pos[top, 2] + model.geom_size[top, 2]
    underside = model.geom_pos[top, 2] - model.geom_size[top, 2]
    if not np.allclose(dimensions, [0.90, 0.60, 0.03], rtol=0, atol=1e-9):
        raise ValueError(f"Unexpected tabletop dimensions: {dimensions}")
    if not np.isclose(top_height, 0.85, rtol=0, atol=1e-9):
        raise ValueError(f"Unexpected floor-to-top height: {top_height}")
    for leg in legs:
        bottom = model.geom_pos[leg, 2] - model.geom_size[leg, 2]
        upper = model.geom_pos[leg, 2] + model.geom_size[leg, 2]
        if not np.allclose([bottom, upper], [0, underside], rtol=0, atol=1e-9):
            raise ValueError("Leg must meet both floor and tabletop underside")
    frame = model.site("table_frame").id
    if not np.allclose(model.site_pos[frame], [0.45, -0.30, top_height]):
        raise ValueError("Table frame must be at the front-right tabletop corner")
    if (not np.allclose(data.site_xpos[frame], expected_world_from_table[:3, 3], atol=1e-10) or
            not np.allclose(data.site_xmat[frame].reshape(3, 3),
                            expected_world_from_table[:3, :3], atol=1e-10)):
        raise ValueError("Scene table pose does not match the fixed baseline reference")
    if not np.allclose(model.opt.gravity, [0, 0, -9.81]):
        raise ValueError("Earth gravity must be enabled")
    if model.nq != 28 or model.nv != 24:
        raise ValueError("Expected four free-floating cubes")
    cubes = []
    tags = {}
    from utils.test_scene.geometry import cube_tag_references
    tag_refs = cube_tag_references()
    for cm in (5, 7):
        for color, rgba in (("red", [0.55, 0.025, 0.025, 1]),
                            ("blue", [0.025, 0.11, 0.55, 1])):
            name = f"cube_{color}_{cm}cm"
            geom = model.geom(f"{name}_geom").id
            half = cm / 200
            body = model.body(name).id
            joint = model.body_jntadr[body]
            if (model.body_jntnum[body] != 1 or
                    model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE):
                raise ValueError(f"{name} must have a free joint")
            if (model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX or
                    not np.allclose(model.geom_size[geom], half) or
                    not np.allclose(model.geom_rgba[geom], rgba)):
                raise ValueError(f"Unexpected cube geometry/colour: {name}")
            if not (model.geom_contype[geom] and model.geom_conaffinity[geom]):
                raise ValueError(f"Cube collisions are disabled: {name}")
            if not np.isclose(table_local(data.geom_xpos[geom])[2] - half, top_height):
                raise ValueError(f"{name} must start on the tabletop")
            if np.any(np.abs(table_local(data.geom_xpos[geom])[:2]) + half > dimensions[:2] / 2):
                raise ValueError(f"{name} extends beyond the tabletop")
            tag_id = (0 if cm == 5 else 2) + (color == "blue")
            tag = model.geom(f"{name}_apriltag_{tag_id}").id
            if model.geom_bodyid[tag] != body:
                raise ValueError(f"AprilTag is not attached to {name}")
            material = model.material(f"apriltag_52h13_{tag_id}").id
            texture = model.texture(f"apriltag_52h13_{tag_id}").id
            if (model.geom_matid[tag] != material or
                    not np.any(model.mat_texid[material] == texture)):
                raise ValueError(f"Incorrect AprilTag texture/material on {name}")
            if not np.allclose(model.geom_pos[tag], [0, 0, half + 0.00002]):
                raise ValueError(f"AprilTag must sit on the top face of {name}")
            if not np.allclose(model.geom_size[tag], [tag_refs[tag_id]['printed_pattern_width_m']/2, tag_refs[tag_id]['printed_pattern_width_m']/2, 0.00001]):
                raise ValueError(f"Unexpected AprilTag sticker dimensions on {name}")
            if model.geom_contype[tag] or model.geom_conaffinity[tag]:
                raise ValueError("AprilTag stickers must remain visual-only")
            tags[name] = int(tag_id)
            cubes.append((name, geom, half))
    table_tag = model.geom("table_apriltag_4").id
    table_body = model.body("test_table").id
    if (model.geom_bodyid[table_tag] != table_body or
            model.body_jntnum[table_body] != 0):
        raise ValueError("Table tag must be rigidly attached to the fixed table")
    if not np.allclose(table_local(data.geom_xpos[table_tag]), [0.425, -0.275, 0.85002]):
        raise ValueError("Table tag must sit at the front-right tabletop corner")
    material = model.material("apriltag_52h13_4").id
    texture = model.texture("apriltag_52h13_4").id
    if (model.geom_matid[table_tag] != material or
            not np.any(model.mat_texid[material] == texture) or
            not np.allclose(model.geom_size[table_tag], [0.025, 0.025, 0.00001])):
        raise ValueError("Unexpected fixed table tag dimensions/material")
    if model.geom_contype[table_tag] or model.geom_conaffinity[table_tag]:
        raise ValueError("Table tag sticker must remain visual-only")
    if not np.allclose(
        table_local(data.geom_xpos[table_tag])[:2] + [model.geom_size[table_tag, 0],
                                       -model.geom_size[table_tag, 1]],
        dimensions[:2] * [0.5, -0.5], rtol=0, atol=1e-9,
    ):
        raise ValueError("Table tag must be flush with the front and right edges")
    tags["table_front_right"] = 4
    table_tag_before = data.geom_xpos[table_tag].copy()
    # Exercise gravity/contact for two seconds: each cube must remain supported.
    mujoco.mj_step(model, data, nstep=1000)
    mujoco.mj_forward(model, data)
    for name, geom, half in cubes:
        if not np.isclose(table_local(data.geom_xpos[geom])[2] - half, top_height, atol=1e-3):
            raise ValueError(f"{name} did not remain supported by the tabletop")
    if not np.allclose(data.geom_xpos[table_tag], table_tag_before):
        raise ValueError("Table calibration tag moved during simulation")
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise ValueError("Cube simulation became nonfinite")
    return {
        "tabletop_m": dimensions[:2].tolist(),
        "height_m": float(top_height),
        "top_thickness_m": float(dimensions[2]),
        "legs": len(legs),
        "cubes": [name for name, _, _ in cubes],
        "apriltag_family": "tagStandard52h13",
        "apriltag_ids": tags,
        "table_frame": {
            "origin_world_m": data.site_xpos[frame].tolist(),
            "axes": "X: 90 cm side; Y: 60 cm side/back; Z: up",
        },
        "fixed_reference": {
            "file": "table_reference.json",
            "source": reference["source"]["path"],
            "status": reference["status"],
            "use": reference["reference_use"],
        },
        "gravity_m_s2": model.opt.gravity.tolist(),
        "contact_check_seconds": float(data.time),
    }


def add_table_frame(scene, model, data) -> None:
    """Append visual-only labelled RGB arrows at the tabletop corner calibration site.

    Call after renderer.update_scene, or on an empty passive viewer.user_scn.
    Arrows follow the site's pose; lengths are 18 cm in world units.
    """
    import mujoco
    import numpy as np

    if scene.ngeom + 8 > scene.maxgeom:
        raise ValueError("Not enough scene geometry capacity for table frame")
    frame = model.site("table_frame").id
    origin = data.site_xpos[frame]
    rotation = data.site_xmat[frame].reshape(3, 3)

    def geom(kind, position, color, size=None, label=""):
        item = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            item, kind,
            np.zeros(3) if size is None else np.asarray(size, dtype=float),
            np.asarray(position, dtype=float), np.eye(3).reshape(-1),
            np.asarray(color, dtype=np.float32),
        )
        item.category = mujoco.mjtCatBit.mjCAT_DECOR
        item.label = label
        scene.ngeom += 1
        return item

    geom(mujoco.mjtGeom.mjGEOM_SPHERE, origin, [1, 1, 1, 1], [0.006]*3)
    for index, (axis, color) in enumerate((
        ("+X", [1, 0.1, 0.1, 1]),
        ("+Y", [0.1, 0.9, 0.2, 1]),
        ("+Z", [0.1, 0.35, 1, 1]),
    )):
        direction = rotation[:, index]
        arrow = geom(mujoco.mjtGeom.mjGEOM_ARROW, origin, color)
        mujoco.mjv_connector(
            arrow, mujoco.mjtGeom.mjGEOM_ARROW, 0.005,
            origin, origin + 0.18 * direction,
        )
        geom(mujoco.mjtGeom.mjGEOM_LABEL, origin + 0.21 * direction,
             color, label=axis)
    geom(mujoco.mjtGeom.mjGEOM_LABEL, origin + rotation @ [-0.04, -0.04, 0.02],
         [1, 1, 1, 1], label="Table O")


def inspection_camera(model, data):
    import mujoco
    import numpy as np

    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    table_rotation = data.site_xmat[model.site("table_frame").id].reshape(3, 3)
    # Aim halfway up the whole table so both the top and feet fit in view.
    camera.lookat[:] = (data.geom_xpos[model.geom("table_top").id]
                        - 0.41 * table_rotation[:, 2])
    heading = np.degrees(np.arctan2(table_rotation[1, 0], table_rotation[0, 0]))
    camera.distance = 2.4
    camera.azimuth = 135 + heading
    camera.elevation = -22
    return camera


def render_table_scene(output: Path) -> Path:
    """Save a PNG using the same orbit view as interactive inspection."""
    import mujoco
    from PIL import Image

    model, data = load_table_scene()
    with mujoco.Renderer(model, height=900, width=1200) as renderer:
        renderer.update_scene(data, camera=inspection_camera(model, data))
        add_table_frame(renderer.scene, model, data)
        pixels = renderer.render().copy()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(output)
    return output


def view_table_scene() -> None:
    """Simulate the four cubes with gravity and native mouse camera controls."""
    import mujoco
    import mujoco.viewer

    model, data = load_table_scene()
    print("Mouse: orbit/pan/zoom | Esc: close")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        camera = inspection_camera(model, data)
        with viewer.lock():
            viewer.cam.lookat[:] = camera.lookat
            viewer.cam.distance = camera.distance
            viewer.cam.azimuth = camera.azimuth
            viewer.cam.elevation = camera.elevation
            viewer.user_scn.ngeom = 0
            add_table_frame(viewer.user_scn, model, data)
        steps_per_frame = max(1, round(1 / (60 * model.opt.timestep)))
        frame_seconds = steps_per_frame * model.opt.timestep
        while viewer.is_running():
            started = time.monotonic()
            mujoco.mj_step(model, data, nstep=steps_per_frame)
            viewer.sync()
            time.sleep(max(0, frame_seconds - (time.monotonic() - started)))
