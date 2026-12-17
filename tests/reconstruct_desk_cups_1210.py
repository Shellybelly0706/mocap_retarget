#!/usr/bin/env python3
"""Rebuild the 1210 tabletop, six cups and three initial carrot poses.

The metric X/Y layout comes from the user's surveyed tabletop dimensions and
cup-point offsets.  Cup dimensions and carrot tilts are conservative monocular
estimates from aligned Neon frame 349; the script records their uncertainty
instead of treating the result as surveyed geometry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import trimesh


DATE = "1210"
SOURCE_FRAME = 349
TABLE_LENGTH_M = 0.90
TABLE_WIDTH_M = 0.60
TABLETOP_Z_M = 0.75  # Visualization assumption; table height was not supplied.
TABLETOP_THICKNESS_M = 0.03
CUP_HEIGHT_M = 0.100
CUP_TOP_DIAMETER_M = 0.090
CUP_BOTTOM_DIAMETER_M = 0.060
CUP_WALL_THICKNESS_M = 0.0022
CUP_BOTTOM_THICKNESS_M = 0.0030

# X is table-right, Y is toward the far/upper row, Z is up.  Starting from the
# lower-right tabletop corner, A is 25 cm left and 20 cm toward the far edge.
CUP_POINTS_XY = {
    "A": (0.20, -0.10),
    "B": (0.05, -0.10),
    "C": (-0.10, -0.10),
    "D": (0.20, 0.05),
    "E": (0.05, 0.05),
    "F": (-0.10, 0.05),
}

# Local carrot +Z axis is tilted in the tabletop plane.  Azimuth zero is +X.
# Image evidence constrains tilt much better than the azimuth/depth component.
IMAGE_AXIS_ESTIMATES = {
    "D": {"tilt_deg": 37.3, "azimuth_deg": 235.1},
    "E": {"tilt_deg": 28.5, "azimuth_deg": 156.1},
    "F": {"tilt_deg": 8.6, "azimuth_deg": 68.5},
}

CARROT_POSES = {
    # Frames 1 and 181 provide a wide-baseline pair within the 1--227 camera
    # orbit.  Each root centreline is back-projected to a world plane; the
    # intersection of the two planes gives the direction below.  Intermediate
    # frames are used as a sign/appearance check.
    # These final transforms are the 5 s MuJoCo contact-settled states.  The
    # image-axis estimates above initialize the solve; baking the result keeps
    # XML, GLB and NPZ visually consistent before any runtime stepping.
    "D": {
        "tilt_deg": 27.65,
        "azimuth_deg": 234.91,
        "tip_above_table_m": 0.00282556,
        "tip_offset_xy_m": [0.01627107, 0.02307303],
        "quat_wxyz": [0.9699463022, 0.1891700214, -0.1460488501, 0.0457012818],
    },
    "E": {
        "tilt_deg": 27.24,
        "azimuth_deg": 155.76,
        "tip_above_table_m": 0.00282350,
        "tip_offset_xy_m": [0.02551440, -0.01137246],
        "quat_wxyz": [0.9700235989, -0.0838356919, -0.2201859358, -0.0595310675],
    },
    "F": {
        "tilt_deg": 14.10,
        "azimuth_deg": 67.77,
        "tip_above_table_m": 0.00288971,
        "tip_offset_xy_m": [0.00000009, 0.00000050],
        "quat_wxyz": [0.9905540207, -0.1105391701, 0.0533484688, 0.0611372620],
    },
}

POSE_IMAGE_OBSERVATIONS = {
    "camera_pose_frames": [1, 181],
    "camera_pose_reprojection_rmse_px": {"1": 2.82, "181": 3.15},
    "frame_1_cup_rim_centres_px_C_B_A_F_E_D": [
        [450, 625], [610, 606], [775, 586], [460, 529], [606, 515], [760, 499]
    ],
    "frame_181_cup_rim_centres_px_C_B_A_F_E_D": [
        [1024, 359], [1040, 415], [1060, 485], [1142, 378], [1162, 445], [1197, 506]
    ],
    "root_centreline_px_base_to_shoulder": {
        "D": {"1": [[755, 494], [733, 465]], "181": [[1198, 480], [1187, 443]]},
        "E": {"1": [[604, 510], [581, 476]], "181": [[1172, 435], [1183, 404]]},
        "F": {"1": [[458, 525], [451, 481]], "181": [[1159, 368], [1176, 331]]},
    },
    "monte_carlo_pixel_jitter_sigma_px": 2.0,
}

WHITE = np.array([242, 242, 238, 255], dtype=np.uint8)
LEG_WHITE = np.array([222, 224, 222, 255], dtype=np.uint8)
CUP_GREY = np.array([112, 116, 121, 255], dtype=np.uint8)
FLOOR_GREY = np.array([82, 86, 91, 255], dtype=np.uint8)

# Approximate full-resolution landmarks read from the initial unobstructed
# frames.  Their spread, rather than sub-pixel precision, drives the reported
# ranges.  Labels in each list follow the named row order.
IMAGE_MEASUREMENTS = {
    "manual_annotation_precision_px": 5,
    "far_row_labels": ["F", "E", "D"],
    "far_row_outer_rim_width_px": [108, 124, 110],
    "far_row_adjacent_centre_spacing_px": [192, 192],
    "far_row_rim_centre_to_base_px": [69, 74, 73],
    "near_row_labels": ["C", "B", "A"],
    "near_row_outer_rim_width_px": [127, 136, 128],
    "near_row_adjacent_centre_spacing_px": [224, 208],
    "near_row_rim_centre_to_base_px": [76, 79, 80],
    "top_diameter_from_far_row_ratio_m": 0.0891,
    "top_diameter_from_near_row_ratio_m": 0.0905,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rgba_visual(mesh: trimesh.Trimesh, rgba: np.ndarray) -> trimesh.Trimesh:
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh, face_colors=np.tile(rgba, (len(mesh.faces), 1))
    )
    return mesh


def make_box(extents: tuple[float, float, float], centre: tuple[float, float, float], rgba: np.ndarray) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(centre)
    return rgba_visual(mesh, rgba)


def make_cup(segments: int = 64) -> trimesh.Trimesh:
    """Create a closed, hollow, tapered cup with its base at local Z=0."""

    outer_bottom = CUP_BOTTOM_DIAMETER_M / 2.0
    outer_top = CUP_TOP_DIAMETER_M / 2.0
    inner_top = outer_top - CUP_WALL_THICKNESS_M
    inner_bottom = outer_bottom - CUP_WALL_THICKNESS_M
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    rings = []
    for radius, z_value in (
        (outer_bottom, 0.0),
        (outer_top, CUP_HEIGHT_M),
        (inner_top, CUP_HEIGHT_M),
        (inner_bottom, CUP_BOTTOM_THICKNESS_M),
    ):
        rings.append(
            np.column_stack(
                [radius * np.cos(angles), radius * np.sin(angles), np.full(segments, z_value)]
            )
        )
    vertices = np.vstack(rings).tolist()
    outer_bottom_centre = len(vertices)
    vertices.append([0.0, 0.0, 0.0])
    inner_bottom_centre = len(vertices)
    vertices.append([0.0, 0.0, CUP_BOTTOM_THICKNESS_M])
    faces: list[list[int]] = []

    def connect(a: int, b: int, reverse: bool = False) -> None:
        for index in range(segments):
            nxt = (index + 1) % segments
            quads = [[a + index, a + nxt, b + nxt], [a + index, b + nxt, b + index]]
            if reverse:
                quads = [triangle[::-1] for triangle in quads]
            faces.extend(quads)

    connect(0, segments)  # outer wall
    connect(segments, 2 * segments)  # rim annulus
    connect(2 * segments, 3 * segments, reverse=True)  # inner wall
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append([outer_bottom_centre, nxt, index])
        faces.append([inner_bottom_centre, 3 * segments + index, 3 * segments + nxt])

    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    mesh.merge_vertices()
    mesh.fix_normals()
    return rgba_visual(mesh, CUP_GREY)


def load_carrot(npz_path: Path) -> tuple[trimesh.Trimesh, trimesh.Trimesh, dict[str, float]]:
    with np.load(npz_path, allow_pickle=False) as archive:
        required = {"v_template", "f", "face_material_ids", "material_base_color_srgb"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Carrot NPZ is missing keys: {sorted(missing)}")
        vertices = np.asarray(archive["v_template"], dtype=np.float64)
        faces = np.asarray(archive["f"], dtype=np.int64)
        material_ids = np.asarray(archive["face_material_ids"], dtype=np.int64)
        colours = np.asarray(archive["material_base_color_srgb"], dtype=np.uint8)
        total_length = float(np.asarray(archive["total_length_m"]).reshape(()))
        root_length = (
            float(np.asarray(archive["root_length_m"]).reshape(()))
            if "root_length_m" in archive.files
            else 0.135
        )

    meshes = []
    for material_id in (0, 1):
        selected = faces[material_ids == material_id]
        mesh = trimesh.Trimesh(vertices=vertices.copy(), faces=selected, process=True)
        mesh.remove_unreferenced_vertices()
        meshes.append(rgba_visual(mesh, colours[material_id]))
    return meshes[0], meshes[1], {"total_length_m": total_length, "root_length_m": root_length}


def pose_quaternion(tilt_deg: float, azimuth_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Return MuJoCo/trimesh WXYZ quaternion mapping local +Z to a tilt direction."""

    tilt = math.radians(tilt_deg)
    azimuth = math.radians(azimuth_deg)
    axis = np.array([-math.sin(azimuth), math.cos(azimuth), 0.0], dtype=np.float64)
    q_tilt = np.array([math.cos(tilt / 2.0), *(axis * math.sin(tilt / 2.0))])
    roll = math.radians(roll_deg)
    q_roll = np.array([math.cos(roll / 2.0), 0.0, 0.0, math.sin(roll / 2.0)])
    return trimesh.transformations.quaternion_multiply(q_tilt, q_roll)


def pose_rotation(pose: dict[str, object]) -> np.ndarray:
    if "quat_wxyz" in pose:
        quaternion = np.asarray(pose["quat_wxyz"], dtype=np.float64)
        return quaternion / np.linalg.norm(quaternion)
    return pose_quaternion(
        float(pose["tilt_deg"]),
        float(pose["azimuth_deg"]),
        float(pose.get("roll_deg", 0.0)),
    )


def transform_from_pose(point_xy: tuple[float, float], pose: dict[str, object]) -> np.ndarray:
    quaternion = pose_rotation(pose)
    transform = trimesh.transformations.quaternion_matrix(quaternion)
    offset = np.asarray(pose["tip_offset_xy_m"], dtype=np.float64)
    transform[:3, 3] = [
        point_xy[0] + offset[0],
        point_xy[1] + offset[1],
        TABLETOP_Z_M + float(pose["tip_above_table_m"]),
    ]
    return transform


def cup_collision_geoms(segments: int = 32) -> str:
    """Approximate the tapered cup solid with bottom and convex wall panels.

    MuJoCo treats a mesh geom as a convex collision object, which would close
    the cup opening.  Tangential box panels preserve a genuinely hollow volume
    while providing stable convex contacts for a carrot root.
    """

    outer_bottom = CUP_BOTTOM_DIAMETER_M / 2.0
    outer_top = CUP_TOP_DIAMETER_M / 2.0
    inner_bottom = outer_bottom - CUP_WALL_THICKNESS_M
    inner_top = outer_top - CUP_WALL_THICKNESS_M
    centre_bottom = (outer_bottom + inner_bottom) / 2.0
    centre_top = (outer_top + inner_top) / 2.0
    radial_delta = centre_top - centre_bottom
    wall_length = math.hypot(CUP_HEIGHT_M, radial_delta)
    wall_tilt = math.atan2(radial_delta, CUP_HEIGHT_M)
    centre_radius = (centre_bottom + centre_top) / 2.0
    panel_half_width = math.pi * centre_radius / segments * 1.08
    panels: list[str] = [
        f'<geom type="cylinder" pos="0 0 {CUP_BOTTOM_THICKNESS_M / 2:.8g}" '
        f'size="{outer_bottom:.8g} {CUP_BOTTOM_THICKNESS_M / 2:.8g}" '
        'rgba="0 0 0 0" group="1" contype="1" conaffinity="3" '
        'friction="1.2 0.015 0.002"/>'
    ]
    for index in range(segments):
        angle = 2.0 * math.pi * index / segments
        radial = np.array([math.cos(angle), math.sin(angle), 0.0])
        tangent = np.array([-math.sin(angle), math.cos(angle), 0.0])
        local_z = radial * math.sin(wall_tilt) + np.array([0.0, 0.0, math.cos(wall_tilt)])
        local_y = np.cross(local_z, tangent)
        rotation = np.eye(4)
        rotation[:3, 0] = tangent
        rotation[:3, 1] = local_y
        rotation[:3, 2] = local_z
        quaternion = trimesh.transformations.quaternion_from_matrix(rotation)
        centre = radial * centre_radius + np.array([0.0, 0.0, CUP_HEIGHT_M / 2.0])
        panels.append(
            f'<geom type="box" pos="{xml_vector(centre)}" quat="{xml_vector(quaternion)}" '
            f'size="{panel_half_width:.8g} {CUP_WALL_THICKNESS_M / 2:.8g} {wall_length / 2:.8g}" '
            'rgba="0 0 0 0" group="1" contype="1" conaffinity="3" '
            'friction="1.2 0.015 0.002"/>'
        )
    return "\n      ".join(panels)


def xml_vector(values: np.ndarray) -> str:
    return " ".join(f"{float(value):.9g}" for value in np.asarray(values).reshape(-1))


def build_components(
    cup_mesh: trimesh.Trimesh,
    carrot_root: trimesh.Trimesh,
    carrot_leaves: trimesh.Trimesh,
    include_carrots: bool,
) -> dict[str, trimesh.Trimesh]:
    components: dict[str, trimesh.Trimesh] = {
        "tabletop": make_box(
            (TABLE_LENGTH_M, TABLE_WIDTH_M, TABLETOP_THICKNESS_M),
            (0.0, 0.0, TABLETOP_Z_M - TABLETOP_THICKNESS_M / 2.0),
            WHITE,
        )
    }
    leg_height = TABLETOP_Z_M - TABLETOP_THICKNESS_M
    for label, x_value, y_value in (
        ("near_right", 0.405, -0.255),
        ("near_left", -0.405, -0.255),
        ("far_right", 0.405, 0.255),
        ("far_left", -0.405, 0.255),
    ):
        components[f"table_leg_{label}"] = make_box(
            (0.045, 0.045, leg_height),
            (x_value, y_value, leg_height / 2.0),
            LEG_WHITE,
        )
    for label, point in CUP_POINTS_XY.items():
        cup = cup_mesh.copy()
        cup.apply_translation([point[0], point[1], TABLETOP_Z_M])
        components[f"cup_{label}"] = cup
    if include_carrots:
        for label, pose in CARROT_POSES.items():
            transform = transform_from_pose(CUP_POINTS_XY[label], pose)
            for part_name, source in (("root", carrot_root), ("leaves", carrot_leaves)):
                mesh = source.copy()
                mesh.apply_transform(transform)
                components[f"carrot_{label}_{part_name}"] = mesh
    return components


def export_obj(mesh: trimesh.Trimesh, path: Path) -> None:
    path.write_text(trimesh.exchange.obj.export_obj(mesh, include_color=False), encoding="utf-8")


def export_npz(components: dict[str, trimesh.Trimesh], path: Path, include_carrots: bool) -> None:
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    face_component_ids: list[np.ndarray] = []
    face_colours: list[np.ndarray] = []
    offset = 0
    for component_id, mesh in enumerate(components.values()):
        vertices.append(np.asarray(mesh.vertices, dtype=np.float32))
        faces.append(np.asarray(mesh.faces, dtype=np.int32) + offset)
        face_component_ids.append(np.full(len(mesh.faces), component_id, dtype=np.int16))
        face_colours.append(np.asarray(mesh.visual.face_colors, dtype=np.uint8))
        offset += len(mesh.vertices)
    np.savez_compressed(
        path,
        v_template=np.vstack(vertices),
        f=np.vstack(faces),
        face_component_ids=np.concatenate(face_component_ids),
        face_colors=np.vstack(face_colours),
        component_names=np.asarray(list(components), dtype="U40"),
        units=np.asarray("m"),
        coordinate_convention=np.asarray("right-handed; X table-right, Y far, Z up"),
        table_size_m=np.asarray([TABLE_LENGTH_M, TABLE_WIDTH_M, TABLETOP_THICKNESS_M], dtype=np.float32),
        cup_dimensions_m=np.asarray([CUP_HEIGHT_M, CUP_TOP_DIAMETER_M, CUP_BOTTOM_DIAMETER_M], dtype=np.float32),
        includes_carrots=np.asarray(include_carrots),
        source_aligned_frame=np.asarray(SOURCE_FRAME, dtype=np.int32),
    )


def build_mjcf(output_dir: Path, include_carrots: bool) -> str:
    carrot_assets = ""
    carrot_bodies = ""
    if include_carrots:
        carrot_assets = """
    <mesh name="carrot_root_mesh" file="carrot_root_1210.obj"/>
    <mesh name="carrot_leaves_mesh" file="carrot_leaves_1210.obj"/>
    <material name="carrot_root" rgba="0.843 0.145 0.086 1" specular="0.16" shininess="0.22"/>
    <material name="carrot_leaves" rgba="0.294 0.435 0.275 1" specular="0.04" shininess="0.06"/>
"""
        bodies = []
        for label, pose in CARROT_POSES.items():
            point = CUP_POINTS_XY[label]
            q = pose_rotation(pose)
            offset = pose["tip_offset_xy_m"]
            bodies.append(
                f'''<body name="carrot_{label}" pos="{point[0] + offset[0]:.6f} {point[1] + offset[1]:.6f} {TABLETOP_Z_M + pose['tip_above_table_m']:.6f}" quat="{' '.join(f'{v:.9g}' for v in q)}">
      <joint name="carrot_{label}_free" type="free" damping="0.035"/>
      <geom type="mesh" mesh="carrot_root_mesh" material="carrot_root" contype="0" conaffinity="0" mass="0"/>
      <geom type="mesh" mesh="carrot_leaves_mesh" material="carrot_leaves" contype="0" conaffinity="0" mass="0"/>
      <!-- MuJoCo uses the root's convex hull as its physical collision volume. -->
      <geom name="carrot_{label}_collision" type="mesh" mesh="carrot_root_mesh"
            rgba="0 0 0 0" group="1" contype="1" conaffinity="3" mass="0.060"
            friction="1.1 0.012 0.002" solref="0.008 1" solimp="0.98 0.995 0.001"/>
      <geom name="carrot_{label}_leaves_collision" type="mesh" mesh="carrot_leaves_mesh"
            rgba="0 0 0 0" group="1" contype="1" conaffinity="3" mass="0"
            friction="1.1 0.012 0.002" solref="0.008 1" solimp="0.98 0.995 0.001"/>
    </body>'''
            )
        carrot_bodies = "\n    ".join(bodies)

    cup_colliders = cup_collision_geoms()
    cups = "\n    ".join(
        f'''<body name="cup_{label}" pos="{point[0]:.6f} {point[1]:.6f} {TABLETOP_Z_M:.6f}">
      <geom type="mesh" mesh="cup_mesh" material="cup_grey" contype="0" conaffinity="0"/>
      {cup_colliders}
    </body>'''
        for label, point in CUP_POINTS_XY.items()
    )
    model_name = "desk_cups_carrots_1210" if include_carrots else "desk_cups_1210"
    return f'''<mujoco model="{model_name}">
  <compiler angle="degree" meshdir="."/>
  <option gravity="0 0 -9.81" timestep="0.001" integrator="implicitfast"
          iterations="100" noslip_iterations="10" cone="elliptic"/>
  <statistic center="0 0 0.48" extent="1.15"/>
  <visual>
    <quality shadowsize="4096"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.72 0.72 0.72" specular="0.12 0.12 0.12"/>
  </visual>
  <asset>
    <mesh name="cup_mesh" file="cup_1210_estimated.obj"/>
    <material name="table_white" rgba="0.949 0.949 0.933 1" specular="0.12" shininess="0.08"/>
    <material name="leg_white" rgba="0.871 0.878 0.871 1"/>
    <material name="cup_grey" rgba="0.439 0.455 0.475 1" specular="0.12" shininess="0.16"/>
    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.28 0.29 0.31" rgb2="0.36 0.37 0.39" width="512" height="512"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="8 8" reflectance="0.03"/>{carrot_assets}
  </asset>
  <worldbody>
    <light pos="-0.7 -0.8 1.8" dir="0.4 0.35 -1" diffuse="0.82 0.80 0.76" castshadow="true"/>
    <light pos="0.8 0.3 1.4" dir="-0.5 -0.2 -1" diffuse="0.30 0.34 0.40"/>
    <geom name="floor" type="plane" size="1.4 1.4 0.01" material="floor_mat"/>
    <geom name="tabletop" type="box" pos="0 0 {TABLETOP_Z_M - TABLETOP_THICKNESS_M / 2:.6f}" size="{TABLE_LENGTH_M / 2:.6f} {TABLE_WIDTH_M / 2:.6f} {TABLETOP_THICKNESS_M / 2:.6f}" material="table_white" contype="1" conaffinity="3" friction="1.0 0.01 0.002"/>
    <geom name="leg_near_right" type="box" pos="0.405 -0.255 {(TABLETOP_Z_M - TABLETOP_THICKNESS_M) / 2:.6f}" size="0.0225 0.0225 {(TABLETOP_Z_M - TABLETOP_THICKNESS_M) / 2:.6f}" material="leg_white" contype="1" conaffinity="3"/>
    <geom name="leg_near_left" type="box" pos="-0.405 -0.255 {(TABLETOP_Z_M - TABLETOP_THICKNESS_M) / 2:.6f}" size="0.0225 0.0225 {(TABLETOP_Z_M - TABLETOP_THICKNESS_M) / 2:.6f}" material="leg_white" contype="1" conaffinity="3"/>
    <geom name="leg_far_right" type="box" pos="0.405 0.255 {(TABLETOP_Z_M - TABLETOP_THICKNESS_M) / 2:.6f}" size="0.0225 0.0225 {(TABLETOP_Z_M - TABLETOP_THICKNESS_M) / 2:.6f}" material="leg_white" contype="1" conaffinity="3"/>
    <geom name="leg_far_left" type="box" pos="-0.405 0.255 {(TABLETOP_Z_M - TABLETOP_THICKNESS_M) / 2:.6f}" size="0.0225 0.0225 {(TABLETOP_Z_M - TABLETOP_THICKNESS_M) / 2:.6f}" material="leg_white" contype="1" conaffinity="3"/>
    {cups}
    {carrot_bodies}
    <camera name="overview" pos="1.15 -1.30 1.35" xyaxes="0.749 0.662 0 -0.354 0.401 0.845"/>
  </worldbody>
</mujoco>
'''


def preview(components: dict[str, trimesh.Trimesh], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    figure = plt.figure(figsize=(12, 6), dpi=150)
    views = ((24, -58, "Perspective"), (88, -90, "Top view"))
    for index, (elevation, azimuth, label) in enumerate(views, 1):
        axis = figure.add_subplot(1, 2, index, projection="3d")
        for mesh in components.values():
            triangles = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
            colour = np.asarray(mesh.visual.face_colors[0], dtype=float) / 255.0
            collection = Poly3DCollection(
                triangles, facecolor=colour, edgecolor="none", linewidth=0.0, alpha=colour[3]
            )
            axis.add_collection3d(collection)
        axis.set_xlim(-0.50, 0.50)
        axis.set_ylim(-0.35, 0.35)
        axis.set_zlim(0.0, 1.02)
        axis.set_box_aspect((1.0, 0.7, 0.75))
        axis.view_init(elev=elevation, azim=azimuth)
        axis.set_title(label)
        axis.set_xlabel("X (m)")
        axis.set_ylabel("Y (m)")
        if index == 1:
            axis.set_zlabel("Z (m)")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def write_readme(output_dir: Path, include_carrots: bool) -> None:
    scene_name = "desk_cups_carrots_1210" if include_carrots else "desk_cups_1210"
    carrot_text = "" if not include_carrots else """

The D/E/F carrot instances reuse `../carrot/CARROT_1210_ESTIMATED_19CM.npz`
without scale changes. Their image-axis estimates initialize a MuJoCo contact
solve against hollow cup collision volumes. The baked, collision-settled
tilt/azimuth pairs are D=27.65°/234.91°, E=27.24°/155.76° and
F=14.10°/67.77°. Thus D points toward -X/-Y, E toward -X/+Y, and F has a
smaller +X/+Y tilt. These remain image-derived poses rather than measured 6-DoF
ground truth.

Each cup uses 32 convex tapered wall panels plus a solid bottom for collision;
each carrot uses separate convex root and leaf hulls. The visible cup and carrot
meshes remain separate from the transparent collision geoms.

`visualize_desk_scene.py` performs a 2.5 s contact settle before opening the
window. Add `--simulate` to continue stepping the collision dynamics while the
viewer remains open.
"""
    text = f"""# {scene_name}

This asset reconstructs the known 90 x 60 cm white tabletop and six equal grey
cups at the user-specified A--F points. Coordinates are metres, with the table
centre at X=Y=0, X to table-right, Y toward the far row and Z up.

Estimated common cup dimensions are 10.0 cm high, 9.0 cm top outer diameter and
6.0 cm bottom outer diameter. Conservative image-derived ranges are 9.0--11.5,
8.2--9.8 and 5.2--6.8 cm respectively. These are monocular estimates from
aligned Neon frame {SOURCE_FRAME}, not independently surveyed measurements.
{carrot_text}
The tabletop height (75 cm), 3 cm slab thickness and four legs are visualization
assumptions because only tabletop length and width were supplied. They do not
affect cup coordinates relative to the tabletop.

The tabletop slab, four legs and all cup wall/bottom panels are collision-enabled.
Object collision geoms use `contype=1, conaffinity=3`, allowing object-object and
SMPL-X-object contact while the SMPL-X proxy can suppress self-collision.

## Files and visualization

- `{scene_name}.xml`: directly loadable MuJoCo scene.
- `{scene_name}.glb`: coloured scene in metres.
- `{scene_name.upper()}.npz`: pickle-free merged mesh archive.
- `{scene_name}_preview.png`: metric perspective and top views.
- `{scene_name}_report.json`: dimensions, poses, evidence and limitations.

From the repository root:

```bash
conda run --no-capture-output -n mocap_torch \\
  python tests/visualize_desk_scene.py assets/avatar/{output_dir.name}/{scene_name}.xml
```
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=repo_root / "data/1210/3align_frame/front_camera_aligned.mp4")
    parser.add_argument("--alignment", type=Path, default=repo_root / "data/1210/3align_frame/frame_alignment.csv")
    parser.add_argument("--calibration", type=Path, default=repo_root / "assets/neon/scene_camera_370641.json")
    parser.add_argument("--carrot", type=Path, default=repo_root / "assets/avatar/carrot/CARROT_1210_ESTIMATED_19CM.npz")
    parser.add_argument("--desk-cups-dir", type=Path, default=repo_root / "assets/avatar/desk_cups")
    parser.add_argument("--combined-dir", type=Path, default=repo_root / "assets/avatar/desk_cups_carrots")
    args = parser.parse_args()
    for source in (args.video, args.alignment, args.calibration, args.carrot):
        if not source.is_file():
            raise FileNotFoundError(source)

    cup = make_cup()
    carrot_root, carrot_leaves, carrot_sizes = load_carrot(args.carrot)
    source_info = {
        "video": str(args.video.relative_to(repo_root)),
        "video_sha256": sha256(args.video),
        "alignment": str(args.alignment.relative_to(repo_root)),
        "alignment_sha256": sha256(args.alignment),
        "camera_calibration": str(args.calibration.relative_to(repo_root)),
        "camera_calibration_sha256": sha256(args.calibration),
        "carrot_model": str(args.carrot.relative_to(repo_root)),
        "carrot_model_sha256": sha256(args.carrot),
        "primary_aligned_frame": SOURCE_FRAME,
        "inspected_initial_aligned_frame_range_inclusive": [349, 358],
        "primary_neon_source_frame": 534,
        "primary_time_s": 11.636514,
    }

    for output_dir, include_carrots in ((args.desk_cups_dir, False), (args.combined_dir, True)):
        output_dir.mkdir(parents=True, exist_ok=True)
        scene_name = "desk_cups_carrots_1210" if include_carrots else "desk_cups_1210"
        components = build_components(cup, carrot_root, carrot_leaves, include_carrots)
        scene = trimesh.Scene()
        for name, mesh in components.items():
            scene.add_geometry(mesh, geom_name=name, node_name=name)
        scene.export(output_dir / f"{scene_name}.glb")
        export_npz(components, output_dir / f"{scene_name.upper()}.npz", include_carrots)
        export_obj(cup, output_dir / "cup_1210_estimated.obj")
        if include_carrots:
            export_obj(carrot_root, output_dir / "carrot_root_1210.obj")
            export_obj(carrot_leaves, output_dir / "carrot_leaves_1210.obj")
        (output_dir / f"{scene_name}.xml").write_text(build_mjcf(output_dir, include_carrots), encoding="utf-8")
        preview(components, output_dir / f"{scene_name}_preview.png", scene_name)

        report = {
            "schema_version": 1,
            "asset": scene_name,
            "source": source_info,
            "coordinate_convention": "metres; right-handed; tabletop centre X=Y=0; X table-right; Y far; Z up",
            "table": {
                "known_top_length_m": TABLE_LENGTH_M,
                "known_top_width_m": TABLE_WIDTH_M,
                "assumed_top_surface_height_m": TABLETOP_Z_M,
                "assumed_top_thickness_m": TABLETOP_THICKNESS_M,
                "cup_points_xy_m": {key: list(value) for key, value in CUP_POINTS_XY.items()},
            },
            "cup_estimate": {
                "height_m": CUP_HEIGHT_M,
                "plausible_height_range_m": [0.090, 0.115],
                "top_outer_diameter_m": CUP_TOP_DIAMETER_M,
                "plausible_top_outer_diameter_range_m": [0.082, 0.098],
                "bottom_outer_diameter_m": CUP_BOTTOM_DIAMETER_M,
                "plausible_bottom_outer_diameter_range_m": [0.052, 0.068],
                "assumed_wall_thickness_m": CUP_WALL_THICKNESS_M,
                "assumed_bottom_thickness_m": CUP_BOTTOM_THICKNESS_M,
                "basis": "Repeated cup silhouettes divided by the known 0.15 m same-row centre spacing, with Neon intrinsics/table-plane perspective used for the height cross-check.",
                "image_measurements": IMAGE_MEASUREMENTS,
                "appearance": "uniform grey by user instruction",
            },
            "carrots": None if not include_carrots else {
                "reused_scale_without_change": carrot_sizes,
                "cup_pose_by_label": CARROT_POSES,
                "pose_interpretation": "Tip position is relative to the tabletop; tilt is from world +Z; azimuth is in the XY tabletop plane, zero at +X.",
                "pose_revision": {
                    "reestimated_labels": ["D", "E", "F"],
                    "inspected_aligned_frame_range_inclusive": [1, 227],
                    "representative_keyframes": [1, 41, 81, 101, 141, 181, 221],
                    "method": "Solved calibrated camera poses in aligned frames 1 and 181 from the six known cup-rim centres, back-projected each observed root centreline to a world plane, and intersected the two planes. Intermediate orbit frames verify the projected direction signs.",
                    "previous_D_tilt_azimuth_deg": [21.0, 180.0],
                    "previous_E_tilt_azimuth_deg": [23.0, 184.0],
                    "previous_F_tilt_azimuth_deg": [16.0, 190.0],
                    "image_axis_estimates_before_contact_settle": IMAGE_AXIS_ESTIMATES,
                    "contact_settle": {
                        "engine": "MuJoCo",
                        "duration_s": 5.0,
                        "timestep_s": 0.001,
                        "cup_collision": "32 tapered convex wall panels plus a cylindrical bottom",
                        "carrot_collision": "convex hull of the reconstructed root mesh",
                        "baked_into_xml_glb_npz": True,
                    },
                    "image_observations": POSE_IMAGE_OBSERVATIONS,
                },
                "pose_uncertainty_by_label": {
                    "D": {"tilt_deg": 4.0, "azimuth_deg": 9.0, "tip_position_m": 0.006},
                    "E": {"tilt_deg": 7.0, "azimuth_deg": 13.0, "tip_position_m": 0.006},
                    "F": {"tilt_deg": 5.0, "azimuth_deg": 40.0, "tip_position_m": 0.005},
                },
            },
            "mesh": {
                "component_count": len(components),
                "vertex_count": int(sum(len(mesh.vertices) for mesh in components.values())),
                "triangle_count": int(sum(len(mesh.faces) for mesh in components.values())),
                "cup_watertight": bool(cup.is_watertight),
            },
            "limitations": [
                "Cup dimensions and carrot poses are monocular image estimates, not independent measurements.",
                "The image constrains projected carrot tilt more strongly than tabletop-plane azimuth or insertion depth.",
                "Cup-rim centres and root centrelines are manually annotated and retain several-pixel uncertainty from motion blur and partial occlusion.",
                "Carrot leaves and roots are partially occluded by cup walls.",
                "Table height, slab thickness and legs are visualization assumptions; only the 0.90 x 0.60 m top was supplied.",
                "Factory camera intrinsics are not a surveyed camera-to-table extrinsic calibration.",
            ],
        }
        (output_dir / f"{scene_name}_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        write_readme(output_dir, include_carrots)
        print(f"Built {scene_name}: {output_dir}")
        print(f"  components={len(components)} vertices={report['mesh']['vertex_count']} triangles={report['mesh']['triangle_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
