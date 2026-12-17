#!/usr/bin/env python3
"""Visualize the static 1210 carrot NPZ in an interactive MuJoCo viewer."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from xml.sax.saxutils import escape

import mujoco
import numpy as np


REQUIRED_KEYS = {
    "v_template",
    "f",
    "face_material_ids",
    "material_base_color_srgb",
    "total_length_m",
}


def xml_values(values: np.ndarray) -> str:
    array = np.asarray(values).reshape(-1)
    if np.issubdtype(array.dtype, np.integer):
        return " ".join(str(int(value)) for value in array)
    return " ".join(f"{float(value):.9g}" for value in array)


def compact_submesh(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Remove vertices unused by a material group and remap its face indices."""

    used = np.unique(faces.reshape(-1))
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    return vertices[used], remap[faces]


def load_carrot(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Carrot NPZ not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        missing = REQUIRED_KEYS.difference(archive.files)
        if missing:
            raise ValueError(f"Missing required NPZ keys: {sorted(missing)}")
        arrays = {key: np.asarray(archive[key]).copy() for key in archive.files}

    object_keys = [key for key, value in arrays.items() if value.dtype.hasobject]
    if object_keys:
        raise ValueError(f"Object arrays are not allowed: {object_keys}")

    vertices = arrays["v_template"]
    faces = arrays["f"]
    material_ids = arrays["face_material_ids"]
    colours = arrays["material_base_color_srgb"]
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"v_template must have shape (V, 3), got {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"f must have shape (F, 3), got {faces.shape}")
    if material_ids.shape != (len(faces),):
        raise ValueError("face_material_ids must contain one ID per triangle")
    if colours.ndim != 2 or colours.shape[1] != 4:
        raise ValueError("material_base_color_srgb must have shape (M, 4)")
    if faces.size and (int(faces.min()) < 0 or int(faces.max()) >= len(vertices)):
        raise ValueError("f contains an out-of-range vertex index")
    if material_ids.size and int(material_ids.max()) >= len(colours):
        raise ValueError("face_material_ids references a missing material")
    return arrays


def build_model(path: Path) -> tuple[mujoco.MjModel, dict[str, object]]:
    arrays = load_carrot(path)
    vertices = arrays["v_template"].astype(np.float64, copy=False)
    faces = arrays["f"].astype(np.int64, copy=False)
    material_ids = arrays["face_material_ids"].astype(np.int64, copy=False)
    colours = arrays["material_base_color_srgb"].astype(np.float64) / 255.0
    total_length = float(np.asarray(arrays["total_length_m"]).reshape(()))
    tick_count = int(round(total_length * 100.0))

    mesh_assets: list[str] = []
    mesh_geoms: list[str] = []
    material_assets: list[str] = []
    material_labels = ("root", "leaves")
    for material_id, label in enumerate(material_labels):
        selected_faces = faces[material_ids == material_id]
        if not len(selected_faces):
            continue
        selected_vertices, selected_faces = compact_submesh(vertices, selected_faces)
        mesh_assets.append(
            f'<mesh name="carrot_{label}_mesh" '
            f'vertex="{xml_values(selected_vertices)}" '
            f'face="{xml_values(selected_faces)}"/>'
        )
        rgba = xml_values(colours[material_id])
        material_assets.append(
            f'<material name="carrot_{label}_material" rgba="{rgba}" '
            f'specular="{0.20 if material_id == 0 else 0.05}" '
            f'shininess="{0.25 if material_id == 0 else 0.08}"/>'
        )
        mesh_geoms.append(
            f'<geom name="carrot_{label}" type="mesh" '
            f'mesh="carrot_{label}_mesh" material="carrot_{label}_material" '
            'contype="0" conaffinity="0"/>'
        )
        mesh_geoms.append(
            f'<geom name="carrot_{label}_collision" type="mesh" '
            f'mesh="carrot_{label}_mesh" rgba="0 0 0 0" group="1" '
            'contype="1" conaffinity="3"/>'
        )

    xml = f"""
    <mujoco model="carrot_1210_estimated_19cm">
      <compiler angle="radian"/>
      <option gravity="0 0 -9.81"/>
      <statistic center="0 0 {total_length / 2.0:.9g}" extent="{total_length * 1.3:.9g}"/>
      <visual>
        <quality shadowsize="4096"/>
        <headlight ambient="0.42 0.42 0.42" diffuse="0.75 0.75 0.75"
                   specular="0.18 0.18 0.18"/>
        <rgba haze="0.82 0.86 0.90 1"/>
      </visual>
      <asset>
        <texture name="floor_texture" type="2d" builtin="checker"
                 width="512" height="512"
                 rgb1="0.30 0.32 0.34" rgb2="0.40 0.42 0.44"/>
        <material name="floor_material" texture="floor_texture"
                  texrepeat="12 12" reflectance="0.06"/>
        <material name="scale_material" rgba="0.88 0.88 0.84 1"
                  specular="0.1" shininess="0.05"/>
        {''.join(material_assets)}
        {''.join(mesh_assets)}
      </asset>
      <worldbody>
        <light pos="-0.18 -0.16 0.28" dir="0.4 0.35 -1"
               diffuse="0.80 0.78 0.72" castshadow="true"/>
        <light pos="0.16 0.08 0.22" dir="-0.5 -0.2 -1"
               diffuse="0.34 0.38 0.44"/>
        <geom name="floor" type="plane" pos="0 0 -0.002"
              size="0.35 0.35 0.01" material="floor_material"/>
        <body name="carrot_1210">
          {''.join(mesh_geoms)}
        </body>
        <!-- One-centimetre ticks provide a direct scale reference. -->
        <body name="centimetre_scale" pos="-0.050 0 0">
          <geom type="box" pos="0 0 {total_length / 2.0:.9g}"
                size="0.0007 0.0015 {total_length / 2.0:.9g}"
                material="scale_material" contype="0" conaffinity="0"/>
          {''.join(
              f'<geom type="box" pos="0 0 {centimetres / 100:.3f}" '
              f'size="0.004 0.0015 0.00045" material="scale_material" '
              f'contype="0" conaffinity="0"/>'
              for centimetres in range(tick_count + 1)
          )}
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    summary = {
        "source": str(path.resolve()),
        "vertices": int(len(vertices)),
        "triangles": int(len(faces)),
        "total_length_m": total_length,
        "compiled_meshes": int(model.nmesh),
        "compiled_geoms": int(model.ngeom),
    }
    return model, summary


def run_viewer(model: mujoco.MjModel, source: Path) -> None:
    import mujoco.viewer

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    print("Mouse: orbit / pan / zoom | Esc: close")
    with mujoco.viewer.launch_passive(
        model, data, show_left_ui=False, show_right_ui=True
    ) as viewer:
        total_length = float(model.stat.extent / 1.3)
        viewer.cam.lookat[:] = (0.0, 0.0, total_length / 2.0)
        viewer.cam.distance = total_length * 2.45
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -14.0
        viewer.set_texts(
            (
                mujoco.mjtFontScale.mjFONTSCALE_150,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                "Asset\nScale",
                f"{source.name}\n{total_length * 1000.0:.0f} mm tip-to-leaf",
            )
        )
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.01)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "npz",
        nargs="?",
        type=Path,
        default=repo_root
        / "assets/avatar/carrot/CARROT_1210_ESTIMATED_19CM.npz",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate and compile the MuJoCo model without opening a window",
    )
    args = parser.parse_args()

    model, summary = build_model(args.npz)
    print("MuJoCo carrot model:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    if not args.check_only:
        run_viewer(model, args.npz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
