#!/usr/bin/env python3
"""Build a scale-explicit carrot asset from aligned Neon frames 349--433.

The source interval is dynamic and strongly occluded, so this workflow does not
pretend that an unconstrained photogrammetric mesh is available.  It reads every
requested frame, estimates robust visible colours, and builds a conservative
parametric mesh matching the observed root silhouette and leaf arrangement.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import trimesh


FRAME_START = 349
FRAME_END = 433
EXPECTED_FRAME_COUNT = FRAME_END - FRAME_START + 1
TOTAL_LENGTH_M = 0.190
ROOT_LENGTH_M = 0.135
ROOT_MAX_DIAMETER_M = 0.038


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_alignment(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        selected = [
            row
            for row in csv.DictReader(handle)
            if FRAME_START <= int(row["aligned_frame"]) <= FRAME_END
        ]
    indices = [int(row["aligned_frame"]) for row in selected]
    expected = list(range(FRAME_START, FRAME_END + 1))
    if indices != expected:
        raise RuntimeError("frame_alignment.csv does not contain the requested contiguous range")
    return selected


def load_frames(video_path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, FRAME_START)
    frames: list[np.ndarray] = []
    for frame_index in range(FRAME_START, FRAME_END + 1):
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Failed to decode aligned frame {frame_index}")
        frames.append(frame)
    capture.release()
    if len(frames) != EXPECTED_FRAME_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_FRAME_COUNT} frames, decoded {len(frames)}")
    return frames


def robust_rgb(
    pixels_bgr: list[np.ndarray],
    fallback_rgb: tuple[int, int, int],
    *,
    percentile: float = 50.0,
) -> list[int]:
    if not pixels_bgr:
        return list(fallback_rgb)
    pixels = np.concatenate(pixels_bgr, axis=0)
    if len(pixels) < 100:
        return list(fallback_rgb)
    rgb = pixels[:, ::-1]
    return np.rint(np.percentile(rgb, percentile, axis=0)).astype(int).tolist()


def analyse_colours(
    frames: list[np.ndarray], camera_matrix: np.ndarray, distortion: np.ndarray
) -> tuple[list[int], list[int], dict[str, int]]:
    """Use all root observations and early unobscured target-leaf observations."""

    height, width = frames[0].shape[:2]
    map_x, map_y = cv2.initUndistortRectifyMap(
        camera_matrix,
        distortion,
        None,
        camera_matrix,
        (width, height),
        cv2.CV_32FC1,
    )
    root_pixels: list[np.ndarray] = []
    leaf_pixels: list[np.ndarray] = []
    root_count = 0
    leaf_count = 0
    root_aspect_ratios: list[float] = []

    for offset, frame in enumerate(frames):
        aligned_frame = FRAME_START + offset
        undistorted = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(undistorted, cv2.COLOR_BGR2HSV)

        # Frames 399--432 isolate the moving root from the red cup. Track the
        # elongated saturated-red component so cup pixels cannot bias albedo.
        if 399 <= aligned_frame <= 432:
            root_mask = cv2.inRange(hsv, (0, 130, 65), (16, 255, 255))
            root_mask[:, :680] = 0
            root_mask[:, 1050:] = 0
            root_mask[:350, :] = 0
            root_mask[950:, :] = 0
            root_mask = cv2.morphologyEx(
                root_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
            )
            root_mask = cv2.morphologyEx(
                root_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
            )
            candidates: list[tuple[float, np.ndarray, float]] = []
            contours = cv2.findContours(
                root_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]
            for contour in contours:
                area = cv2.contourArea(contour)
                if not 1200 <= area <= 14000:
                    continue
                (centre_x, centre_y), (side_a, side_b), _ = cv2.minAreaRect(contour)
                ratio = max(side_a, side_b) / max(1.0, min(side_a, side_b))
                if (
                    ratio >= 1.8
                    and 735 <= centre_x <= 960
                    and 550 <= centre_y <= 920
                ):
                    candidates.append((area * ratio, contour, ratio))
            if candidates:
                _, contour, ratio = max(candidates, key=lambda item: item[0])
                contour_mask = np.zeros(root_mask.shape, dtype=np.uint8)
                cv2.drawContours(contour_mask, [contour], -1, 255, thickness=-1)
                selected_root = undistorted[(contour_mask > 0) & (root_mask > 0)]
                if len(selected_root) > 200:
                    root_pixels.append(selected_root)
                    root_count += len(selected_root)
                    root_aspect_ratios.append(float(ratio))

        # Before the hand closes, the rightmost carrot's leaves occupy this patch.
        # Later frames are excluded from leaf colour only because glove occlusion is severe.
        if FRAME_START <= aligned_frame <= 358:
            leaf_roi = undistorted[360:555, 690:865]
            leaf_hsv = hsv[360:555, 690:865]
            leaf_hue, leaf_sat, leaf_value = cv2.split(leaf_hsv)
            leaf_mask = (
                (leaf_hue >= 32)
                & (leaf_hue <= 88)
                & (leaf_sat >= 55)
                & (leaf_value >= 30)
                & (leaf_value <= 190)
            )
            selected_leaf = leaf_roi[leaf_mask]
            if selected_leaf.size:
                leaf_pixels.append(selected_leaf)
                leaf_count += len(selected_leaf)

    # The 95th percentile approximates the lit diffuse colour rather than the
    # median shadowed red channel on this glossy prop.
    root_rgb = robust_rgb(root_pixels, (222, 48, 23), percentile=95.0)
    leaf_rgb = robust_rgb(leaf_pixels, (48, 111, 48))
    return root_rgb, leaf_rgb, {
        "root_colour_pixel_count": root_count,
        "leaf_colour_pixel_count": leaf_count,
        "tracked_root_frame_count": len(root_aspect_ratios),
        "tracked_root_aspect_ratio_median": round(float(np.median(root_aspect_ratios)), 4),
    }


def make_root(root_rgb: list[int]) -> trimesh.Trimesh:
    # Table-referenced frames support a roughly 13.5 cm root with a 3.8 cm
    # maximum diameter.  The shoulder is rounded and the tip slightly blunt.
    profile = [
        (0.000, 0.0000),
        (0.004, 0.0030),
        (0.015, 0.0060),
        (0.032, 0.0092),
        (0.055, 0.0124),
        (0.082, 0.0155),
        (0.108, 0.0180),
        (0.124, ROOT_MAX_DIAMETER_M / 2.0),
        (0.132, 0.0168),
        (ROOT_LENGTH_M, 0.0090),
    ]
    radial_segments = 64
    vertices: list[list[float]] = [[0.0, 0.0, profile[0][0]]]
    rings: list[list[int]] = []
    for ring_index, (z_value, radius) in enumerate(profile[1:]):
        t = z_value / profile[-1][0]
        centre_x = 0.00115 * math.sin(math.pi * t) * (0.35 + 0.65 * t)
        centre_y = -0.00050 * math.sin(2.0 * math.pi * t)
        ring: list[int] = []
        for segment in range(radial_segments):
            angle = 2.0 * math.pi * segment / radial_segments
            # A very small ellipticity avoids an implausibly perfect cone.
            x_value = centre_x + radius * math.cos(angle)
            y_value = centre_y + 0.96 * radius * math.sin(angle)
            ring.append(len(vertices))
            vertices.append([x_value, y_value, z_value])
        rings.append(ring)

    faces: list[list[int]] = []
    first = rings[0]
    for segment in range(radial_segments):
        nxt = (segment + 1) % radial_segments
        faces.append([0, first[nxt], first[segment]])
    for lower, upper in zip(rings[:-1], rings[1:]):
        for segment in range(radial_segments):
            nxt = (segment + 1) % radial_segments
            faces.append([lower[segment], lower[nxt], upper[nxt]])
            faces.append([lower[segment], upper[nxt], upper[segment]])
    cap_index = len(vertices)
    vertices.append([0.00115, 0.0, profile[-1][0]])
    top = rings[-1]
    for segment in range(radial_segments):
        nxt = (segment + 1) % radial_segments
        faces.append([top[segment], top[nxt], cap_index])

    mesh = trimesh.Trimesh(vertices=np.asarray(vertices), faces=np.asarray(faces), process=True)
    mesh.fix_normals()
    material = trimesh.visual.material.PBRMaterial(
        name="carrot_root_1210",
        baseColorFactor=[*root_rgb, 255],
        metallicFactor=0.0,
        roughnessFactor=0.48,
    )
    mesh.visual = trimesh.visual.TextureVisuals(material=material)
    return mesh


def leaf_width(t: float, maximum: float, phase: float) -> float:
    envelope = math.sin(math.pi * min(max(t, 0.0), 1.0)) ** 0.65
    serration = 1.0 + 0.14 * math.sin(7.0 * math.pi * t + phase)
    return max(0.00025, maximum * envelope * serration)


def make_leaf(
    leaf_rgb: list[int],
    *,
    azimuth_deg: float,
    tilt_deg: float,
    length: float,
    maximum_width: float,
    phase: float,
    shade: float,
) -> trimesh.Trimesh:
    azimuth = math.radians(azimuth_deg)
    tilt = math.radians(tilt_deg)
    direction = np.array(
        [math.cos(azimuth) * math.sin(tilt), math.sin(azimuth) * math.sin(tilt), math.cos(tilt)]
    )
    side = np.array([-math.sin(azimuth), math.cos(azimuth), 0.0])
    normal = np.cross(side, direction)
    normal /= np.linalg.norm(normal)
    base = np.array(
        [0.0035 * math.cos(azimuth), 0.0035 * math.sin(azimuth), 0.1320]
    )
    thickness = 0.0010
    stations = 11
    vertices: list[np.ndarray] = []
    for station in range(stations):
        t = station / (stations - 1)
        centre = base + direction * (length * t)
        centre += side * (0.0020 * math.sin(math.pi * t) * math.sin(phase))
        centre += normal * (0.0018 * math.sin(math.pi * t) * (0.3 + 0.7 * t))
        width = leaf_width(t, maximum_width, phase)
        left = centre - side * width / 2.0
        right = centre + side * width / 2.0
        vertices.extend(
            [
                left + normal * thickness / 2.0,
                right + normal * thickness / 2.0,
                left - normal * thickness / 2.0,
                right - normal * thickness / 2.0,
            ]
        )

    faces: list[list[int]] = []
    for station in range(stations - 1):
        a = 4 * station
        b = 4 * (station + 1)
        # Front and back skins.
        faces.extend([[a, a + 1, b + 1], [a, b + 1, b]])
        faces.extend([[a + 2, b + 3, a + 3], [a + 2, b + 2, b + 3]])
        # Closed side walls.
        faces.extend([[a, b, b + 2], [a, b + 2, a + 2]])
        faces.extend([[a + 1, a + 3, b + 3], [a + 1, b + 3, b + 1]])
    # Close base and tip.
    faces.extend([[0, 2, 3], [0, 3, 1]])
    end = 4 * (stations - 1)
    faces.extend([[end, end + 1, end + 3], [end, end + 3, end + 2]])

    mesh = trimesh.Trimesh(vertices=np.asarray(vertices), faces=np.asarray(faces), process=True)
    mesh.fix_normals()
    colour = np.clip(np.asarray(leaf_rgb, dtype=float) * shade, 0, 255).astype(int).tolist()
    material = trimesh.visual.material.PBRMaterial(
        name="carrot_leaf_1210",
        baseColorFactor=[*colour, 255],
        metallicFactor=0.0,
        roughnessFactor=0.68,
        doubleSided=True,
    )
    mesh.visual = trimesh.visual.TextureVisuals(material=material)
    return mesh


def scale_scene_to_length(geometries: dict[str, trimesh.Trimesh]) -> float:
    all_vertices = np.vstack([mesh.vertices for mesh in geometries.values()])
    minimum_z = float(all_vertices[:, 2].min())
    maximum_z = float(all_vertices[:, 2].max())
    scale = TOTAL_LENGTH_M / (maximum_z - minimum_z)
    for mesh in geometries.values():
        mesh.vertices[:, 2] -= minimum_z
        mesh.apply_scale(scale)
    return scale


def write_obj(
    obj_path: Path,
    mtl_path: Path,
    geometries: dict[str, trimesh.Trimesh],
    root_rgb: list[int],
    leaf_rgb: list[int],
) -> None:
    def colour_line(rgb: list[int]) -> str:
        return " ".join(f"{channel / 255.0:.7f}" for channel in rgb)

    mtl_path.write_text(
        "\n".join(
            [
                "# Frame-derived colour materials for carrot_1210_estimated_19cm.obj",
                "newmtl carrot_root_1210",
                f"Ka {colour_line([round(channel * 0.18) for channel in root_rgb])}",
                f"Kd {colour_line(root_rgb)}",
                "Ks 0.1800000 0.1800000 0.1800000",
                "Ns 72.0000000",
                "d 1.0000000",
                "illum 2",
                "",
                "newmtl carrot_leaf_1210",
                f"Ka {colour_line([round(channel * 0.16) for channel in leaf_rgb])}",
                f"Kd {colour_line(leaf_rgb)}",
                "Ks 0.0500000 0.0500000 0.0500000",
                "Ns 18.0000000",
                "d 1.0000000",
                "illum 2",
                "",
            ]
        ),
        encoding="utf-8",
    )

    lines = [
        "# 1210 Neon-frame carrot reconstruction; metres, Z-up",
        f"mtllib {mtl_path.name}",
    ]
    vertex_offset = 1
    for name, mesh in geometries.items():
        lines.extend([f"o {name}", f"g {name}"])
        lines.append("usemtl carrot_root_1210" if name == "root" else "usemtl carrot_leaf_1210")
        lines.append("s 1")
        lines.extend(f"v {x:.9f} {y:.9f} {z:.9f}" for x, y, z in mesh.vertices)
        for face in mesh.faces:
            a, b, c = (int(value) + vertex_offset for value in face)
            lines.append(f"f {a} {b} {c}")
        vertex_offset += len(mesh.vertices)
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_smplx_style_npz(
    path: Path,
    geometries: dict[str, trimesh.Trimesh],
    root_rgb: list[int],
    leaf_rgb: list[int],
    alignment: list[dict[str, str]],
) -> None:
    """Write a pickle-free static mesh using SMPL-X's core geometry key names.

    This deliberately does not invent SMPL-X body joints, blend shapes, pose
    correctives, or skinning weights for a rigid prop.  Consumers that only need
    the canonical mesh can use the familiar ``v_template`` and ``f`` arrays.
    """

    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    vertex_colours: list[np.ndarray] = []
    vertex_component_ids: list[np.ndarray] = []
    face_material_ids: list[np.ndarray] = []
    vertex_offset = 0

    for component_id, (name, mesh) in enumerate(geometries.items()):
        mesh_vertices = np.asarray(mesh.vertices, dtype=np.float32)
        mesh_faces = np.asarray(mesh.faces, dtype=np.uint32)
        is_root = name == "root"
        colour = np.asarray([*(root_rgb if is_root else leaf_rgb), 255], dtype=np.uint8)

        vertices.append(mesh_vertices)
        faces.append(mesh_faces + np.uint32(vertex_offset))
        vertex_colours.append(np.tile(colour, (len(mesh_vertices), 1)))
        vertex_component_ids.append(
            np.full(len(mesh_vertices), component_id, dtype=np.uint8)
        )
        face_material_ids.append(
            np.full(len(mesh_faces), 0 if is_root else 1, dtype=np.uint8)
        )
        vertex_offset += len(mesh_vertices)

    np.savez_compressed(
        path,
        # These two keys match the core geometry convention in SMPL-X .npz files.
        v_template=np.vstack(vertices).astype(np.float32, copy=False),
        f=np.vstack(faces).astype(np.uint32, copy=False),
        vertex_colors=np.vstack(vertex_colours).astype(np.uint8, copy=False),
        vertex_component_ids=np.concatenate(vertex_component_ids),
        face_material_ids=np.concatenate(face_material_ids),
        component_names=np.asarray(list(geometries), dtype="<U16"),
        material_names=np.asarray(
            ["carrot_root_1210", "carrot_leaf_1210"], dtype="<U20"
        ),
        material_base_color_srgb=np.asarray(
            [[*root_rgb, 255], [*leaf_rgb, 255]], dtype=np.uint8
        ),
        units=np.asarray("m"),
        up_axis=np.asarray("Z"),
        total_length_m=np.asarray(TOTAL_LENGTH_M, dtype=np.float32),
        source_aligned_frame_range=np.asarray(
            [FRAME_START, FRAME_END], dtype=np.int64
        ),
        source_neon_frame_range=np.asarray(
            [
                int(alignment[0]["neon_source_frame"]),
                int(alignment[-1]["neon_source_frame"]),
            ],
            dtype=np.int64,
        ),
        schema_name=np.asarray("static_mesh_smplx_core_geometry"),
        schema_version=np.asarray(1, dtype=np.int32),
        is_parametric_smplx_body=np.asarray(False),
    )


def validate_smplx_style_npz(path: Path, summary: dict[str, object]) -> None:
    """Reject unsafe/object arrays and verify geometry after serialization."""

    with np.load(path, allow_pickle=False) as archive:
        required = {"v_template", "f", "vertex_colors", "face_material_ids"}
        missing = required.difference(archive.files)
        if missing:
            raise RuntimeError(f"Static mesh NPZ is missing keys: {sorted(missing)}")
        object_keys = [key for key in archive.files if archive[key].dtype.hasobject]
        if object_keys:
            raise RuntimeError(f"Static mesh NPZ contains object arrays: {object_keys}")
        vertices = archive["v_template"]
        faces = archive["f"]
        if vertices.shape != (int(summary["vertex_count"]), 3):
            raise RuntimeError(f"Unexpected NPZ vertex shape: {vertices.shape}")
        if faces.shape != (int(summary["triangle_count"]), 3):
            raise RuntimeError(f"Unexpected NPZ face shape: {faces.shape}")
        if faces.size and int(faces.max()) >= len(vertices):
            raise RuntimeError("Static mesh NPZ contains an out-of-range face index")
        z_extent = float(vertices[:, 2].max() - vertices[:, 2].min())
        if not math.isclose(z_extent, TOTAL_LENGTH_M, abs_tol=1e-7):
            raise RuntimeError(f"Unexpected NPZ Z extent: {z_extent}")


def write_preview(path: Path, geometries: dict[str, trimesh.Trimesh], root_rgb: list[int], leaf_rgb: list[int]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    root_colour = np.asarray(root_rgb, dtype=float) / 255.0
    leaf_colour = np.asarray(leaf_rgb, dtype=float) / 255.0
    all_vertices = np.vstack([mesh.vertices for mesh in geometries.values()])
    horizontal_limit = 1.12 * float(np.abs(all_vertices[:, :2]).max())
    fig = plt.figure(figsize=(10.5, 4.2), dpi=160, facecolor="#f4f4f1")
    for panel, (azimuth, elevation) in enumerate([(35, 18), (130, 20), (225, 15)], start=1):
        axis = fig.add_subplot(1, 3, panel, projection="3d")
        for name, mesh in geometries.items():
            colour = root_colour if name == "root" else leaf_colour
            collection = Poly3DCollection(mesh.triangles, linewidths=0.0, alpha=1.0)
            collection.set_facecolor(colour)
            axis.add_collection3d(collection)
        axis.set_xlim(-horizontal_limit, horizontal_limit)
        axis.set_ylim(-horizontal_limit, horizontal_limit)
        axis.set_zlim(0.0, TOTAL_LENGTH_M)
        axis.set_box_aspect((1.0, 1.0, 2.0))
        axis.view_init(elev=elevation, azim=azimuth)
        axis.set_proj_type("ortho")
        axis.set_axis_off()
    fig.suptitle("Carrot 1210 — estimated 190 mm total length", fontsize=12, color="#30302c")
    fig.tight_layout(pad=0.6)
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def mesh_summary(geometries: dict[str, trimesh.Trimesh]) -> dict[str, object]:
    combined = trimesh.util.concatenate(tuple(geometries.values()))
    return {
        "vertex_count": int(sum(len(mesh.vertices) for mesh in geometries.values())),
        "triangle_count": int(sum(len(mesh.faces) for mesh in geometries.values())),
        "component_count": len(geometries),
        "all_components_watertight": all(mesh.is_watertight for mesh in geometries.values()),
        "bounds_m": np.asarray(combined.bounds).round(9).tolist(),
        "extents_m": np.asarray(combined.extents).round(9).tolist(),
    }


def build_parser(repo_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video",
        type=Path,
        default=repo_root / "data/1210/3align_frame/front_camera_aligned.mp4",
    )
    parser.add_argument(
        "--alignment",
        type=Path,
        default=repo_root / "data/1210/3align_frame/frame_alignment.csv",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=repo_root / "assets/neon/scene_camera_370641.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "assets/avatar/carrot",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    args = build_parser(repo_root).parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    alignment = load_alignment(args.alignment)
    frames = load_frames(args.video)
    with args.calibration.open(encoding="utf-8") as handle:
        calibration = json.load(handle)
    camera_matrix = np.asarray(calibration["camera_matrix"], dtype=np.float64)
    distortion = np.asarray(calibration["dist_coefs"], dtype=np.float64).reshape(-1)
    root_rgb, leaf_rgb, colour_metrics = analyse_colours(frames, camera_matrix, distortion)

    geometries: dict[str, trimesh.Trimesh] = {"root": make_root(root_rgb)}
    leaf_specs = [
        (8.0, 0.0, 0.0580, 0.0180, 0.2, 1.00),
        (72.0, 25.0, 0.0540, 0.0190, 1.1, 0.92),
        (145.0, 34.0, 0.0500, 0.0170, 2.0, 1.06),
        (215.0, 31.0, 0.0520, 0.0180, 2.8, 0.86),
        (292.0, 24.0, 0.0550, 0.0175, 3.7, 1.02),
    ]
    for index, (azimuth, tilt, length, width, phase, shade) in enumerate(leaf_specs):
        geometries[f"leaf_{index + 1}"] = make_leaf(
            leaf_rgb,
            azimuth_deg=azimuth,
            tilt_deg=tilt,
            length=length,
            maximum_width=width,
            phase=phase,
            shade=shade,
        )
    scale = scale_scene_to_length(geometries)

    glb_path = args.output_dir / "carrot_1210_estimated_19cm.glb"
    obj_path = args.output_dir / "carrot_1210_estimated_19cm.obj"
    mtl_path = args.output_dir / "carrot_1210_estimated_19cm.mtl"
    npz_path = args.output_dir / "CARROT_1210_ESTIMATED_19CM.npz"
    preview_path = args.output_dir / "carrot_1210_estimated_19cm_preview.png"
    report_path = args.output_dir / "carrot_1210_reconstruction_report.json"

    scene = trimesh.Scene(geometries)
    scene.export(glb_path)
    write_obj(obj_path, mtl_path, geometries, root_rgb, leaf_rgb)
    write_smplx_style_npz(npz_path, geometries, root_rgb, leaf_rgb, alignment)
    write_preview(preview_path, geometries, root_rgb, leaf_rgb)

    summary = mesh_summary(geometries)
    validate_smplx_style_npz(npz_path, summary)
    report = {
        "schema_version": 1,
        "asset": "carrot_1210_estimated_19cm",
        "method": (
            "All aligned frames 349-433 decoded and undistorted for robust visible-colour statistics; "
            "parametric watertight geometry fitted to the observed rounded-shoulder tapered silhouette."
        ),
        "metric_size_estimate": {
            "interpretation": "overall tip-to-tallest-leaf length",
            "total_length_m": TOTAL_LENGTH_M,
            "plausible_total_length_range_m": [0.17, 0.21],
            "root_length_m": ROOT_LENGTH_M,
            "plausible_root_length_range_m": [0.12, 0.155],
            "root_maximum_diameter_m": ROOT_MAX_DIAMETER_M,
            "plausible_root_maximum_diameter_range_m": [0.03, 0.045],
            "leaf_crown_extension_m": 0.06,
            "table_reference_size_m": [0.90, 0.60],
            "coordinate_convention": "metres, Z-up, root tip at Z=0",
            "basis": (
                "Neon factory intrinsics and distortion; table-plane camera pose from the "
                "known 0.90 x 0.60 m tabletop; exposed root silhouettes in aligned frames "
                "389-397; cup-rim proximity as a monocular depth anchor"
            ),
        },
        "source": {
            "video": str(args.video.relative_to(repo_root)),
            "video_sha256": sha256(args.video),
            "alignment": str(args.alignment.relative_to(repo_root)),
            "alignment_sha256": sha256(args.alignment),
            "camera_calibration": str(args.calibration.relative_to(repo_root)),
            "camera_calibration_sha256": sha256(args.calibration),
            "aligned_frame_range_inclusive": [FRAME_START, FRAME_END],
            "decoded_frame_count": len(frames),
            "first_mapping": alignment[0],
            "last_mapping": alignment[-1],
        },
        "observations": {
            "root_visible_aspect_ratio": (
                "tracked median includes partial cup occlusion; the clearest exposed frames reach "
                "approximately 2.5-2.7 length/maximum diameter"
            ),
            "geometry_root_length_to_max_diameter": round(
                ROOT_LENGTH_M / ROOT_MAX_DIAMETER_M, 3
            ),
            "root_shape": "rounded shoulder, near-axisymmetric taper, slightly blunt tip",
            "leaf_shape": "five thin pointed blades approximating the partially visible green crown",
            "frame_derived_root_rgb_srgb": root_rgb,
            "frame_derived_leaf_rgb_srgb": leaf_rgb,
            **colour_metrics,
        },
        "mesh": summary,
        "npz_format": {
            "core_geometry_keys_matching_smplx": ["v_template", "f"],
            "pickle_free": True,
            "is_parametric_smplx_body": False,
            "omitted_human_only_fields": [
                "J_regressor",
                "kintree_table",
                "weights",
                "shapedirs",
                "posedirs",
                "hand_components",
            ],
        },
        "post_build_uniform_scale": scale,
        "limitations": [
            "The object and egocentric camera both move; this is not a static-scene SfM reconstruction.",
            "The glove occludes the root shoulder and most leaves in the clearest root frames.",
            "Hidden surfaces and leaf thickness are prior-completed rather than directly measured.",
            "Metric dimensions are monocular estimates, not an independently surveyed measurement.",
            "The tabletop has curved and notched edges, and some reference corners are occluded.",
            "The estimated 190 mm total length has a conservative plausible range of 170-210 mm.",
        ],
        "outputs": [
            glb_path.name,
            obj_path.name,
            mtl_path.name,
            npz_path.name,
            preview_path.name,
        ],
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not summary["all_components_watertight"]:
        raise RuntimeError("Generated one or more non-watertight mesh components")
    if not math.isclose(float(summary["extents_m"][2]), TOTAL_LENGTH_M, abs_tol=1e-8):
        raise RuntimeError(f"Unexpected Z extent: {summary['extents_m'][2]}")
    print(json.dumps({"outputs": report["outputs"], "mesh": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
