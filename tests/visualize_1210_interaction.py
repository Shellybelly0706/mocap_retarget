#!/usr/bin/env python3
"""Play the 1210 fitted person with the reconstructed tabletop interaction."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


CUP_POINTS_XY_M = {
    "A": (0.20, -0.10),
    "B": (0.05, -0.10),
    "C": (-0.10, -0.10),
    "D": (0.20, 0.05),
    "E": (0.05, 0.05),
    "F": (-0.10, 0.05),
}

# Six cup-rim centres in the order C, B, A, F, E, D.  The 10 cm cup height
# puts these landmarks at local Z=0.85 m in the existing tabletop asset.
PNP_OBJECT_POINTS_M = np.asarray(
    [
        [-0.10, -0.10, 0.85],
        [0.05, -0.10, 0.85],
        [0.20, -0.10, 0.85],
        [-0.10, 0.05, 0.85],
        [0.05, 0.05, 0.85],
        [0.20, 0.05, 0.85],
    ],
    dtype=np.float64,
)

PNP_IMAGE_POINTS = {
    1: [[450, 625], [610, 606], [775, 586], [460, 529], [606, 515], [760, 499]],
    181: [[1024, 359], [1040, 415], [1060, 485], [1142, 378], [1162, 445], [1197, 506]],
}

# These are aligned-video event bounds.  Between them each carrot follows a
# continuous right-wrist-relative trajectory; outside them it stays in a cup.
TRANSFER_SPECS = (
    ("D", "D", "A", 363, 411, 0.90),
    ("E", "E", "B", 464, 509, 0.90),
    ("F", "F", "C", 551, 599, 0.90),
    ("D", "A", "D", 676, 710, 0.90),
    ("E", "B", "E", 761, 799, 0.90),
    ("F", "C", "F", 845, 883, 0.90),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def label_refined_fit_metadata(path: Path) -> dict:
    """Validate that playback will use the optimization-based label layer."""
    with np.load(path, allow_pickle=False) as result:
        files = set(result.files)
        required = (
            "trans",
            "staged_hand_pose_hand",
            "staged_hand_semantic_labels",
            "staged_hand_semantic_confidence",
            "staged_hand_report_json",
        )
        missing = [name for name in required if name not in files]
        if missing:
            raise ValueError(
                "SMPL-X result is not the label-refined optimization output; "
                f"missing: {', '.join(missing)}"
            )
        if "semantic_hand_completion_pose_hand" in files:
            raise ValueError(
                "This workflow requires optimization_based/staged_hand_fit.npz, "
                "not a rule-based semantic-completion layer"
            )
        frame_count = len(result["trans"])
        pose = np.asarray(result["staged_hand_pose_hand"])
        labels = np.asarray(result["staged_hand_semantic_labels"])
        confidence = np.asarray(result["staged_hand_semantic_confidence"])
        if pose.shape != (frame_count, 90):
            raise ValueError(
                "staged_hand_pose_hand must have shape "
                f"{(frame_count, 90)}, got {pose.shape}"
            )
        if labels.shape != (frame_count, 2) or confidence.shape != (frame_count, 2):
            raise ValueError(
                "staged semantic labels/confidence must have shape "
                f"{(frame_count, 2)}"
            )
        report = json.loads(str(result["staged_hand_report_json"].item()))

    semantics = report.get("semantics", {})
    if semantics.get("enabled") is not True:
        raise ValueError("The staged hand fit was not optimized with semantic labels")
    return {
        "selected_body_pose_layer": (
            "staged_hand_pose_body" if "staged_hand_pose_body" in files else "pose_body"
        ),
        "selected_hand_pose_layer": "staged_hand_pose_hand",
        "semantic_labels_array": "staged_hand_semantic_labels",
        "semantic_confidence_array": "staged_hand_semantic_confidence",
        "semantic_optimization_enabled": True,
        "semantic_annotations": semantics.get("annotations"),
        "semantic_annotations_sha256": semantics.get("annotation_sha256"),
        "labeled_frame_counts": semantics.get("labeled_frame_counts", {}),
    }


def local_carrot_poses(source_xml: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    import xml.etree.ElementTree as ET

    root = ET.parse(source_xml).getroot()
    poses = {}
    for label in "DEF":
        body = root.find(f"./worldbody/body[@name='carrot_{label}']")
        if body is None:
            raise KeyError(f"Source scene has no carrot_{label}")
        poses[label] = (
            np.fromstring(body.get("pos"), sep=" ", dtype=np.float64),
            np.fromstring(body.get("quat"), sep=" ", dtype=np.float64),
        )
    return poses


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from utils.neon.camera import load_scene_camera_calibration
    from utils.recording.scene import RecordingScene
    from utils.recording.session import load_session
    from utils.recording.tabletop import (
        CameraTableObservation,
        ObjectTransfer,
        add_tabletop_interaction,
        apply_contact_driven_transfers,
        build_carrot_tracks,
        load_interaction_trajectory,
        register_table_from_camera_positions,
        resolve_carrot_static_penetrations,
        save_interaction_artifacts,
        validate_transfer_collisions,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--session", type=Path, default=root / "data/1210/3align_frame"
    )
    parser.add_argument(
        "--smplx-result",
        type=Path,
        default=root / "data/1210/5hand_refine/optimization_based/staged_hand_fit.npz",
    )
    parser.add_argument(
        "--smplx-model",
        type=Path,
        default=root / "assets/avatar/smplx/SMPLX_NEUTRAL.npz",
    )
    parser.add_argument(
        "--table-scene",
        type=Path,
        default=root
        / "assets/avatar/desk_cups_carrots/desk_cups_carrots_1210.xml",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=root / "assets/neon/scene_camera_370641.json",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=root / "data/1210/6scene_reconstruction/optimization_based",
    )
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--render", type=Path, help="save one paired PNG and exit")
    parser.add_argument(
        "--check-only", action="store_true", help="build and validate without GUI"
    )
    parser.add_argument(
        "--show-collisions",
        action="store_true",
        help="show translucent object and SMPL-X collision proxies",
    )
    parser.add_argument(
        "--rebuild-interaction",
        action="store_true",
        help="ignore the schema-v2 trajectory cache and refit all six contacts",
    )
    parser.add_argument(
        "--upper-body-only",
        action="store_true",
        help="hide the lower-body skin/branches as a display-only cut",
    )
    parser.add_argument(
        "--anatomical-hand-skin",
        action="store_true",
        help="apply the existing anatomy-only hand display correction",
    )
    parser.add_argument(
        "--hand-annotations",
        type=Path,
        default=root / "data/1210/4annotate_semantic_label/hand_semantics.json",
        help="frame-aligned labels shown over the MuJoCo and Neon views",
    )
    args = parser.parse_args()
    for required in (
        args.session,
        args.smplx_result,
        args.smplx_model,
        args.table_scene,
        args.calibration,
        args.hand_annotations,
    ):
        if not required.exists():
            raise FileNotFoundError(required)

    fit_metadata = label_refined_fit_metadata(args.smplx_result)
    session = load_session(args.session)
    from utils.recording.hand_semantics import HandSemanticStore

    semantic_store = HandSemanticStore(args.hand_annotations, session)
    if not 0 <= args.frame < len(session.times):
        parser.error("--frame is outside the aligned video")
    scene = RecordingScene(
        session,
        args.smplx_model,
        fitted_result_path=args.smplx_result,
        skeleton_source="smplx",
        upper_body_only=args.upper_body_only,
        anatomical_hand_skin=args.anatomical_hand_skin,
    )
    scene.label += " | label-refined hands"
    calibration = load_scene_camera_calibration(args.calibration)
    observations = [
        CameraTableObservation(frame, np.asarray(points, dtype=np.float64))
        for frame, points in PNP_IMAGE_POINTS.items()
    ]
    registration = register_table_from_camera_positions(
        scene, calibration, PNP_OBJECT_POINTS_M, observations
    )
    transfers = [ObjectTransfer(*spec) for spec in TRANSFER_SPECS]
    carrot_tracks, cup_poses = build_carrot_tracks(
        scene,
        registration,
        CUP_POINTS_XY_M,
        local_carrot_poses(args.table_scene),
        transfers,
        initial_cups={"D": "D", "E": "E", "F": "F"},
    )
    trajectory_cache = args.output_directory / "interaction_trajectory_1210.npz"
    report_cache = args.output_directory / "interaction_scene_1210_report.json"
    use_cache = trajectory_cache.is_file() and not args.rebuild_interaction
    if use_cache:
        print(f"Loading cached contact trajectory: {trajectory_cache}", flush=True)
        load_interaction_trajectory(
            trajectory_cache, scene, carrot_tracks, registration
        )
    add_tabletop_interaction(scene, args.table_scene, registration, carrot_tracks)
    scene.set_collision_visibility(args.show_collisions)
    if use_cache:
        if not report_cache.is_file():
            raise FileNotFoundError(
                f"Cached trajectory has no matching report: {report_cache}"
            )
        event_report = json.loads(report_cache.read_text())["events"]
    else:
        event_report = apply_contact_driven_transfers(
            scene,
            carrot_tracks,
            cup_poses,
            transfers,
            initial_cups={"D": "D", "E": "E", "F": "F"},
        )
    penetration_tolerance_m = 0.0005
    penetration_resolution = resolve_carrot_static_penetrations(
        scene,
        carrot_tracks,
        penetration_tolerance_m=penetration_tolerance_m,
    )

    table_top = registration.translation_world_from_table_m + np.array([0.0, 0.0, 0.75])
    torso = np.median(scene.skeleton_positions[:, [0, 12, 15]].reshape(-1, 3), axis=0)
    scene.camera.lookat[:] = 0.65 * table_top + 0.35 * torso
    scene.camera.distance = 2.25
    scene.camera.azimuth = (
        np.degrees(
            np.arctan2(
                registration.rotation_world_from_table[1, 0],
                registration.rotation_world_from_table[0, 0],
            )
        )
        + 150.0
    ) % 360.0
    scene.camera.elevation = -22.0
    scene.set_frame(args.frame)
    collision_validation = validate_transfer_collisions(
        scene,
        transfers,
        penetration_tolerance_m=penetration_tolerance_m,
        strict=True,
    )

    provenance = {
        "aligned_video": str((args.session / "front_camera_aligned.mp4").resolve()),
        "aligned_video_sha256": sha256(args.session / "front_camera_aligned.mp4"),
        "frame_alignment": str((args.session / "frame_alignment.csv").resolve()),
        "frame_alignment_sha256": sha256(args.session / "frame_alignment.csv"),
        "smplx_result": str(args.smplx_result.resolve()),
        "smplx_result_sha256": sha256(args.smplx_result),
        "smplx_fit_layers": fit_metadata,
        "visualized_hand_labels": str(args.hand_annotations.resolve()),
        "visualized_hand_labels_sha256": sha256(args.hand_annotations),
        "visualized_hand_label_intervals": len(semantic_store.annotations),
        "smplx_model": str(args.smplx_model.resolve()),
        "smplx_model_sha256": sha256(args.smplx_model),
        "table_scene": str(args.table_scene.resolve()),
        "table_scene_sha256": sha256(args.table_scene),
        "camera_calibration": str(args.calibration.resolve()),
        "camera_calibration_sha256": sha256(args.calibration),
        "collision_resolution": penetration_resolution,
    }
    trajectory_path, report_path = save_interaction_artifacts(
        args.output_directory,
        scene,
        registration,
        carrot_tracks,
        event_report,
        collision_validation,
        provenance,
    )
    xml_path = args.output_directory / "interaction_scene_1210.xml"
    display_frame = scene.frame
    scene.set_frame(0)
    scene.save_xml(xml_path)
    scene.set_frame(display_frame)

    initial_frame = display_frame
    contact_summary = []
    contact_frames = {0, len(session.times) - 1}
    for spec in TRANSFER_SPECS:
        contact_frames.update((spec[3], (spec[3] + spec[4]) // 2, spec[4]))
    for frame in sorted(contact_frames):
        scene.set_frame(frame)
        worst_contact = min(
            scene.data.contact,
            key=lambda contact: float(contact.dist),
            default=None,
        )
        worst_distance = float(worst_contact.dist) if worst_contact is not None else 0.0
        worst_pair = (
            (
                scene.model.geom(worst_contact.geom1).name,
                scene.model.geom(worst_contact.geom2).name,
            )
            if worst_contact is not None
            else (None, None)
        )
        contact_summary.append((frame, scene.data.ncon, worst_distance, worst_pair))
    scene.set_frame(initial_frame)
    print(
        f"Table registration: yaw={np.degrees(np.arctan2(registration.rotation_world_from_table[1,0], registration.rotation_world_from_table[0,0])):.2f} deg, "
        f"position residual median/max={np.median(registration.position_residuals_m)*1000:.1f}/{np.max(registration.position_residuals_m)*1000:.1f} mm"
    )
    print(
        f"Scene: {scene.model.nbody} bodies, {scene.model.ngeom} geoms, "
        f"{len(scene.motion_times)} native SMPL-X rows, {len(session.times)} Neon frames"
    )
    print(
        "SMPL-X hands: staged_hand_pose_hand "
        "(optimization-based, semantic labels enabled); "
        f"overlay labels: {args.hand_annotations}"
    )
    print("Contact keyframes:", ", ".join(
        f"{frame}:n={count},min={distance*1000:.2f}mm,pair={pair}"
        for frame, count, distance, pair in contact_summary
    ))
    print(
        "Transfer collision scan:",
        ", ".join(
            f"{item['carrot']}:{item['source_cup']}->{item['target_cup']}="
            f"{item['worst_signed_distance_m']*1000:.2f}mm"
            for item in collision_validation
        ),
    )
    print(
        "Collision correction:",
        ", ".join(
            f"{item['carrot']}={item['corrected_motion_frames']} frames,"
            f" max lift {item['maximum_lift_m']*1000:.2f}mm"
            for item in penetration_resolution
        ),
    )
    print("Trajectory:", trajectory_path)
    print("Report:", report_path)
    print("Scene XML:", xml_path)

    if args.render:
        from utils.recording.rendering import render_preview

        render_preview(scene, args.render, args.frame)
        print("Rendered:", args.render)
    elif not args.check_only:
        from utils.recording.player import RecordingPlayer

        player = RecordingPlayer(scene, args.hand_annotations)
        player.seek(args.frame)
        player.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
