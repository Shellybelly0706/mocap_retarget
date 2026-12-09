#!/usr/bin/env python3
"""Play aligned OptiTrack in MuJoCo beside Neon front video with one transport."""

import argparse
import sys
from pathlib import Path


def infer_c3d(session) -> Path:
    """Locate the C3D corresponding to the aligned session's source CSV."""
    try:
        csv_path = Path(session.report["sources"]["motive_csv"]["path"])
    except KeyError as error:
        raise ValueError(
            "alignment.json does not identify its source Motive CSV; pass --fit-c3d"
        ) from error
    candidates = [csv_path.parent.parent / "c3d" / f"{csv_path.stem}.c3d"]
    session_directory = Path(session.directory).resolve()
    if session_directory.parent.name == "3align_frame":
        candidates.append(
            session_directory.parent.parent
            / "1raw/mocap/c3d"
            / f"{csv_path.stem}.c3d"
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    checked = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"Could not infer the matching C3D; checked {checked}. Pass --fit-c3d"
    )


def default_fit_output(session_directory: Path) -> Path:
    """Return a fit directory outside the immutable aligned-session tree."""
    session_directory = Path(session_directory)
    if session_directory.parent.name == "3align_frame":
        return (
            session_directory.parent.parent
            / "2process_smplx"
            / session_directory.name
            / "torch_player_fit"
        )
    return session_directory / "smplx_fit"


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from utils.paths import DATA_DIR, SMPLX_ASSETS_DIR

    default_model = SMPLX_ASSETS_DIR / "SMPLX_NEUTRAL.npz"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "session", type=Path, help="derived session from tests/align_recording.py"
    )
    parser.add_argument(
        "--smplx-model",
        type=Path,
        default=default_model,
        help="local licensed SMPL-X model (default: assets/avatar/smplx/SMPLX_NEUTRAL.npz)",
    )
    parser.add_argument(
        "--skeleton-source",
        choices=("motive", "smplx"),
        default="smplx",
        help="show the exported Motive skeleton or the avatar's SMPL-X hierarchy",
    )
    parser.add_argument(
        "--anatomical-hand-skin",
        action="store_true",
        help=(
            "remove finger-axis twist and cap impossible bends in the rendered "
            "skin while preserving the fitted skeleton and source NPZ"
        ),
    )
    result_group = parser.add_mutually_exclusive_group()
    result_group.add_argument(
        "--fit-smplx",
        action="store_true",
        help="run the GPU SMPL-X/VPoser fitter, then show the saved avatar",
    )
    result_group.add_argument(
        "--smplx-result",
        type=Path,
        help="saved SMPL-X NPZ with source_frame_numbers",
    )
    parser.add_argument(
        "--fit-c3d",
        type=Path,
        help="raw C3D for --fit-smplx; inferred from alignment.json when omitted",
    )
    parser.add_argument(
        "--fit-layout",
        type=Path,
        default=SMPLX_ASSETS_DIR
        / "marker_layout/Zixuan_upper_25/marker_layout.json",
        help="explicit marker-to-SMPL-X surface layout",
    )
    parser.add_argument(
        "--fit-output",
        type=Path,
        help="fresh directory for saved parameters and fit provenance",
    )
    parser.add_argument("--fit-device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--vposer-dir", type=Path, default=DATA_DIR / "priors/vposer/V02_05")
    parser.add_argument("--fit-shape", action="store_true", help="fit subject shape instead of fixed neutral mean")
    parser.add_argument("--no-imu", action="store_true", help="explicit marker-only fitting comparison")
    parser.add_argument("--mount", type=Path, help="saved visual glasses mount JSON")
    parser.add_argument(
        "--hand-annotations",
        type=Path,
        help=(
            "manual frame-aligned hand-semantics JSON; defaults to the recording's "
            "derived data/<collection>/4annotate_semantic_label/<session>/"
            "hand_semantics.json"
        ),
    )
    parser.add_argument(
        "--imu-orientation",
        action="store_true",
        help="orient glasses using recorded module IMU after validating world-heading registration; nose position stays geometric",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate without a GUI; with --fit-smplx, write preflight only",
    )
    parser.add_argument(
        "--render",
        type=Path,
        help="save a paired preview PNG instead of opening the player",
    )
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--focus-head", action="store_true")
    parser.add_argument("--full-body", action="store_true", help="show the lower-body mesh and leg skeleton")
    parser.add_argument(
        "--export-scene",
        type=Path,
        help="write assembled avatar/glasses MJCF for inspection",
    )
    args = parser.parse_args()
    import cv2
    import numpy as np

    from utils.recording.scene import RecordingScene
    from utils.recording.session import load_session

    session = load_session(args.session)
    capture = cv2.VideoCapture(str(session.directory / "front_camera_aligned.mp4"))
    try:
        if not capture.isOpened() or round(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        ) != len(session.times):
            raise ValueError("Aligned video and motion frame counts differ")
    finally:
        capture.release()

    fitted_result = args.smplx_result
    fit_options_used = (args.fit_c3d is not None or args.fit_output is not None or
                        args.fit_shape or args.no_imu or args.fit_device != "auto" or
                        args.vposer_dir != DATA_DIR / "priors/vposer/V02_05" or
                        args.fit_layout != SMPLX_ASSETS_DIR / "marker_layout/Zixuan_upper_25/marker_layout.json")
    if fit_options_used and not args.fit_smplx:
        parser.error("Fitting options require --fit-smplx")
    if args.fit_smplx:
        if args.smplx_model.resolve() != default_model.resolve():
            parser.error("--fit-smplx uses the neutral SMPL-X NPZ model")
        c3d = args.fit_c3d or infer_c3d(session)
        output = args.fit_output or default_fit_output(session.directory)
        from utils.markers.layout_io import atomic_json_write
        from utils.smplx.torch_pipeline import preflight, run_torch_fit

        inputs = dict(model_path=args.smplx_model, vposer_dir=args.vposer_dir,
                      device=args.fit_device, subject_prefix="Zixuan_Skeleton",
                      source_up="z", sample_step=1,
                      imu_session=None if args.no_imu else session.directory)
        if args.check_only:
            _, report = preflight(c3d, args.fit_layout, **inputs)
            target = output / ("preflight_check_report.json" if
                               (output / "fitting_report.json").exists() else "preflight_report.json")
            atomic_json_write(target, report)
            print(f"PyTorch/VPoser: {report['expected_fitted_frames']} frames")
            for blocker in report["blockers"]:
                print("Needs:", blocker)
            print("Saved:", target)
            return 0 if report["ready"] else 2
        from utils.smplx.torch_fitting import FitSettings
        report = run_torch_fit(c3d, args.fit_layout, output,
                               settings=FitSettings(fit_shape=args.fit_shape), **inputs)
        fitted_result = Path(report["smplx_parameters"])
        print("SMPL-X parameters:", fitted_result)

    scene = RecordingScene(
        session,
        args.smplx_model,
        args.mount,
        use_imu=args.imu_orientation,
        fitted_result_path=fitted_result,
        skeleton_source=args.skeleton_source,
        upper_body_only=not args.full_body,
        anatomical_hand_skin=args.anatomical_hand_skin,
    )
    if args.imu_orientation:
        from utils.neon.imu import save_imu_report

        save_imu_report(
            session.directory,
            scene.imu_sampled,
            scene.imu_registration,
            np.array(
                [int(row["timestamp_ns"]) for row in session.mapping], dtype=np.int64
            ),
        )
        registration = scene.imu_registration
        print(
            f"IMU world yaw registration: {registration['world_yaw_degrees']:.2f}°; median residual {registration['median_residual_degrees']:.2f}°; held-out p90 {registration['heldout']['p90_residual_degrees']:.2f}°"
        )
    if not 0 <= args.frame < len(session.times):
        parser.error("--frame is outside the aligned recording")
    scene.set_frame(args.frame)
    if scene.temple_fit:
        for side in ("left", "right"):
            fit = scene.temple_fit[side]
            status = (
                "clearance reached"
                if fit["clearance_reached"]
                else "clearance NOT reached"
            )
            print(
                f"Visual {side} arm opening: {fit['opening_deg']:.2f}°; approximate {status}"
            )
    if args.focus_head:
        scene.focus_head()
    if args.export_scene:
        scene.save_xml(args.export_scene)
    print(
        f"{len(session.times)} paired frames, {session.times[-1]:.3f}s | {scene.label}"
    )
    print(f"Skeleton: {scene.skeleton_label}")
    if scene.marker_legend:
        print(scene.marker_legend)
    if fitted_result:
        registration = scene.fitted_registration
        print(
            "Fitted C3D -> paired Motive CSV registration: "
            f"median {registration['median_error_m']*1000:.3f} mm, "
            f"p95 {registration['p95_error_m']*1000:.3f} mm"
        )
        if args.anatomical_hand_skin:
            print(
                "Avatar hand skin: anatomical display roll and bend limits; "
                "fitted skeleton positions and NPZ unchanged"
            )
        print(
            "Native-rate playback: "
            f"MuJoCo {scene.motion_frame_rate_hz:.1f} Hz "
            f"({len(scene.motion_times)} saved fit rows); "
            f"Neon {1.0 / np.median(np.diff(session.times)):.1f} Hz "
            f"({len(session.times)} video frames); no motion interpolation"
        )
    print(
        "Neon 370641 factory intrinsics; camera optical axes: X right/red, Y down/green, Z forward/blue"
    )
    print("Glasses placement is provisional; global clock agreement is unverified")
    print(
        "IMU frame: module top bar, X right / Y forward / Z up; nominal camera-relative origin"
    )
    if args.render:
        from utils.recording.rendering import render_preview

        render_preview(scene, args.render, args.frame)
        print(f"Saved {args.render}")
    elif not args.check_only:
        from utils.recording.player import RecordingPlayer

        player = RecordingPlayer(scene, args.hand_annotations)
        player.seek(args.frame)
        player.run()
    if scene.temple_fit and not args.check_only:
        scene.save_visual_fit(session.directory / "neon_visual_fit.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
