#!/usr/bin/env python3
"""Fit raw OptiTrack surface markers with PyTorch/VPoser or legacy MoSh++."""

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("torch", "moshpp"), default="torch")
    parser.add_argument("--vposer-dir", type=Path, default=root / "data/priors/vposer/V02_05")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--start-frame", type=int, default=0, help="zero-based source row")
    parser.add_argument("--frame-count", type=int, help="source rows to process (smoke default: 120)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--window-overlap", type=int, default=8)
    parser.add_argument("--calibration-iterations", type=int, default=250)
    parser.add_argument("--pose-iterations", type=int, default=200)
    parser.add_argument("--polish-iterations", type=int, default=30)
    parser.add_argument("--fit-shape", action="store_true", help="fit subject shape; default keeps neutral mean shape")
    parser.add_argument("--imu-session", type=Path, help="aligned session identifying the matching native Neon IMU")
    parser.add_argument("--no-imu", action="store_true", help="disable the head tilt baseline explicitly")
    parser.add_argument("--imu-tilt-weight", type=float, default=1.0)
    parser.add_argument("--no-head-refinement", action="store_true", help="keep neck/head on the VPoser decoder manifold")
    parser.add_argument("--temporal-weight", type=float, default=0.0001, help="velocity regularization strength; 0 disables smoothing")
    parser.add_argument("--marker-calibration-rounds", type=int, default=2)
    parser.add_argument("--marker-radius", type=float, default=0.08, help="surface calibration radius in meters")
    parser.add_argument("--full-body-fitting", action="store_true", help="allow VPoser leg poses; default fixes unobserved legs")
    parser.add_argument(
        "--c3d",
        type=Path,
        default=root / "data/1126/mocap/c3d/Take 2026-11-26 11.50.55 AM.c3d",
    )
    parser.add_argument(
        "--layout",
        type=Path,
        default=None,
        help="explicit layout; torch defaults to the 1126 head-prior layout, moshpp to the legacy layout",
    )
    parser.add_argument("--model-dir", type=Path, default=root / "assets/avatar/smplx")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--subject-prefix", default="Zixuan_Skeleton")
    parser.add_argument("--subject-id", type=int, default=0)
    parser.add_argument("--source-up", choices=("y", "z"), default="z")
    parser.add_argument("--sample-step", type=int, help="source-row step (torch default: 1; moshpp: 4)")
    parser.add_argument("--least-avail-markers", type=float, default=0.95)
    parser.add_argument("--optimize-fingers", action="store_true")
    parser.add_argument("--stagei-only", action="store_true")
    parser.add_argument(
        "--init-layout",
        action="store_true",
        help="initialize a draft using exact known labels; never overwrite a valid layout",
    )
    parser.add_argument(
        "--reference-layout",
        type=Path,
        help="reuse exact label assignments from the prior marker layout",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="write preflight diagnostics without starting optimization",
    )
    args = parser.parse_args()
    if args.layout is None:
        name = "Zixuan_upper_25" if args.backend == "torch" else "Zekun_upper_25"
        args.layout = root / "assets/avatar/smplx/marker_layout" / name / "marker_layout.json"
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root / "src/moshpp/src"))
    from utils.smplx.pipeline import preflight, run_legacy_fit

    if args.reference_layout and not args.init_layout:
        parser.error(
            "--reference-layout requires --init-layout and a new --layout path"
        )
    if args.init_layout:
        from utils.markers.layout import initialize_layout
        from utils.markers.layout_io import load_c3d_labels
        from utils.paths import MOSHPP_DIR

        labels = load_c3d_labels(
            args.c3d, MOSHPP_DIR, marker_prefix=args.subject_prefix
        )
        initialize_layout(
            args.layout,
            labels,
            args.c3d,
            MOSHPP_DIR,
            reference_layout_path=args.reference_layout,
        )
    if args.sample_step is None:
        args.sample_step = 1 if args.backend == "torch" else 4
    output = args.output or root / "data/1126/reconstruction/recording_1" / (
        "torch_" + args.mode if args.backend == "torch" else args.mode
    )
    if args.backend == "torch":
        if args.stagei_only:
            parser.error("--stagei-only is available with --backend moshpp")
        from utils.markers.layout_io import atomic_json_write
        from utils.smplx.torch_pipeline import preflight as torch_preflight, run_torch_fit
        selection = dict(subject_prefix=args.subject_prefix, source_up=args.source_up,
                         sample_step=args.sample_step, start_frame=args.start_frame,
                         frame_count=args.frame_count if args.frame_count is not None else
                         120 if args.mode == "smoke" else None)
        inputs = dict(model_path=args.model_dir / "SMPLX_NEUTRAL.npz",
                      vposer_dir=args.vposer_dir, device=args.device,
                      imu_session=None if args.no_imu else args.imu_session or root / "data/1126/aligned/recording_1",
                      **selection)
        if args.check_only:
            _, report = torch_preflight(args.c3d, args.layout, optimize_fingers=args.optimize_fingers, **inputs)
            target = output / ("preflight_check_report.json" if (output / "fitting_report.json").exists()
                               else "preflight_report.json")
            atomic_json_write(target, report)
            print(f"PyTorch/VPoser: {report['expected_fitted_frames']} frames; device={report.get('device', 'unavailable')}")
            print(f"Mapped markers: {len(report['assigned_markers'])}; excluded: {len(report['excluded_capture_markers'])}")
            print("Shape:", "subject fitting enabled" if args.fit_shape else "fixed neutral mean")
            print("Head tilt:", "Neon IMU gravity baseline" if "head_imu" in report else "marker-only")
            for blocker in report["blockers"]:
                print("Needs:", blocker)
            print("Saved:", target)
            return 0 if report["ready"] else 2
        from utils.smplx.torch_fitting import FitSettings
        settings = FitSettings(calibration_iterations=args.calibration_iterations,
            pose_iterations=args.pose_iterations, polish_iterations=args.polish_iterations,
            batch_size=args.batch_size, overlap=args.window_overlap,
            upper_body_only=not args.full_body_fitting, optimize_fingers=args.optimize_fingers,
            temporal_weight=args.temporal_weight, marker_calibration_rounds=args.marker_calibration_rounds,
            marker_radius_m=args.marker_radius, refine_head=not args.no_head_refinement,
            fit_shape=args.fit_shape, imu_tilt_weight=args.imu_tilt_weight)
        report = run_torch_fit(args.c3d, args.layout, output, settings=settings, **inputs)
        print("Saved:", report["smplx_parameters"])
        print("Marker error (mapped observations only):", report["marker_error"])
        return 0
    if args.start_frame or args.frame_count is not None or args.full_body_fitting:
        parser.error("Source-row range and --full-body-fitting options require --backend torch")
    if args.check_only:
        report = preflight(
            args.c3d,
            args.layout,
            model_dir=args.model_dir,
            subject_prefix=args.subject_prefix,
            mode=args.mode,
            sample_step=args.sample_step,
            least_avail_markers=args.least_avail_markers,
        )
        report["source_up_axis"] = args.source_up
        output.mkdir(parents=True, exist_ok=True)
        target = output / "preflight_report.json"
        target.write_text(json.dumps(report, indent=2) + "\n")
        print(
            f"MoSh++ {args.mode}: {report['expected_fitted_frames']} frames at {report['output_frame_rate']:g} Hz"
        )
        print(
            f"Marker layout: {len(report['assigned_markers'])}/{report['layout_marker_count']} assigned"
        )
        for blocker in report["blockers"]:
            print("Needs:", blocker)
        print("Saved:", target)
        return 0 if report["ready"] else 2
    report = run_legacy_fit(
        args.c3d,
        args.layout,
        output,
        model_dir=args.model_dir,
        subject_prefix=args.subject_prefix,
        subject_id=args.subject_id,
        source_up=args.source_up,
        mode=args.mode,
        sample_step=args.sample_step,
        optimize_fingers=args.optimize_fingers,
        least_avail_markers=args.least_avail_markers,
        stagei_only=args.stagei_only,
    )
    print("Saved:", report.get("smplx_parameters", report["stagei_result"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
