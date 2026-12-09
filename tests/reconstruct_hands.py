#!/usr/bin/env python3
"""Repair short wrist flips and softly refine source SMPL-X hand PCA motion."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("body_result", type=Path, help="fixed first-stage SMPL-X NPZ")
    parser.add_argument("output", type=Path, help="new layered NPZ; never overwrites input")
    parser.add_argument(
        "--c3d",
        type=Path,
        default=(
            root
            / "data/1126/1raw/mocap/c3d/Take 2026-11-26 11.50.55 AM.c3d"
        ),
    )
    parser.add_argument(
        "--hand-layout",
        type=Path,
        default=(
            root
            / "assets/avatar/smplx/marker_layout/Zixuan_1126_upper_hands_39/marker_layout.json"
        ),
        help="explicit finger groups, semantic identities and SMPL-X attachments",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=root / "assets/avatar/smplx/SMPLX_NEUTRAL.npz",
    )
    parser.add_argument("--subject-prefix", default="Zixuan_Skeleton")
    parser.add_argument("--source-up", choices=("y", "z"), default="z")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--allow-provisional-layout",
        action="store_true",
        help="explicitly allow a layout whose own provenance says it is unverified",
    )
    parser.add_argument("--session", type=Path, help="aligned session for reviewed semantics")
    parser.add_argument("--hand-annotations", type=Path)
    parser.add_argument("--object-surface", type=Path)
    parser.add_argument("--maximum-gap-frames", type=int, default=18)
    parser.add_argument("--maximum-distance-std", type=float, default=0.025)
    parser.add_argument("--minimum-auxiliaries", type=int, default=2)
    parser.add_argument("--gap-weight", type=float, default=0.10)
    parser.add_argument("--iterations", type=int, default=180)
    parser.add_argument("--polish-iterations", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--window-overlap", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.025)
    parser.add_argument("--temporal-velocity-weight", type=float, default=2e-4)
    parser.add_argument("--temporal-acceleration-weight", type=float, default=2e-7)
    parser.add_argument(
        "--finger-temporal-velocity-weight", type=float, default=2e-4
    )
    parser.add_argument(
        "--finger-temporal-acceleration-weight", type=float, default=2e-7
    )
    parser.add_argument(
        "--missing-temporal-multiplier",
        type=float,
        default=10.0,
        help="extra PCA/joint smoothing where hand or fingertip evidence is missing",
    )
    parser.add_argument(
        "--overlap-anchor-weight",
        type=float,
        default=0.25,
        help="continuity weight between overlapping optimization windows",
    )
    parser.add_argument("--source-pose-weight", type=float, default=0.50)
    parser.add_argument("--pca-prior-weight", type=float, default=2e-3)
    parser.add_argument(
        "--anatomy-weight",
        type=float,
        default=5.0,
        help="weight for normalized anatomical joint-angle barriers",
    )
    parser.add_argument("--semantic-weight", type=float, default=0.05)
    parser.add_argument("--contact-weight", type=float, default=0.10)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate exact-frame inputs and build gap candidates without fitting",
    )
    args = parser.parse_args()
    if bool(args.session) != bool(args.hand_annotations):
        parser.error("--session and --hand-annotations must be supplied together")
    if args.output.resolve() == args.body_result.resolve():
        parser.error("output must differ from the fixed body result")

    sys.path.insert(0, str(root / "src"))
    from utils.markers.gap_filling import GapFillSettings
    from utils.smplx.hand_reconstruction import (
        HandFitSettings,
        prepare_hand_inputs,
        run_staged_hand_reconstruction,
    )

    gap_settings = GapFillSettings(
        maximum_gap_frames=args.maximum_gap_frames,
        maximum_distance_std_m=args.maximum_distance_std,
        minimum_auxiliaries=args.minimum_auxiliaries,
    )
    fit_settings = HandFitSettings(
        iterations=args.iterations,
        polish_iterations=args.polish_iterations,
        batch_size=args.batch_size,
        overlap=args.window_overlap,
        learning_rate=args.learning_rate,
        gap_candidate_weight=args.gap_weight,
        temporal_velocity_weight=args.temporal_velocity_weight,
        temporal_acceleration_weight=args.temporal_acceleration_weight,
        finger_temporal_velocity_weight=args.finger_temporal_velocity_weight,
        finger_temporal_acceleration_weight=(
            args.finger_temporal_acceleration_weight
        ),
        missing_temporal_multiplier=args.missing_temporal_multiplier,
        overlap_anchor_weight=args.overlap_anchor_weight,
        source_pose_weight=args.source_pose_weight,
        pca_prior_weight=args.pca_prior_weight,
        anatomy_weight=args.anatomy_weight,
        semantic_weight=args.semantic_weight,
        contact_weight=args.contact_weight,
    )
    common = dict(
        subject_prefix=args.subject_prefix,
        source_up=args.source_up,
        allow_provisional_layout=args.allow_provisional_layout,
        gap_settings=gap_settings,
        session_directory=args.session,
        annotations_path=args.hand_annotations,
        object_surface_path=args.object_surface,
    )
    if args.check_only:
        data = prepare_hand_inputs(
            args.body_result,
            args.c3d,
            args.hand_layout,
            args.model,
            **common,
        )
        print(json.dumps(data.report, indent=2))
        return 0

    report = run_staged_hand_reconstruction(
        args.body_result,
        args.c3d,
        args.hand_layout,
        args.model,
        args.output,
        report_path=args.report,
        fit_settings=fit_settings,
        device=args.device,
        **common,
    )
    print("Saved:", report["output"])
    print("Observed marker error:", report["observed_marker_error"])
    print("Evidence counts:", report["evidence_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
