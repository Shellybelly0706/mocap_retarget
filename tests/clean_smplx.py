#!/usr/bin/env python3
"""Clean short discontinuities in an existing MoSh++ Stage-II result."""

import argparse
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from utils.paths import SMPLX_ASSETS_DIR
    from utils.smplx.cleanup import clean_stageii

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        default=SMPLX_ASSETS_DIR / "SMPLX_NEUTRAL.npz",
    )
    parser.add_argument("--jump-floor-m", type=float, default=0.05)
    parser.add_argument("--rotation-floor-degrees", type=float, default=45.0)
    parser.add_argument("--max-excursion-frames", type=int, default=5)
    parser.add_argument(
        "--marker-layout",
        type=Path,
        help="Layout containing semantic finger-marker mappings (default: fit metadata)",
    )
    parser.add_argument("--finger-marker-jump-floor-m", type=float, default=0.03)
    parser.add_argument("--finger-short-gap-seconds", type=float, default=0.25)
    parser.add_argument("--finger-neutral-blend-seconds", type=float, default=0.15)
    parser.add_argument(
        "--finger-pose-outlier-degrees",
        type=float,
        default=12.0,
        help="Residual filtered finger rotation step treated as a burst (default: 12)",
    )
    parser.add_argument(
        "--finger-pose-outlier-padding-seconds", type=float, default=0.05
    )
    parser.add_argument("--hand-prior-sigma-limit", type=float, default=3.5)
    parser.add_argument(
        "--lowpass-hz",
        type=float,
        default=10.0,
        help="Offline zero-phase Butterworth cutoff (default: 10 Hz)",
    )
    parser.add_argument(
        "--hand-lowpass-hz",
        type=float,
        default=6.0,
        help="Finger-joint cutoff, independent of body filtering (default: 6 Hz)",
    )
    parser.add_argument("--lowpass-order", type=int, default=4)
    args = parser.parse_args()
    result, report = clean_stageii(
        args.source,
        args.model,
        args.output,
        marker_layout_path=args.marker_layout,
        finger_marker_jump_floor_m=args.finger_marker_jump_floor_m,
        jump_floor_m=args.jump_floor_m,
        rotation_floor_degrees=args.rotation_floor_degrees,
        max_excursion_frames=args.max_excursion_frames,
        lowpass_cutoff_hz=args.lowpass_hz,
        hand_lowpass_cutoff_hz=args.hand_lowpass_hz,
        lowpass_order=args.lowpass_order,
        finger_short_gap_seconds=args.finger_short_gap_seconds,
        finger_neutral_blend_seconds=args.finger_neutral_blend_seconds,
        finger_pose_outlier_threshold_degrees=args.finger_pose_outlier_degrees,
        finger_pose_outlier_padding_seconds=(
            args.finger_pose_outlier_padding_seconds
        ),
        hand_prior_coefficient_limit=args.hand_prior_sigma_limit,
    )
    print(f"Cleaned Stage-II: {result}")
    print(f"Cleanup report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
