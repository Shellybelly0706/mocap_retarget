#!/usr/bin/env python3
"""Apply reversible soft pinch/grasp constraints to a cleaned SMPL-X result."""

import argparse
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from utils.paths import SMPLX_ASSETS_DIR
    from utils.smplx.semantic_hand import apply_semantic_hand_completion

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="existing cleaned SMPL-X NPZ")
    parser.add_argument(
        "--session",
        type=Path,
        required=True,
        help="aligned recording directory containing frame_alignment.csv",
    )
    parser.add_argument(
        "--hand-annotations",
        type=Path,
        required=True,
        help="validated frame-aligned hand_semantics.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="fresh derived NPZ; the source is never overwritten",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="provenance report (default: OUTPUT_STEM_report.json)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=SMPLX_ASSETS_DIR / "SMPLX_NEUTRAL.npz",
    )
    parser.add_argument(
        "--object-surface",
        type=Path,
        help=(
            "NPZ surface samples for grasp: surface_points, metres, "
            "coordinate_system='smplx_fit_world', and source_frame_numbers "
            "for moving objects"
        ),
    )
    parser.add_argument(
        "--transition-seconds",
        type=float,
        default=0.15,
        help="smooth ease-in/ease-out duration around pinch/grasp intervals",
    )
    parser.add_argument(
        "--maximum-blend",
        type=float,
        default=0.35,
        help="strict upper bound below one for the reversible semantic layer",
    )
    args = parser.parse_args()
    output, report = apply_semantic_hand_completion(
        args.source,
        args.session,
        args.hand_annotations,
        args.model,
        args.output,
        report_path=args.report,
        object_surface_path=args.object_surface,
        parameters={
            "transition_seconds": args.transition_seconds,
            "maximum_blend": args.maximum_blend,
        },
    )
    print(f"Semantic hand completion: {output}")
    print(f"Completion report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
