#!/usr/bin/env python3
"""Visualize the fixed baseline table pose and four dynamic tagged cubes in MuJoCo."""

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neon-result", type=Path,
                        default=root / "data/1204/reconstruction/neon_imu_tag4",
                        help="saved table-tag IMU reconstruction (loaded when present)")
    parser.add_argument("--table-only", action="store_true", help="show the standalone table without recording data")
    parser.add_argument("--cube-gaps", choices=("hold", "hide"), default="hold",
                        help="freeze cubes at their last valid pose during gaps (default), or hide them")
    parser.add_argument("--frame", type=int, default=0, help="original Neon video frame for a preview")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-only", action="store_true", help="compile and validate without a GUI"
    )
    mode.add_argument("--render", type=Path, help="save a PNG without opening the viewer")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from utils.avatars.table_scene import (
        render_table_scene,
        validate_table_scene,
        view_table_scene,
    )

    print(json.dumps(validate_table_scene(), indent=2))
    if not args.table_only and (args.neon_result / "imu_reconstruction.npz").is_file():
        from utils.neon.reconstruction_viewer import NeonReconstructionScene
        scene = NeonReconstructionScene(args.neon_result, cube_gap_mode=args.cube_gaps)
        scene.set_frame(args.frame)
        print(scene.status())
        print(f"IMU world calibration: {scene.report['calibration_median_residual_degrees']:.3f} deg median residual")
        if args.render:
            print(f"Saved: {scene.render(args.render)}")
        elif not args.check_only:
            scene.run()
        return
    if args.render:
        print(f"Saved: {render_table_scene(args.render)}")
    elif not args.check_only:
        view_table_scene()


if __name__ == "__main__":
    main()
