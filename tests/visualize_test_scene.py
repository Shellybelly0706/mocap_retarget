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
                        help="saved table-tag IMU reconstruction (loaded when present)")
    parser.add_argument('--take', choices=('1', '2'),
                        help='1204 paired take with a measured head-to-Neon mount and IMU-only orientation')
    parser.add_argument('--real2sim',type=Path,help='camera-matched real2sim result directory; replays calibrated poses by default')
    parser.add_argument('--session', type=Path, help='timestamp-aligned mocap/Neon session for SMPL-X')
    parser.add_argument('--smplx-model', type=Path,
                        default=root/'assets/avatar/smplx/SMPLX_NEUTRAL.npz')
    parser.add_argument('--full-body', action='store_true', help='also display untracked neutral legs')
    parser.add_argument('--glasses-mount',choices=('hardcoded','calibrated','real2sim','legacy'),default=None,
                        help='hardcoded, initial calibrated, or offline real2sim camera transform; legacy is a compatibility alias')
    parser.add_argument('--max-mount-correction-m',type=float,default=.05,
                        help='maximum permitted initial face-anchor residual, metres (default 0.05)')
    parser.add_argument('--max-mount-correction-deg',type=float,default=10.,
                        help='maximum permitted relative mount rotation residual, degrees (default 10)')
    parser.add_argument('--save-mount-calibration',type=Path,
                        help='save residual fit and acceptance/rejection report without overwriting raw recordings')
    parser.add_argument('--save-head-semantics',type=Path,
                        help='save derived head-marker meanings with original track identities and source IDs')
    parser.add_argument("--table-only", action="store_true", help="show the standalone table without recording data")
    parser.add_argument("--cube-gaps", choices=("hold", "hide"), default="hold",
                        help="freeze cubes at their last valid pose during gaps (default), or hide them")
    parser.add_argument("--frame", type=int, default=0, help="playback frame (aligned index when a mocap session is loaded)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-only", action="store_true", help="compile and validate without a GUI"
    )
    mode.add_argument("--render", type=Path, help="save a PNG without opening the viewer")
    args = parser.parse_args()
    if args.glasses_mount=="real2sim" and args.real2sim is None:parser.error("--glasses-mount real2sim requires --real2sim PATH")
    if args.take:
        if args.session is None:
            args.session = root/f'data/1204/aligned/recording_{args.take}'
        if args.neon_result is None:
            args.neon_result = root/f'data/1204/reconstruction/recording_{args.take}_head_calibrated'
    elif args.neon_result is None:
        args.neon_result = root/'data/1204/reconstruction/neon_imu_tag4'
    if args.table_only and (args.session is not None or args.real2sim is not None):
        parser.error('--table-only cannot be combined with --take/--session')
    if args.session is not None and not (args.neon_result/'imu_reconstruction.npz').is_file():
        parser.error(f'Calibrated result missing: {args.neon_result}. Run tests/calibrate_neon_head.py --take {args.take or "N"}')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from utils.avatars.table_scene import (
        render_table_scene,
        validate_table_scene,
        view_table_scene,
    )

    print(json.dumps(validate_table_scene(), indent=2))
    if not args.table_only and (args.real2sim is not None or (args.neon_result / "imu_reconstruction.npz").is_file()):
        from utils.neon.reconstruction_viewer import NeonReconstructionScene
        if args.real2sim is not None:
            from utils.neon.real2sim.viewer import Real2SimScene
            scene=Real2SimScene(args.real2sim,glasses_mount=args.glasses_mount or 'calibrated',
                                cube_gap_mode=args.cube_gaps,smplx_model=args.smplx_model,
                                upper_body_only=not args.full_body)
        else:
            scene = NeonReconstructionScene(args.neon_result, cube_gap_mode=args.cube_gaps,
                                        session=args.session, smplx_model=args.smplx_model,
                                        upper_body_only=not args.full_body,
                                        glasses_mount='legacy' if args.glasses_mount in (None,'hardcoded','legacy') else args.glasses_mount,
                                        max_mount_correction_m=args.max_mount_correction_m,
                                        max_mount_correction_deg=args.max_mount_correction_deg)
        if args.save_mount_calibration is not None:
            scene.save_residual_mount_calibration(args.save_mount_calibration)
        if args.save_head_semantics is not None:
            scene.save_head_marker_semantics(args.save_head_semantics)
        scene.set_frame(args.frame)
        print(scene.status())
        if scene.avatar is not None:
            print(f'{len(scene.times)} paired frames | SMPL-X visual retargeting | neutral dummy fingers | {scene.report.get("position_source","visual tracker")} position | native Neon IMU orientation')
            print(f'Glasses mount: {scene.glasses_mount}')
            if args.real2sim is None:print('Residual calibration: '+(scene.mount_calibration_error or 'accepted'))
            else:print('Real2sim held-out validation: '+str(scene.real2sim_directory/'report.json'))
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
