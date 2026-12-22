#!/usr/bin/env python3
"""Process a mounted-camera scene from raw Motive CSV and native Neon data."""

import argparse
import json
from pathlib import Path
import sys


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from pipeline.scene import run_raw_scene

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motive', type=Path, required=True, help='raw Motive CSV')
    parser.add_argument('--recording', type=Path, required=True, help='native Neon folder')
    parser.add_argument('--target-layout', type=Path, required=True, help='declared initial cube layout')
    body = parser.add_mutually_exclusive_group()
    body.add_argument('--body-mesh', type=Path, help='reuse an aligned fitted body mesh')
    body.add_argument('--c3d', type=Path, help='fit an SMPL-X body from the matching C3D')
    parser.add_argument('--hand-layout', type=Path, help='reconstruct hands with this explicit layout after the C3D body fit')
    parser.add_argument('--device', default='auto', help='SMPL-X device, such as auto, cpu or cuda')
    parser.add_argument('--output', type=Path, required=True, help='fresh processing directory')
    parser.add_argument('--timezone', default='Europe/Berlin')
    parser.add_argument('--kalman-fusion', action=argparse.BooleanOptionalAction, default=True, help='include the Kalman camera and glasses trajectory')
    parser.add_argument('--no-render', action='store_true', help='skip the comparison movie')
    args = parser.parse_args()
    if args.hand_layout and not args.c3d:
        parser.error('--hand-layout requires --c3d')
    for path in (args.motive, args.target_layout, args.recording/'calibration.bin', args.body_mesh, args.c3d, args.hand_layout):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    summary = run_raw_scene(args.motive, args.recording, args.output, args.target_layout, timezone=args.timezone,
        body_mesh=args.body_mesh, c3d=args.c3d, hand_layout=args.hand_layout, device=args.device,
        kalman_fusion=args.kalman_fusion, render=not args.no_render)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
