#!/usr/bin/env python3
"""Process a mounted scene from an existing global-time alignment."""

import argparse
import json
from pathlib import Path
import sys


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from pipeline.scene import run_aligned_scene

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('recording', 'session', 'output', 'target-layout'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--body-mesh', type=Path)
    parser.add_argument('--kalman-fusion', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--no-render', action='store_true')
    args = parser.parse_args()
    report = run_aligned_scene(args.recording, args.session, args.output, args.target_layout,
        body_mesh=args.body_mesh, kalman_fusion=args.kalman_fusion, render=not args.no_render)
    print(json.dumps({'frames': report['frames'], 'mount': report['mounted_glasses'],
        'raw_marker_diagnostic': report['measured_marker_diagnostic'], 'table_error': report['heldout_table_corner_error_px']}, indent=2))


if __name__ == '__main__':
    main()
