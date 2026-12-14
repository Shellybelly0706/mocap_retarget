#!/usr/bin/env python3
"""Reconstruct an aligned Neon take from its three-marker left-side mount."""
import argparse
import json
from pathlib import Path
import sys


def main():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('recording','session','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--body-mesh',type=Path)
    p.add_argument('--target-layout',type=Path)
    p.add_argument('--no-render',action='store_true')
    p.add_argument('--legacy-cubes',action='store_true',help='explicit old decoded-only cube path; no hand/contact processing')
    a=p.parse_args()
    from utils.test_scene.mounted import run_mounted
    report=run_mounted(a.recording,a.session,a.output,body_mesh=a.body_mesh,target_layout=a.target_layout,render=not a.no_render,cube_tracking=not a.legacy_cubes)
    print(json.dumps({'frames':report['frames'],'mount':report['mounted_glasses'],
                     'raw_marker_diagnostic':report['measured_marker_diagnostic'],
                     'table_error':report['heldout_table_corner_error_px']},indent=2))


if __name__=='__main__':
    main()
