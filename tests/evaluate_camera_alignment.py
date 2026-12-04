#!/usr/bin/env python3
"""Fit and compare hardcoded, initial calibrated and offline real2sim camera transforms."""
import argparse
import json
from pathlib import Path
import sys


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--take',choices=('1','2','both'),default='both')
    parser.add_argument('--real2sim',type=Path,help='custom completed real2sim result, one take only')
    parser.add_argument('--output',type=Path,help='fresh output directory; default is camera_alignment inside each result')
    parser.add_argument('--stride',type=int,default=1,help='render every Nth source frame without changing calibration/evaluation rows')
    args=parser.parse_args()
    if args.stride<1:parser.error('Stride must be positive')
    if args.real2sim and args.take=='both':parser.error('Custom result requires a single take')
    sys.path.insert(0,str(root/'src'))
    from utils.neon.real2sim.overlap import evaluate_camera_options
    for take in (['1','2'] if args.take=='both' else [args.take]):
        directory=args.real2sim or root/f'data/1204/real2sim/take_{take}'
        output=args.output/f'take_{take}' if args.output and args.take=='both' else args.output
        report=evaluate_camera_options(directory,output,stride=args.stride)
        print(json.dumps({'take':take,'recommended_default':report['recommended_default'],
                          'held_out':{name:value['held_out'] for name,value in report['evaluation'].items()},
                          'lever_arm_correction_m':report['lever_arm_correction_m'],
                          'rotation_correction_deg':report['rotation_correction_deg']},indent=2),flush=True)


if __name__=='__main__':main()
