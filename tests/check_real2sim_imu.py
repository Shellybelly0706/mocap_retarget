#!/usr/bin/env python3
"""Read-only IMU calibration diagnostics for saved real2sim results."""
import argparse
import json
from pathlib import Path
import sys


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--take',choices=('1','2','both'),default='both')
    parser.add_argument('--real2sim',type=Path,help='custom completed real2sim directory (one take)')
    args=parser.parse_args()
    if args.real2sim is not None and args.take=='both':parser.error('Custom directory requires a single take label')
    sys.path.insert(0,str(root/'src'))
    from utils.neon.real2sim.imu_diagnostics import diagnose_imu
    for take in (['1','2'] if args.take=='both' else [args.take]):
        result=diagnose_imu(args.real2sim or root/f'data/1204/real2sim/take_{take}')
        print(json.dumps({'take':take,**result},indent=2),flush=True)


if __name__=='__main__':main()
