#!/usr/bin/env python3
"""Reconstruct and validate Neon/MuJoCo alignment locally; preserve source recordings."""
import argparse
import json
from pathlib import Path
import sys


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--take',choices=('1','2','both'),default='both')
    parser.add_argument('--result',type=Path,help='custom cached reconstruction (requires --session)')
    parser.add_argument('--session',type=Path,help='custom authoritative aligned session')
    parser.add_argument('--output',type=Path,help='fresh output directory; both takes create take_1/take_2 underneath')
    parser.add_argument('--calibration-frames',type=int,default=30)
    parser.add_argument('--width',type=int,default=640)
    parser.add_argument('--stride',type=int,default=1,help='evaluate/render every Nth aligned frame; source IDs and time scale retained')
    parser.add_argument('--no-video',action='store_true',help='write metrics/poses/previews without a comparison movie')
    args=parser.parse_args()
    if args.stride<1 or args.width<320 or args.calibration_frames<3:parser.error('Invalid stride, width or calibration window')
    if (args.result is None)!=(args.session is None):parser.error('--result and --session must be supplied together')
    if args.result and args.take=='both':parser.error('Custom sources require --take 1 or 2 as the output label')
    sys.path.insert(0,str(root/'src'))
    from utils.neon.real2sim.workflow import reconstruct_and_compare
    takes=['1','2'] if args.take=='both' else [args.take]
    for take in takes:
        output=args.output or root/f'data/1204/real2sim/take_{take}'
        if args.take=='both' and args.output is not None:output=output/f'take_{take}'
        report=reconstruct_and_compare(
            args.result or root/f'data/1204/reconstruction/recording_{take}_head_calibrated',
            args.session or root/f'data/1204/aligned/recording_{take}',output,
            frame_limit=args.calibration_frames,size=(args.width,args.width*3//4),
            stride=args.stride,write_video=not args.no_video)
        print(json.dumps({'take':take,'output':str(output),'metrics':report['held_out_metrics']},indent=2),flush=True)


if __name__=='__main__':main()
