#!/usr/bin/env python3
"""Process a mounted-camera test scene from raw Motive CSV and native Neon data."""
import argparse
import json
from pathlib import Path
import sys


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'src'))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motive',type=Path,required=True,help='raw Motive CSV')
    parser.add_argument('--recording',type=Path,required=True,help='native Neon folder')
    parser.add_argument('--target-layout',type=Path,required=True,help='declared initial cube layout')
    parser.add_argument('--body-mesh',type=Path,help='optional separately fitted body cache; never used to place the camera or cubes')
    parser.add_argument('--output',type=Path,required=True,help='fresh processing directory')
    parser.add_argument('--timezone',default='Europe/Berlin')
    parser.add_argument('--sensor-fusion',action='store_true',help='export a weighted glasses/head/gyro pose diagnostic')
    parser.add_argument('--kalman-fusion',action='store_true',help='export a Kalman attitude diagnostic using the mounted pose and Neon gyro')
    parser.add_argument('--no-render',action='store_true',help='skip comparison movie, retain validation and replay data')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    for path in (args.motive,args.target_layout,args.recording/'calibration.bin'):
        if not path.is_file():raise FileNotFoundError(path)
    if args.body_mesh is not None and not args.body_mesh.is_file():raise FileNotFoundError(args.body_mesh)
    args.output.mkdir(parents=True)
    incomplete=args.output/'INCOMPLETE';incomplete.write_text('Raw test-scene processing in progress\n')
    from utils.synchronization.preprocessing import align_recording
    from utils.test_scene.mounted import run_mounted
    print('Stage 1: global-timestamp alignment',flush=True)
    alignment=align_recording(args.motive,args.recording,args.output/'aligned',timezone=args.timezone)
    print('Stage 2: mounted camera, fresh detections, RGB fusion, cube tracking and validation',flush=True)
    report=run_mounted(args.recording,args.output/'aligned',args.output/'scene',
        target_layout=args.target_layout,body_mesh=args.body_mesh,render=not args.no_render,
        sensor_fusion=args.sensor_fusion,kalman_fusion=args.kalman_fusion)
    summary=dict(input_motive=str(args.motive.resolve()),recording=str(args.recording.resolve()),
        aligned=str((args.output/'aligned').resolve()),scene=str((args.output/'scene').resolve()),
        frame_count=alignment['frame_count'],pipeline=report['processing_pipeline'],
        camera_sha256=report['object_tracking']['camera_array_sha256'],validation_status=report['validation_status'],
        body_policy='Optional saved body is reused for display, not refitted and never an input to camera/cube reconstruction')
    (args.output/'processing.json').write_text(json.dumps(summary,indent=2)+'\n')
    incomplete.unlink()
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
