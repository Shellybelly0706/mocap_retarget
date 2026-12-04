#!/usr/bin/env python3
"""Run the three raw 1204 test-scene recordings, without body fitting."""
import argparse,sys,json
from pathlib import Path

def main():
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--take',choices=('1','2','reconstruct','all'),default='all');p.add_argument('--output',type=Path,required=True);p.add_argument('--calibration-frames',type=int,default=30)
    a=p.parse_args();from utils.test_scene.pipeline import run
    for take in (['1','2','reconstruct'] if a.take=='all' else [a.take]):
        recording=root/('data/1204/Reconstruct' if take=='reconstruct' else f'data/1204/Neon/{take}')
        session=None if take=='reconstruct' else root/f'data/1204/aligned/recording_{take}'
        report=run(recording,a.output/f'take_{take}',session,a.calibration_frames)
        print(json.dumps({'take':take,'status':report['validation_status'],'error':report['heldout_table_corner_error_px']},indent=2),flush=True)
if __name__=='__main__':main()
