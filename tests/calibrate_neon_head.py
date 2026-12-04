#!/usr/bin/env python3
"""Measure the worn Neon-to-Motive-head transform in an initial shared window."""
import argparse
import json
from pathlib import Path
import sys


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'src'))
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--take',choices=('1','2'),required=True)
    p.add_argument('--session',type=Path)
    p.add_argument('--observations',type=Path,help='existing native detector result, not a position reference')
    p.add_argument('--output',type=Path,help='fresh calibrated result directory')
    p.add_argument('--calibration-frames',type=int,default=30,
                   help='initial synchronized playback rows; table tag is ignored after this window')
    a=p.parse_args()
    from utils.neon.head_reconstruction import reconstruct_head_calibrated
    result=reconstruct_head_calibrated(
        a.session or root/f'data/1204/aligned/recording_{a.take}',
        a.observations or root/f'data/1204/reconstruction/recording_{a.take}_neon',
        a.output or root/f'data/1204/reconstruction/recording_{a.take}_head_calibrated',
        frame_limit=a.calibration_frames)
    print(json.dumps({key:result[key] for key in (
        'method','calibration_window_reference','calibration_window_native_source_frame_range',
        'head_mount_translation_residual_median_m','head_mount_rotation_residual_median_deg',
        'calibration_median_residual_degrees','position_frames','position_source',
        'orientation_source','table_tag_used_after_initial_calibration')},indent=2))


if __name__=='__main__':main()
