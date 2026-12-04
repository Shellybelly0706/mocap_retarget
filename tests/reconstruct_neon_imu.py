#!/usr/bin/env python3
"""Calibrate Neon IMU world from initial tag frames and reconstruct glasses/cube motion."""
import argparse
import json
from pathlib import Path
import sys


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'src'))
    from utils.paths import DATA_DIR
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recording',type=Path,nargs='?',default=DATA_DIR/'1204/Reconstruct')
    p.add_argument('--output',type=Path,default=DATA_DIR/'1204/reconstruction/neon_imu_tag4')
    p.add_argument('--apriltag-library',type=Path)
    p.add_argument('--calibration-frames',type=int,default=10)
    p.add_argument('--cube-calibration',type=Path,
                   help='prior calibration.json for the same physical cubes; permits missing initial cube detections')
    p.add_argument('--tag-size',type=float,default=.03,help='Detection boundary in metres: 6/10 of the confirmed 5 cm printed pattern')
    a=p.parse_args()
    from utils.neon.reconstruction import reconstruct_imu
    print(json.dumps(reconstruct_imu(a.recording,a.output,library=a.apriltag_library,
        calibration_frames=a.calibration_frames,tag_size_m=a.tag_size,
        cube_calibration=a.cube_calibration),indent=2))


if __name__=='__main__':main()
