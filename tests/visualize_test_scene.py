#!/usr/bin/env python3
"""Replay the isolated test scene with original and simulated Neon views."""
import argparse,sys
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--result',type=Path,required=True);p.add_argument('--frame',type=int,default=0);p.add_argument('--camera-pose',choices=('imu','visual','mocap'),default=None,help='Defaults to the result camera source. Use native IMU, the separate visual diagnostic, or the three-marker mocap mount');a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from utils.test_scene.player import play
play(a.result,a.frame,a.camera_pose)
