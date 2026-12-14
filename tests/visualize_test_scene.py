#!/usr/bin/env python3
"""Replay the isolated test scene with original and simulated Neon views."""
import argparse,sys
from pathlib import Path
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--result', type=Path, required=True)
p.add_argument('--frame', type=int, default=0)
p.add_argument('--camera-pose', choices=('imu', 'visual', 'mocap', 'kalman'),
               help='Select a saved camera mode. Kalman uses the fused glasses pose and simulated camera.')
a = p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from postprocessing.player.scene import play
play(a.result,a.frame,a.camera_pose)
