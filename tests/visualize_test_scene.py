#!/usr/bin/env python3
"""Replay the isolated test scene with original and simulated Neon views."""
import argparse,sys
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--result',type=Path,required=True);p.add_argument('--frame',type=int,default=0);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from utils.test_scene.player import play
play(a.result,a.frame)
