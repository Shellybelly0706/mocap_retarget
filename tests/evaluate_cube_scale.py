#!/usr/bin/env python3
import argparse,sys
from pathlib import Path
p=argparse.ArgumentParser(description="Explicit physical print-scale hypothesis comparison");p.add_argument("--result",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from utils.test_scene.scale_check import compare
compare(a.result,a.output)
