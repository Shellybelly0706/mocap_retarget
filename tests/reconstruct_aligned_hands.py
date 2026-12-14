#!/usr/bin/env python3
"""Reconstruct both hands using confirmed 1210 labels and staged anatomical fitting."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--body',type=Path,required=True);p.add_argument('--c3d',type=Path,required=True)
p.add_argument('--layout',type=Path,default=Path('assets/avatar/smplx/marker_layout/Wen_1210_hand_review/marker_layout.json'))
p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='auto',choices=['auto','cuda','cpu']);p.add_argument('--iterations',type=int,default=160)
a=p.parse_args()
from reconstruction.smplx.aligned_hands import reconstruct_aligned_hands
r=reconstruct_aligned_hands(a.body,a.c3d,a.layout,a.output,device=a.device,iterations=a.iterations)
print(json.dumps({'body_global':r['body_global'],'hand_marker_error':r['hand_marker_error']},indent=2))
