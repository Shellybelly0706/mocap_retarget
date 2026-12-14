#!/usr/bin/env python3
"""Fit body motion on an existing authoritative Neon/Motive aligned timeline."""
import argparse
import json
from pathlib import Path
import sys


def main():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',type=Path,required=True)
    p.add_argument('--c3d',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    p.add_argument('--glass-result',type=Path)
    p.add_argument('--head-reference',type=Path)
    p.add_argument('--warm-start',type=Path)
    p.add_argument('--final-refine',action='store_true',help='Small full-pose refinement with frozen warmed shape/attachments')
    p.add_argument('--upper-body-refine',action='store_true',help='Joint torso/shoulder/neck/head refinement with relaxed scalp and stronger pose priors')
    p.add_argument('--shape-refine',action='store_true',help='Refit shared body shape as well as upper-body pose with the corrected marker standoff')
    p.add_argument('--marker-offset-mm',type=float,default=10.,help='Marker-centre distance above local skin, including dorsal hands (default: 10 mm)')
    p.add_argument('--finger-layout',type=Path,help='Explicit user-authorized finger marker mapping; enables a regularized hand fitting trial')
    p.add_argument('--pose-iterations',type=int,help='Override pose iterations per fitting window')
    p.add_argument('--batch-size',type=int,help='Override source frames per fitting window')
    args=p.parse_args()
    from reconstruction.smplx.aligned import fit_aligned_body
    settings=None
    if args.final_refine:
        from reconstruction.smplx.torch_fitting import FitSettings
        settings=FitSettings(batch_size=64,overlap=8,fit_shape=False,learning_rate=.001,calibration_iterations=40,pose_iterations=80,polish_iterations=20,marker_calibration_rounds=0)
    if args.upper_body_refine:
        from reconstruction.smplx.torch_fitting import FitSettings
        settings=FitSettings(batch_size=64,overlap=8,fit_shape=False,learning_rate=.003,
            latent_weight=.3,head_weight=20.,temporal_weight=.001,
            calibration_iterations=120,pose_iterations=250,polish_iterations=30,marker_calibration_rounds=0)
    if args.shape_refine:
        from reconstruction.smplx.torch_fitting import FitSettings
        settings=FitSettings(batch_size=64,overlap=8,fit_shape=True,learning_rate=.003,
            latent_weight=.3,shape_weight=1.,head_weight=20.,temporal_weight=.001,
            calibration_frames=24,calibration_iterations=300,pose_iterations=250,polish_iterations=30,
            marker_calibration_rounds=1,marker_radius_m=.03)
    if args.finger_layout:
        from dataclasses import replace
        from reconstruction.smplx.torch_fitting import FitSettings
        settings=replace(settings or FitSettings(),optimize_fingers=True,hand_weight=.5,pose_iterations=200)
    if args.pose_iterations is not None or args.batch_size is not None:
        from dataclasses import replace
        from reconstruction.smplx.torch_fitting import FitSettings
        settings=replace(settings or FitSettings(),**{k:v for k,v in
            [('pose_iterations',args.pose_iterations),('batch_size',args.batch_size)] if v is not None})
    report=fit_aligned_body(args.session,args.c3d,args.output,device=args.device,glass_result=args.glass_result,head_reference=args.head_reference,warm_start=args.warm_start,settings=settings,marker_offset_m=args.marker_offset_mm/1000,finger_layout=args.finger_layout)
    print(json.dumps({'body_global':report['body_global'],'marker_error':report['marker_error']},indent=2))


if __name__=='__main__':
    main()
