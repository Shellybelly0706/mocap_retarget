#!/usr/bin/env python3
"""Overlay raw marker IDs on the two user-selected real Neon hand snapshots.

Image-only visual registration: never updates reconstruction poses or timing.
Native-pixel sphere centres below were inspected on the actual source frames.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

CASES={
 'right':{'frame':728,'crop':[1000,900,1320,1200],
  'anchors':{'CustomMarker1':[1135.5,1097.5],'CustomMarker2':[1082.5,1033.5],
   'CustomMarker3':[1198.5,1042.5],'CustomMarker4':[1166.7,944.0],
   'CustomMarker5':[1204.,954.],'CustomMarker6':[1241.7,989.],
   'CustomMarker7':[1245.,1082.],'RWristIn':[1184.5,1165.5],
   'RWristOut':[1253.5,1149.5],'RHandOut':[1263.,1023.]},
  'uncertain':['CustomMarker7'],'occluded':[]},
 'left':{'frame':351,'crop':[370,690,710,1040],
  'anchors':{'CustomMarker8':[508.5,898.5],'CustomMarker10':[407.5,802.5],
   'CustomMarker11':[584.5,850.5],'CustomMarker13':[432.5,762.5],
   'CustomMarker14':[468.5,728.5],'CustomMarker16':[650.5,810.5],
   'HandIn':[478.5,807.5],'HandOut':[426.5,849.5],'LWristOut':[440.5,923.5]},
  'uncertain':['CustomMarker15'],'occluded':['CustomMarker15']}}


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--result',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 import cv2
 from utils.neon.camera import load_recording_camera_calibration
 report=json.loads((a.result/'report.json').read_text());z=np.load(a.result/'poses.npz');names=list(z['raw_marker_names'])
 calibration=load_recording_camera_calibration(Path(report['recording']));a.output.mkdir(parents=True,exist_ok=True)
 cap=cv2.VideoCapture(report['video']);summary={}
 palette=[(255,195,70),(70,210,255),(150,245,145),(245,130,220),(130,170,255),(250,165,100),(210,245,90),(190,150,255),(120,230,200),(235,180,180)]
 for side,case in CASES.items():
  frame=case['frame'];native=int(z['source_video_frames'][frame]);cap.set(cv2.CAP_PROP_POS_FRAMES,native);ok,im=cap.read()
  if not ok:raise RuntimeError('Exact source frame cannot be decoded')
  anchors=case['anchors'];labels=list(anchors);xyz=np.array([z['raw_markers'][frame,names.index('Skeleton_Wen:'+n)] for n in labels]);uv=np.array(list(anchors.values()),float)
  H=z['mocap_camera'][frame];rotation=H[:3,:3].T;rv=cv2.Rodrigues(rotation)[0];tv=(-rotation@H[:3,3])[:,None].copy()
  # The pose below exists only to check correspondence geometry and estimate a
  # partly occluded marker label. It is not written into any pose result.
  ok,rv,tv=cv2.solvePnP(xyz,uv,calibration.matrix,calibration.distortion,rv,tv,True,cv2.SOLVEPNP_ITERATIVE)
  if not ok:raise RuntimeError('Review-only image registration failed')
  projected=cv2.projectPoints(xyz,rv,tv,calibration.matrix,calibration.distortion)[0][:,0];errors=np.linalg.norm(projected-uv,axis=1)
  positions={label:np.array(point,float) for label,point in anchors.items()}
  for label in case['occluded']:
   point=z['raw_markers'][frame,names.index('Skeleton_Wen:'+label)]
   positions[label]=cv2.projectPoints(point[None],rv,tv,calibration.matrix,calibration.distortion)[0][0,0]
  x0,y0,x1,y1=case['crop'];scale=2.8;crop=cv2.resize(im[y0:y1,x0:x1],None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
  hh,ww=crop.shape[:2];pad=285;header=100;footer=70
  canvas=np.full((hh+header+footer,ww+pad*2,3),(30,28,25),np.uint8);canvas[header:header+hh,pad:pad+ww]=crop
  cv2.putText(canvas,f'{side.upper()} HAND | REAL NEON + RAW MARKER NAMES',(20,35),cv2.FONT_HERSHEY_SIMPLEX,.82,(245,245,245),2,cv2.LINE_AA)
  cv2.putText(canvas,f'Player frame {frame} / Neon frame {native} | ? = uncertain or partly hidden',(20,70),cv2.FONT_HERSHEY_SIMPLEX,.60,(210,210,210),1,cv2.LINE_AA)
  ordered=sorted(positions,key=lambda n:(not n.startswith('CustomMarker'),int(n.replace('CustomMarker','')) if n.startswith('CustomMarker') else n))
  colour={n:palette[i%len(palette)] for i,n in enumerate(ordered)}
  image_positions={n:(xy-[x0,y0])*scale+[pad,header] for n,xy in positions.items()};middle=np.median([xy[0] for xy in image_positions.values()])
  for left in (True,False):
   group=[n for n in ordered if (image_positions[n][0]<=middle)==left];group.sort(key=lambda n:image_positions[n][1])
   for label,y in zip(group,np.linspace(header+70,header+hh-45,len(group))):
    point=tuple(np.rint(image_positions[label]).astype(int));end=(pad-12 if left else pad+ww+12,round(y)-6)
    cv2.line(canvas,point,end,colour[label],2,cv2.LINE_AA)
    radius=13 if label in case['uncertain'] else 10
    cv2.circle(canvas,point,radius,(0,0,0),4,cv2.LINE_AA);cv2.circle(canvas,point,radius,colour[label],2,cv2.LINE_AA)
    text=label+(' ?' if label in case['uncertain'] else '')
    tx=12 if left else pad+ww+18
    cv2.putText(canvas,text,(tx,round(y)),cv2.FONT_HERSHEY_SIMPLEX,.63,colour[label],2,cv2.LINE_AA)
  cv2.putText(canvas,'Labels visually registered for review only. Raw names, poses and timestamps are unchanged.',(20,header+hh+31),cv2.FONT_HERSHEY_SIMPLEX,.52,(225,225,225),1,cv2.LINE_AA)
  cv2.putText(canvas,'Finger identities still need your confirmation; no SMPL-X hand fit is used in this picture.',(20,header+hh+55),cv2.FONT_HERSHEY_SIMPLEX,.52,(225,225,225),1,cv2.LINE_AA)
  output=a.output/f'{side}_frame_{frame:04d}_real_marker_names.png';cv2.imwrite(str(output),canvas)
  summary[side]={'aligned_frame':frame,'source_video_frame':native,'timestamp_ns':int(z['timestamp_ns'][frame]),'crop_native_xyxy':case['crop'],
   'visible_sphere_centres_native_px':anchors,'overlay_centres_native_px':{n:xy.tolist() for n,xy in positions.items()},
   'uncertain_labels':case['uncertain'],'partly_occluded_estimated_labels':case['occluded'],
   'registration_residual_native_px':dict(zip(labels,errors.tolist())),
   'image_only_registration_rms_px':float(np.sqrt(np.mean(errors**2))),
   'scope':'Visually inspected visible sphere correspondences checked against same-frame raw 3D positions. Local PnP is an image-review diagnostic, not independent camera or identity accuracy.',
   'reconstruction_modified':False,'raw_labels_modified':False,'motion_lag_applied_s':0.,'output':str(output.resolve())}
  print(output)
 cap.release();(a.output/'real_marker_overlay_provenance.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':main()
