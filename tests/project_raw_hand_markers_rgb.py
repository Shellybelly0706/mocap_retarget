#!/usr/bin/env python3
"""Project exact raw mocap samples into matched Neon RGB without visual correction."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--result',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 import cv2
 from common.camera.calibration import load_recording_camera_calibration
 from common.camera.projection import project
 report=json.loads((a.result/'report.json').read_text());z=np.load(a.result/'poses.npz');names=list(z['raw_marker_names']);c=load_recording_camera_calibration(Path(report['recording']))
 a.output.mkdir(parents=True,exist_ok=True);cap=cv2.VideoCapture(report['video']);summary={}
 cases=[('left',351,[8,10,11,13,14,15,16],['HandIn','HandOut','LWristOut'],[290,675,720,1050]),
        ('right',728,list(range(1,8)),['RWristIn','RWristOut','RHandOut'],[970,875,1320,1200])]
 for side,frame,ids,extra,box in cases:
  labels=['CustomMarker'+str(i) for i in ids]+extra;cols=[names.index('Skeleton_Wen:'+n) for n in labels]
  xyz=z['raw_markers'][frame,cols];uv=project(xyz,z['calibrated_camera'][frame],c.matrix,c.distortion)
  native=int(z['source_video_frames'][frame]);cap.set(cv2.CAP_PROP_POS_FRAMES,native);ok,im=cap.read();assert ok
  overlay=im.copy()
  for i,(label,pt) in enumerate(zip(labels,uv)):
   if not np.isfinite(pt).all():continue
   point=tuple(np.rint(pt).astype(int));cv2.drawMarker(overlay,point,(0,0,255),cv2.MARKER_CROSS,18,2,cv2.LINE_AA)
   cv2.putText(overlay,label,(point[0]+7,point[1]-7),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),3,cv2.LINE_AA)
   cv2.putText(overlay,label,(point[0]+7,point[1]-7),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,255),1,cv2.LINE_AA)
  cv2.imwrite(str(a.output/f'{side}_frame_{frame:04d}_full_rgb_raw_projection.png'),overlay)
  x0,y0,x1,y1=box;scale=2.4;crop=cv2.resize(im[y0:y1,x0:x1],None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
  hh,ww=crop.shape[:2];pad=275;head=105;footer=70
  canvas=np.full((hh+head+footer,ww+pad*2,3),(30,28,25),np.uint8);canvas[head:head+hh,pad:pad+ww]=crop
  cv2.putText(canvas,f'{side.upper()} HAND | REAL RGB + RAW MOCAP PROJECTION',(18,35),cv2.FONT_HERSHEY_SIMPLEX,.78,(245,245,245),2,cv2.LINE_AA)
  cv2.putText(canvas,f'Player {frame} / Neon {native} | red crosses = projected raw marker centres',(18,70),cv2.FONT_HERSHEY_SIMPLEX,.56,(220,220,220),1,cv2.LINE_AA)
  positions=(uv-[x0,y0])*scale+[pad,head];median=np.nanmedian(positions[:,0])
  for left in (True,False):
   group=[i for i in range(len(labels)) if np.isfinite(positions[i]).all() and (positions[i,0]<=median)==left];group.sort(key=lambda i:positions[i,1])
   for i,y in zip(group,np.linspace(head+65,head+hh-45,len(group))):
    point=tuple(np.rint(positions[i]).astype(int));end=(pad-12 if left else pad+ww+12,round(y)-6)
    cv2.line(canvas,point,end,(110,110,255),1,cv2.LINE_AA)
    cv2.drawMarker(canvas,point,(0,0,0),cv2.MARKER_CROSS,23,5,cv2.LINE_AA);cv2.drawMarker(canvas,point,(40,40,255),cv2.MARKER_CROSS,21,2,cv2.LINE_AA)
    cv2.putText(canvas,labels[i],(12 if left else pad+ww+18,round(y)),cv2.FONT_HERSHEY_SIMPLEX,.61,(155,165,255),2,cv2.LINE_AA)
  cv2.putText(canvas,'Current camera pose + factory rational8 distortion. No SMPL-X, snapping or visual pose fit.',(18,head+hh+31),cv2.FONT_HERSHEY_SIMPLEX,.51,(225,225,225),1,cv2.LINE_AA)
  cv2.putText(canvas,'Crosses should land on the visible balls; offsets expose registration error.',(18,head+hh+55),cv2.FONT_HERSHEY_SIMPLEX,.51,(225,225,225),1,cv2.LINE_AA)
  filename=f'{side}_frame_{frame:04d}_rgb_raw_projection.png';cv2.imwrite(str(a.output/filename),canvas)
  summary[side]={'aligned_frame':frame,'source_video_frame':native,'timestamp_ns':int(z['timestamp_ns'][frame]),'marker_labels':labels,
   'raw_marker_positions_world_m':xyz.tolist(),'projected_native_pixels':uv.tolist(),'camera_pose_source':'calibrated_camera, unchanged',
   'image_registration_applied':False,'SMPLX_used':False,'motion_lag_applied_s':0.,'source_raw_missing_mask':np.isfinite(xyz).all(axis=1).tolist(),
   'crop_native_xyxy':box,'pixel_model':'Native K and recording calibration.bin OpenCV rational8 distortion','output':str((a.output/filename).resolve())}
  print(a.output/filename)
 cap.release();(a.output/'raw_projection_provenance.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':main()
