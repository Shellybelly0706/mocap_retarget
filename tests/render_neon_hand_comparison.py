#!/usr/bin/env python3
"""Compare a timestamp-matched Neon frame, camera render and labelled hand view."""
import argparse,json,sys,tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--result',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frame',type=int,required=True);p.add_argument('--hand',choices=('right','left'),required=True);p.add_argument('--labels',type=Path,required=True)
    p.add_argument('--crop',type=int,nargs=4,required=True,metavar=('X0','Y0','X1','Y1'));a=p.parse_args()
    import cv2
    from postprocessing.player.scene import Scene
    from postprocessing.rendering.camera import CameraMatchedRenderer
    from common.paths import SMPLX_ASSETS_DIR
    s=Scene(a.result,'mocap');s.set_frame(a.frame);native=int(s.z['source_video_frames'][a.frame]);stamp=int(s.z['timestamp_ns'][a.frame])
    capture=cv2.VideoCapture(s.report['video']);capture.set(cv2.CAP_PROP_POS_FRAMES,native);ok,real=capture.read();capture.release()
    if not ok:raise RuntimeError('Cannot decode exact source frame')
    # Render the unchanged global arms/hands only. Excluding the approximate
    # face avoids a near-camera skin occlusion in this dedicated hand review.
    mesh=s.renderer.body_mesh
    with np.load(SMPLX_ASSETS_DIR/'SMPLX_NEUTRAL.npz') as model:mask=model['weights'][:,[18,19,20,21,*range(25,55)]].sum(axis=1)>.5
    faces=mesh.faces[mask[mesh.faces].all(axis=1)]
    with tempfile.TemporaryDirectory(prefix='neon_hand_review_') as tmp:
        cache=Path(tmp)/'arms.npz'
        np.savez_compressed(cache,vertices=mesh.vertices[a.frame:a.frame+1],joints=mesh.joints[a.frame:a.frame+1],faces=faces,
            timestamp_ns=mesh.timestamps[a.frame:a.frame+1],source_video_frames=mesh.source_frames[a.frame:a.frame+1])
        renderer=CameraMatchedRenderer(s.view.matrix,s.view.size,body_mesh=cache,target_layout=s.report.get('target_layout'))
        try:
            renderer.set_body_frame(0);renderer.option.skingroup[4]=1;renderer.model.skin_rgba[:,3]=1
            renderer.set_cube_print_widths(s.report['cube_printed_widths_m'])
            rgb,_=renderer.render(s.z['mocap_camera'][a.frame],s.display_poses()[1][a.frame],hold=False,segmentation=False)
            from postprocessing.rendering.skeleton import draw_hand_skeleton
            pixels=draw_hand_skeleton(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),s.renderer.body_mesh,a.frame,renderer.renderer.scene,legend=False)
            sim=s.view.raw_image(pixels,source_matrix=renderer.pixel_matrix)
        finally:renderer.close()
    s.renderer.close();a.output.mkdir(parents=True,exist_ok=True)
    full=np.full((555,1280,3),24,np.uint8);full[45:525,:640]=cv2.resize(real,(640,480));full[45:525,640:]=sim
    for x,title in [(12,f'REAL NEON | native frame {native}'),(652,'SMPL-X arms | same marker-derived camera')]:
        cv2.putText(full,title,(x,29),cv2.FONT_HERSHEY_SIMPLEX,.58,(245,245,245),1,cv2.LINE_AA)
    cv2.putText(full,'Same timestamp and 640x480 distorted pixel canvas; existing camera alignment is uncertain.',(12,546),cv2.FONT_HERSHEY_SIMPLEX,.52,(210,210,210),1,cv2.LINE_AA)
    cv2.imwrite(str(a.output/f'{a.hand}_frame_{a.frame:04d}_camera_comparison.jpg'),full)
    labels=cv2.imread(str(a.labels));assert labels is not None
    x0,y0,x1,y1=a.crop
    if not 0<=x0<x1<=real.shape[1] or not 0<=y0<y1<=real.shape[0]:raise ValueError('Native crop outside frame')
    cropped=real[y0:y1,x0:x1];left_width=800;header=80;height=labels.shape[0]+header
    combined=np.full((height,left_width+labels.shape[1],3),(30,28,25),np.uint8)
    combined[header:,left_width:]=labels
    scale=min((left_width-40)/cropped.shape[1],(labels.shape[0]-100)/cropped.shape[0]);size=(round(cropped.shape[1]*scale),round(cropped.shape[0]*scale))
    crop=cv2.resize(cropped,size,interpolation=cv2.INTER_CUBIC);xx=(left_width-size[0])//2;yy=header+60+(labels.shape[0]-100-size[1])//2
    combined[yy:yy+size[1],xx:xx+size[0]]=crop
    cv2.putText(combined,f'REAL NEON: {a.hand.upper()} HAND',(25,header+28),cv2.FONT_HERSHEY_SIMPLEX,.77,(245,245,245),2,cv2.LINE_AA)
    cv2.putText(combined,f'Aligned frame {a.frame} / native frame {native}',(25,header+57),cv2.FONT_HERSHEY_SIMPLEX,.62,(210,210,210),1,cv2.LINE_AA)
    cv2.putText(combined,'SAME INSTANT | real camera crop + labelled SMPL-X top-down reference',(25,40),cv2.FONT_HERSHEY_SIMPLEX,.85,(245,245,245),2,cv2.LINE_AA)
    cv2.putText(combined,'Different viewpoints. Marker labels are not projected onto the real image.',(25,height-20),cv2.FONT_HERSHEY_SIMPLEX,.56,(220,220,220),1,cv2.LINE_AA)
    name=f'{a.hand}_frame_{a.frame:04d}_real_vs_labelled_smplx.jpg';cv2.imwrite(str(a.output/name),combined)
    metadata={'aligned_frame':a.frame,'source_video_frame':native,'timestamp_ns':stamp,'video':s.report['video'],
        'label_image':str(a.labels.resolve()),'native_crop_xyxy':a.crop,'hand':a.hand,
        'camera_comparison':'Identical 640x480 rational8-distorted canvas, unchanged mounted-marker camera, no fitted lag or visual correction.',
        'body_scope':'Only cached SMPL-X arms and hands shown in sensor render; torso/head excluded to avoid face occlusion.',
        'label_comparison':'Same source frame and time; top-down SMPL-X reference and real RGB are different viewpoints. No unvalidated pixel-to-marker assignment on real image.'}
    (a.output/f'{a.hand}_frame_{a.frame:04d}_comparison.json').write_text(json.dumps(metadata,indent=2)+'\n');print(a.output/name)

if __name__=='__main__':main()
