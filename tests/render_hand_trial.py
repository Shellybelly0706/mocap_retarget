#!/usr/bin/env python3
"""Render exact-frame hand comparisons for review of a trial marker mapping."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--before',type=Path,required=True);p.add_argument('--after',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    import cv2,mujoco
    from utils.test_scene.player import Scene
    scenes=[Scene(d,'mocap') for d in (args.before,args.after)]
    renderers=[mujoco.Renderer(s.model,height=480,width=640) for s in scenes]
    report=json.loads((args.after/'report.json').read_text());fit=dict(np.load(Path(report['body_mesh']).parent/'smplx_fit.npz'))
    # Include start, the reported posture issue, contact phases, end and largest
    # fitted right-finger departure from the mean. Every comparison uses the
    # identical source frame and observer camera on both sides.
    spread=np.linalg.norm(fit['pose_hand'][:,45:]-fit['pose_hand'][:,45:].mean(axis=0),axis=1)
    frames=sorted(set([0,57,200,400,600,len(spread)-1,int(np.argmax(spread))]))
    raw_columns=[list(scenes[1].z['raw_marker_names']).index('Skeleton_Wen:CustomMarker'+str(i)) for i in range(1,8)]
    try:
        for frame in frames:
            centre=scenes[1].renderer.body_mesh.joints[frame,21].copy()
            rows=[]
            for azimuth in (45,135):
                panels=[]
                for name,s,r in zip(('neutral fingers','right-hand trial'),scenes,renderers):
                    s.set_frame(frame);s.show_raw=False;s.options.geomgroup[3]=0
                    s.camera.lookat[:]=centre;s.camera.distance=.36;s.camera.elevation=-25;s.camera.azimuth=azimuth
                    r.update_scene(s.data,camera=s.camera,scene_option=s.options)
                    # Only the seven trial hand observations, not all body markers.
                    for point in s.z['raw_markers'][frame,raw_columns]:
                        if not np.isfinite(point).all():continue
                        g=r.scene.geoms[r.scene.ngeom]
                        mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_SPHERE,np.full(3,.003),point,np.eye(3).ravel(),np.array([1.,.5,.05,1.]));r.scene.ngeom+=1
                    image=cv2.cvtColor(r.render(),cv2.COLOR_RGB2BGR)
                    cv2.putText(image,f'{name} | frame {frame}',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA);panels.append(image)
                rows.append(np.hstack(panels))
            cv2.imwrite(str(args.output/f'right_hand_{frame:04d}.jpg'),np.vstack(rows))
    finally:
        for r in renderers:r.close()
        for s in scenes:s.renderer.close()
    summary={'frames':frames,'extreme_finger_pose_frame':int(np.argmax(spread)),
        'finger_mapping':report['body_fit_summary']['finger_mapping'],
        'per_marker_error':{k:v for k,v in report['body_fit_summary']['per_marker_error'].items() if k.startswith('CustomMarker')},
        'scope':'User-authorized trial of previous right-hand mapping, not independently validated anatomy. Left fingers stay neutral. Orange dots are raw marker centres, nominally 1 cm above skin.'}
    (args.output/'hand_trial.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
