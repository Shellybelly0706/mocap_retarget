#!/usr/bin/env python3
"""Compare joint upper-body revisions on identical source frames and views."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def pose_metrics(fit):
    body=fit['pose_body'].reshape(-1,21,3)
    rotations=Rotation.from_rotvec(body[:,[11,14]].reshape(-1,3)).as_matrix().reshape(-1,2,3,3)
    individual=np.linalg.norm(body[:,[11,14]],axis=-1)
    combined=Rotation.from_matrix(rotations[:,0]@rotations[:,1]).magnitude()
    counter=np.degrees(individual.sum(axis=1)-combined)
    from common.reporting import stats
    times=fit['source_relative_time_s'];dt=np.diff(times)
    all_r=Rotation.from_rotvec(body.reshape(-1,3)).as_matrix().reshape(-1,21,3,3)
    velocity=np.diff(all_r,axis=0)/dt[:,None,None,None]
    accel=np.diff(velocity,axis=0)/((dt[1:]+dt[:-1])/2)[:,None,None,None]
    return {'neck_head_counterrotation_deg':stats(counter),
        'frame_57_counterrotation_deg':float(counter[57]),
        'frame_57_spine_neck_head_axis_angle_deg':np.degrees(body[57,[2,5,8,11,14]]).tolist(),
        'rotation_matrix_acceleration_rms_per_s2':float(np.sqrt(np.mean(accel**2)))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before',type=Path,required=True);p.add_argument('--after',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    reports=[json.loads((d/'report.json').read_text()) for d in (args.before,args.after)]
    poses=[dict(np.load(d/'poses.npz')) for d in (args.before,args.after)]
    fits=[];metrics=[]
    for r in reports:
        body=Path(r['body_mesh']);fit=dict(np.load(body.parent/'smplx_fit.npz'));fits.append(fit)
        from postprocessing.analysis.body_fit import canonical_shape_metrics,marker_standoff_metrics
        metrics.append({**pose_metrics(fit),'marker_error':json.loads((body.parent/'fitting_report.json').read_text())['marker_error'],
            'canonical_shape':canonical_shape_metrics(fit),'marker_standoff':marker_standoff_metrics(body,fit)})
    for key in ('timestamp_ns','source_video_frames','source_sample_rows','marker_valid','markers'):
        np.testing.assert_array_equal(fits[0][key],fits[1][key])
    from reconstruction.smplx.torch_data import error_statistics
    common=sorted(set(fits[0]['latent_labels'])&set(fits[1]['latent_labels']))
    for metric,fit in zip(metrics,fits):
        cols=[list(fit['latent_labels']).index(label) for label in common]
        raw=[list(fit['labels']).index('Skeleton_Wen:'+str(label)) for label in common]
        metric['shared_marker_error']=error_statistics(fit['predicted_markers'][:,cols],fit['markers'][:,raw],fit['fitted_marker_valid'][:,cols])
        metric['shared_marker_labels']=common
    same={}
    for key in poses[0]:
        if key.startswith(('world_','imu_','mocap_cube','mocap_glasses','mocap_camera','mocap_raw')) or key in ('timestamp_ns','source_video_frames','raw_markers'):
            same[key]=bool(np.array_equal(poses[0][key],poses[1][key],equal_nan=True))
    assert all(same.values()),{k:v for k,v in same.items() if not v}
    from postprocessing.analysis.head_fit import validate_head_surface
    body=Path(reports[1]['body_mesh'])
    validation=validate_head_surface(body,body.parent/'smplx_fit.npz',reports[1]['session'],glasses=poses[1]['mocap_glasses'])
    summary={'before':metrics[0],'after':metrics[1],'unchanged_source_and_scene_arrays':same,
        'geometry':validation,'scope':'Same-frame fit/geometry/plausibility comparison, not independent body or camera accuracy'}
    (args.output/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    import cv2,mujoco
    from postprocessing.player.scene import Scene
    scenes=[Scene(d,'mocap') for d in (args.before,args.after)]
    renderers=[mujoco.Renderer(s.model,height=480,width=640) for s in scenes]
    try:
        for frame in (0,55,57,59,100,250,450,773):
            centre=scenes[0].renderer.body_mesh.vertices[frame].mean(axis=0).astype(float);centre[2]=1.25
            rows=[]
            for azimuth in (45,135):
                panels=[]
                for name,s,r in zip(('before','after'),scenes,renderers):
                    s.set_frame(frame);s.camera.lookat[:]=centre;s.camera.distance=1.8;s.camera.elevation=-10;s.camera.azimuth=azimuth
                    r.update_scene(s.data,camera=s.camera,scene_option=s.options)
                    im=cv2.cvtColor(r.render(),cv2.COLOR_RGB2BGR)
                    cv2.putText(im,f'{name} | aligned frame {frame}',(15,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
                    panels.append(im)
                rows.append(np.hstack(panels))
            cv2.imwrite(str(args.output/f'frame_{frame:04d}.jpg'),np.vstack(rows))
    finally:
        for r in renderers:r.close()
        for s in scenes:s.renderer.close()
    print(json.dumps({name:{k:summary[name][k] for k in ('marker_error','canonical_shape','frame_57_counterrotation_deg')} for name in ('before','after')},indent=2))

if __name__=='__main__':main()
