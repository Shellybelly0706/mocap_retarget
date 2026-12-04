"""Backward visual-camera to IMU consistency analysis, with explicit confidence."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from utils.neon.imu import camera_to_imu
from utils.neon.imu_calibration import inverse_transform

def stats(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    return dict(count=int(len(x)),median=float(np.median(x)),p95=float(np.quantile(x,.95))) if len(x) else dict(count=0)

def analyze(directory):
    directory=Path(directory);z=np.load(directory/'poses.npz');report=json.loads((directory/'report.json').read_text());n=len(z['timestamp_ns']);post=np.arange(n)>=report['calibration']['initial_calibration_source_frame_limit']
    anchors=z['visual_outline_anchor'] if 'visual_outline_anchor' in z else z['visual_source']==1;valid=np.isfinite(z['visual_camera']).all(axis=(1,2));ic=np.eye(4);ic[:3,:3],ic[:3,3]=camera_to_imu();visual_imu=z['visual_camera']@inverse_transform(ic)
    stable=anchors&post
    candidates=visual_imu[stable,:3,:3]@z['imu_native'][stable].transpose(0,2,1)
    # Robust constant alignment fit over anchor frames is a diagnostic: it cannot
    # make time-varying discrepancies disappear through a changing registration.
    error=np.array([])
    if len(candidates):
        constant=Rotation.from_matrix(candidates).mean().as_matrix()
        error=np.degrees(Rotation.from_matrix(constant.T@candidates).magnitude())
    marker_checks={}
    markers=z['raw_markers']
    for a in range(markers.shape[1]):
        for b in range(a+1,markers.shape[1]):
            vec=markers[:,b]-markers[:,a];length=np.linalg.norm(vec,axis=1);good=np.isfinite(length)&(length>.025);initial=good&anchors&~post
            if initial.sum()<3:continue
            baseline=vec/length[:,None]
            imu=np.array(report['calibration']['rotation_global_from_native_imu_world'])@z['imu_native']
            result={}
            for name,r in [('native',imu),('visual',visual_imu[:,:3,:3])]:
                local=np.median(np.einsum('nji,nj->ni',r[initial],baseline[initial]),axis=0);local/=np.linalg.norm(local)
                pred=r@local;cos=np.einsum('ij,ij->i',pred,baseline);e=np.degrees(np.arccos(np.clip(cos,-1,1)))
                result[name+'_direction_error_deg']=stats(e[good&stable])
            marker_checks[f'{a}-{b}']=result
    result=dict(method='Backward camera pose from table RGB -> fixed camera/IMU transform -> implied IMU rotation',source_video_frames_preserved=True,global_timestamp_mapping_changed=False,native_imu_changed=False,table_tag_pose_used_after_initial=False,visual_confidence=dict(outline_pose_frames=int(anchors.sum()),feature_tracked_frames=int(np.sum(z['visual_source']>1)),missing_frames=int((~valid).sum()),outline_fraction=float(anchors.mean())),imu_vs_visual_on_postinitial_outline_frames_deg=stats(z['imu_visual_angle_deg'][stable]),best_constant_registration_remaining_error_deg=stats(error),world_z_difference_on_outline_frames_deg=stats(abs(z['imu_visual_rotation_vector_deg'][stable,2])),native_table_corner_error_on_outline_frames_px=stats(z['table_error_px'][stable]),visual_table_fit_on_outline_frames_px=stats(z['visual_table_error_px'][stable]),raw_marker_baseline_checks=marker_checks,untrusted_flow_inclusive_angle_deg=stats(z['imu_visual_angle_deg'][post]),verdict='Insufficient independent table-outline observations; plane-tracking-only disagreement cannot establish IMU drift.' if len(error)<8 else 'Changing orientation disagreement remains after a constant alignment; initial registration alone is insufficient.' if np.quantile(error,.95)>5 else 'No strong changing orientation discrepancy on accepted outline observations.',limits=['Visual outline fitting residual is not independent camera ground truth.','Feature tracking on an occluded/clipped tabletop can drift; do not diagnose IMU faults from those frames.','Manufacturer extrinsics, tag survey, visual pose ambiguity and global clock agreement remain possible contributors.','No magnetic-field channels are available in these recordings; magnetic interference is not proven.'])
    (directory/'imu_analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t=(z['timestamp_ns']-z['timestamp_ns'][0])/1e9
    fig,ax=plt.subplots(2,1,figsize=(11,7),sharex=True)
    ax[0].plot(t[anchors],z['table_error_px'][anchors],'.',label='Initial tag + native IMU')
    ax[0].plot(t[anchors],z['visual_table_error_px'][anchors],'.',label='Visual table FIT residual')
    ax[0].set_ylabel('Table corner residual / 640-wide px');ax[0].legend();ax[0].grid(alpha=.3)
    ax[1].plot(t,z['imu_visual_angle_deg'],color='.7',alpha=.4,label='Including uncertain plane tracking')
    ax[1].plot(t[anchors],z['imu_visual_angle_deg'][anchors],'.',label='Accepted RGB table-outline poses')
    ax[1].plot(t[anchors],z['imu_visual_rotation_vector_deg'][anchors,2],'.',label='World-Z component')
    ax[1].set(xlabel='Original global-time aligned seconds',ylabel='Visual-implied IMU vs native / degrees');ax[1].legend();ax[1].grid(alpha=.3)
    fig.tight_layout();fig.savefig(directory/'imu_analysis.png',dpi=140);plt.close(fig)
    return result
