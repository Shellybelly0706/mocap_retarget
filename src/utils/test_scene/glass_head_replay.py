"""Combine marker-only glasses motion with a separately supervised body fit."""
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

from utils.neon.marker_pose import mount_reference
from utils.smplx.glass_head import marker_supported_gap_poses,continuous_head_marker_bridge
from utils.neon.cube_reconstruction import reconstruct_cubes
from utils.neon.camera import load_recording_camera_calibration
from utils.test_scene.geometry import cube_tag_references
from utils.test_scene.cube_layout import seed_legacy_tracks
from utils.avatars.table_scene import load_table_reference
from utils.test_scene.pipeline import stats,write_json


def repair_glass_head(result,body_cache,output):
    result,body_cache,output=map(Path,(result,body_cache,output))
    if output.exists():raise FileExistsError(output)
    z=dict(np.load(result/'poses.npz'));report=json.loads((result/'report.json').read_text())
    with np.load(body_cache) as body:
        if not np.array_equal(body['timestamp_ns'],z['timestamp_ns']):raise ValueError('Body/glasses timestamps differ')
        heads=body['head_pose_world']
    ids,reference,cad_camera=mount_reference()
    mapping=report['mounted_glasses']['marker_mapping']
    source_names=list(mapping)
    local=np.array([reference[ids.index(mapping[name])] for name in source_names])
    original=z.get('motive_glasses_original',z['mocap_glasses']).copy()
    raw_names=list(z['raw_marker_names'])
    head_columns=[next(i for i,n in enumerate(raw_names) if n.rsplit(':',1)[-1]==label) for label in ('HeadTop','HeadFront','HeadSide')]
    bridge,bridge_report=continuous_head_marker_bridge(original,z['mocap_raw_marker_valid'].all(axis=1),z['raw_markers'][:,head_columns],z['timestamp_ns'])
    poses,source=marker_supported_gap_poses(original,z['mocap_raw_markers'],local,bridge)
    camera=poses@cad_camera
    unchanged_camera=np.array_equal(camera,z['mocap_camera'])
    z['motive_glasses_original']=original;z['motive_camera_original']=z.get('motive_camera_original',z['mocap_camera']).copy()
    z['mocap_glasses']=poses;z['mocap_camera']=camera
    z['mocap_pose_source_code']=source;z['mocap_pose_valid']=np.isfinite(poses).all(axis=(1,2))
    detections=json.loads((result/'detections.json').read_text())
    calibration=load_recording_camera_calibration(Path(report['recording']))
    table=np.array(load_table_reference()['T_global_from_table']);edges=np.array(report['cube_edges_m'])
    if unchanged_camera:
        # A body-only revision must not perturb existing box motion/contact.
        cube_report=report['mocap_cube_report']
    else:
        for key in list(z):
            if key.startswith(('mocap_cube_contact_','cube_tracking_')) or key in ('mocap_cube_tracking','mocap_cube_tracking_state'):z.pop(key)
        cubes,raw,valid,_,correction,cube_report=reconstruct_cubes(detections,z['mocap_camera'],np.full_like(poses,np.nan),
            calibration.matrix,calibration.distortion,table,edges,boundary_reference=cube_tag_references(),max_hamming=0)
        z['mocap_cube']=seed_legacy_tracks(cubes,valid,z['cube_initial_pose'])
        z['mocap_cube_raw']=raw;z['mocap_cube_valid']=valid;z['mocap_cube_support_correction_m']=correction
    if not unchanged_camera:
        report.pop('contact_replay',None)
        report.pop('object_tracking',None)
        if 'cube_initial_pose' in z and 'mocap_cube_rgb_sources' in z:
            from utils.test_scene.cube_processing import tracking_layer
            additions,tracking_report=tracking_layer(z,detections,calibration,table,edges)
            z.update(additions);report['object_tracking']=tracking_report
    # Pose changes require fresh pixel validation; preserve the old metric too.
    from utils.neon.real2sim.projection import RectifiedView,table_corners,project
    view=RectifiedView(calibration);corners=table_corners(table)
    z['motive_table_error_px_original']=z.get('motive_table_error_px_original',z['mocap_table_error_px']).copy()
    errors=np.full(len(poses),np.nan)
    for i,quad in enumerate(z['table_quad']):
        if np.isfinite(quad).all() and np.isfinite(z['mocap_camera'][i]).all():
            errors[i]=np.linalg.norm(quad-project(corners,z['mocap_camera'][i],view.matrix),axis=1).mean()
    z['mocap_table_error_px']=errors
    support=source==3
    angular=np.degrees(Rotation.from_matrix(heads[support,:3,:3]@original[support,:3,:3].transpose(0,2,1)).magnitude())
    gap=np.sum(z['mocap_raw_marker_valid'],axis=1)==0
    def freeze_count(p):
        dp=np.linalg.norm(np.diff(p[:,:3,3],axis=0),axis=1)
        dr=Rotation.from_matrix(p[1:,:3,:3]@p[:-1,:3,:3].transpose(0,2,1)).magnitude()
        return int(np.sum(np.r_[False,(dp<1e-8)&(dr<1e-7)]&gap))
    summary={'source_codes':{'3':'fully supported original glasses (authoritative for head fitting)',
        '2':'two-marker + measured head-marker motion estimate','1':'one-marker + measured head-marker motion estimate',
        '4':'continuous head-marker motion estimate without usable mount markers','0':'missing'},
        'counts':{str(k):int(np.sum(source==k)) for k in range(5)},
        'head_vs_glass_angle_deg_on_full_tracking':stats(angular),
        'held_Motive_frames_in_raw_gaps_before':freeze_count(original),
        'held_frames_in_raw_gaps_after':freeze_count(poses),
        'raw_missing_counts_preserved':True,'full_supported_glasses_unchanged':bool(np.array_equal(poses[support],original[support])),
        'missing_head_supervision':'Raw head-marker motion bridges observed anchor poses as an estimated prior, not held-glass measurements; never labelled ground truth',
        'continuous_head_prior':bridge_report,
        'scope':'User-designated reference on full tracking; gaps use raw head-marker motion, not fitted-body mounting or recovered marker measurements',
        'gaze_used':False,'native_imu_changed':False,'timestamps_changed':False}
    summary['unchanged_camera_and_cube_replay']=unchanged_camera
    summary['glasses_placement']='Mounted markers plus measured head-marker gap motion only; no face/head-joint or real2sim camera placement'
    relative=np.linalg.inv(heads)@poses
    summary['head_glasses_relative_translation_std_mm']=(relative[:,:3,3].std(axis=0)*1000).tolist()
    summary['head_glasses_relative_rotation_deg']=stats(np.degrees(Rotation.from_matrix(relative[:,:3,:3]).magnitude()))
    report.update(body_mesh=str(body_cache.resolve()),glass_head_reconstruction=summary,mocap_cube_report=cube_report,
        heldout_table_corner_error_px=stats(errors),revision_parent=str(result.resolve()))
    body_report=json.loads((body_cache.parent/'fitting_report.json').read_text())
    report['body_fit_summary']={'marker_error':body_report['marker_error'],'per_marker_error':body_report['per_marker_error'],
        'fit_report':str((body_cache.parent/'fitting_report.json').resolve()),'gender':'neutral','upper_body_only':True,
        'glass_head_supervision':body_report.get('glass_head_supervision'),
        'marker_standoff':body_report.get('marker_standoff'),
        'finger_optimization_active':body_report.get('finger_optimization_active',[False,False]),
        'finger_mapping':body_report.get('finger_mapping'),
        'hand_pose_prior':body_report.get('hand_pose_prior'),
        'hand_reconstruction':body_report.get('hand_reconstruction'),
        'hand_marker_error':body_report.get('hand_marker_error'),
        'source_body_fit_marker_error':body_report.get('source_body_fit_marker_error'),
        'shape_mode':body_report.get('shape_mode'),
        'marker_error_scope':body_report.get('marker_error_scope','In-sample residuals; priorities include tracked-glasses reference and anatomical/eye constraints, not independent body accuracy')}
    report['hand_skeleton_default']='Optional fitted joints and skin fingertips at 45% opacity, enabled initially in observer and annotated simulated camera; real RGB unchanged'
    report['method']='Three-marker glasses reference + continuous raw-head-marker gap estimates; coupled neutral upper-body SMPL-X'
    if body_report.get('hand_reconstruction',{}).get('arm_refinement'):
        report['method']+=' + joint wrist/forearm refinement with explicit track-association estimates'
    output.mkdir(parents=True)
    np.savez_compressed(output/'poses.npz',**z)
    for name in ('detections.json','original_detections.json'):
        if (result/name).exists():shutil.copy2(result/name,output/name)
    write_json(output/'report.json',report)
    return summary
