"""Calibrate the worn Neon mount once, then use mocap position and IMU rotation."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

from utils.neon.camera import load_recording_camera_calibration
from utils.neon.head_calibration import calibrate_head_mount
from utils.neon.imu import camera_to_imu, imu_pose_in_cad, sample_native_imu
from utils.neon.imu_calibration import calibrate_initial_imu, inverse_transform
from utils.paths import ASSETS_DIR, BACKGROUND_ASSETS_DIR
from utils.recording.session import load_session
from utils.recording.test_scene_avatar import match_session_frames


def initial_tag_camera_poses(detections, source_frames, matrix, distortion, world_from_tag,
                              *, frame_limit=30, boundary_m=.03):
    """Solve tag 4 ONLY in the initial synchronized window; no later tag reads."""
    import cv2
    frames=np.asarray(source_frames,dtype=int)
    result=np.full((len(frames),4,4),np.nan)
    errors=np.full(len(frames),np.nan)
    h=boundary_m/2
    points=np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]],float)
    for row in range(min(frame_limit,len(frames))):
        found=[d for d in detections[frames[row]] if d['id']==4 and d['hamming']==0 and d['margin']>=20]
        if len(found)!=1:continue
        pixels=np.asarray(found[0]['corners'],float)
        ok,rv,tv=cv2.solvePnP(points,pixels,matrix,distortion,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:continue
        # Refine in the native distorted image using the same manufacturer K/D.
        # IPPE alone can leave >1px residual at the wide-angle image edges.
        rv,tv=cv2.solvePnPRefineLM(points,pixels,matrix,distortion,rv,tv)
        r=cv2.Rodrigues(rv)[0]
        projected=cv2.projectPoints(points,rv,tv,matrix,distortion)[0].reshape(4,2)
        error=float(np.sqrt(np.mean(np.sum((projected-pixels)**2,axis=1))))
        if error>1 or np.any((points@r.T+tv.ravel())[:,2]<=0):continue
        camera_from_tag=np.eye(4)
        camera_from_tag[:3,:3],camera_from_tag[:3,3]=r,tv.ravel()
        result[row]=world_from_tag@inverse_transform(camera_from_tag)
        errors[row]=error
    return result,errors


def source_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reconstruct_head_calibrated(session_path, observations_path, output_path, *, frame_limit=30):
    """Write a fresh native-indexed result; use cached detections, never VO poses.

    The calibration window starts at the timestamp overlap, not at either file's
    start independently. Thus moving while starting the recorders is permitted.
    """
    from utils.neon.cube_reconstruction import reconstruct_cubes
    session_path,observations_path,output_path=map(lambda p:Path(p).resolve(),
                                                 (session_path,observations_path,output_path))
    if output_path.exists():raise FileExistsError(f'Use a fresh output directory: {output_path}')
    session=load_session(session_path)
    old=json.loads((observations_path/'calibration.json').read_text())
    if old['family']!='tagStandard52h13' or old['tag_id']!=4:
        raise ValueError('Expected the fixed table tagStandard52h13 ID 4')
    # Reject stale source caches rather than mixing recordings/calibrations.
    for source in old['sources']:
        if source_hash(source['path'])!=source['sha256']:
            raise ValueError(f'Changed source for cached observations: {source["path"]}')
    with np.load(observations_path/'imu_reconstruction.npz',allow_pickle=False) as z:
        arrays={key:z[key].copy() for key in z.files}
    stamps=arrays['video_timestamp_ns']
    frames=match_session_frames(session,old,stamps)
    if not 3<=frame_limit<=len(frames):raise ValueError('Calibration window must contain at least three paired rows')
    n=len(stamps)
    recording=Path(old['recording'])
    factory=load_recording_camera_calibration(recording)
    detections=json.loads((observations_path/'tag_detections.json').read_text())
    if len(detections)!=n:raise ValueError('Detection cache and native video frame counts disagree')
    sampled=sample_native_imu(recording,stamps)
    imu_from_camera=np.eye(4)
    imu_from_camera[:3,:3],imu_from_camera[:3,3]=camera_to_imu()
    camera_from_imu=inverse_transform(imu_from_camera)
    camera_initial,pixel_errors=initial_tag_camera_poses(
        detections,frames,factory.matrix,factory.distortion,np.asarray(old['T_global_from_tag']),
        frame_limit=frame_limit,boundary_m=old['detection_boundary_width_m'])
    imu_initial=camera_initial@camera_from_imu
    head=np.tile(np.eye(4),(len(frames),1,1))
    head[:,:3,3]=session.bones['Head'][:,4:7]
    head[:,:3,:3]=Rotation.from_quat(session.bones['Head'][:,:4]).as_matrix()
    mount=calibrate_head_mount(head,imu_initial,frames,stamps[frames],frame_limit=frame_limit)
    # Use the same accepted joint observations for native-IMU world alignment.
    accepted=mount.source_video_frames[mount.inliers]
    consistent_camera=camera_initial.copy()
    consistent_camera[~np.isin(frames,accepted)]=np.nan
    imu_calibration=calibrate_initial_imu(
        consistent_camera,sampled.rotations[frames],imu_from_camera,frames,stamps[frames],
        frame_limit=frame_limit)
    world_rotation=imu_calibration.rotation_global_from_native_imu_world
    imu_rotations=world_rotation@sampled.rotations
    world_head=np.full((n,4,4),np.nan);world_head[frames]=head
    world_imu,valid=mount.apply(world_head,imu_rotations)
    world_camera=world_imu@imu_from_camera
    camera_initial_native=np.full((n,4,4),np.nan);camera_initial_native[frames]=camera_initial
    imu_initial_native=np.full((n,4,4),np.nan);imu_initial_native[frames]=imu_initial
    errors=np.full(n,np.nan);errors[frames]=pixel_errors
    rigid_predicted=head[:,:3,:3]@mount.transform_head_from_imu[:3,:3]
    angular_difference=np.full(n,np.nan)
    angular_difference[frames]=np.degrees(Rotation.from_matrix(
        rigid_predicted.transpose(0,2,1)@imu_rotations[frames]).magnitude())
    table_path=BACKGROUND_ASSETS_DIR/'test_scene/table_reference.json'
    table=np.asarray(json.loads(table_path.read_text())['T_global_from_table'])
    cubes,cubes_raw,cube_valid,cube_errors,corrections,cube_report=reconstruct_cubes(
        detections,world_camera,camera_initial_native,factory.matrix,factory.distortion,
        table,old['cube_nominal_edge_lengths_m'],frame_limit=frame_limit,
        boundary_reference=old['cube_calibration']['tags'])
    # Rotate original native samples using the new fixed world registration.
    dtype=np.dtype(ast.literal_eval((recording/'imu.dtype').read_text())).newbyteorder('<')
    native=np.fromfile(recording/'imu ps1.raw',dtype=dtype)
    if not np.array_equal(native['timestamp_ns'],arrays['native_timestamp_ns']):
        raise ValueError('Cached native IMU sample timestamps changed')
    native_quats=np.column_stack([native[f'quaternion_{a}'] for a in 'wxyz'])
    native_valid=arrays['native_orientation_valid']
    native_rotations=np.full((len(native),3,3),np.nan)
    native_rotations[native_valid]=world_rotation@Rotation.from_quat(native_quats[native_valid][:,[1,2,3,0]]).as_matrix()
    native_world_quats=np.full_like(native_quats,np.nan)
    native_world_quats[native_valid]=Rotation.from_matrix(native_rotations[native_valid]).as_quat()[:,[3,0,1,2]]
    arrays.update(
        imu_position_global_m=world_imu[:,:3,3],imu_rotation_global=imu_rotations,position_valid=valid,
        visual_camera_global=camera_initial_native,direct_tag_camera_global=camera_initial_native,
        visual_imu_global=imu_initial_native,camera_pose_source=np.where(valid,4,0).astype(np.uint8),
        tracking_inlier_count=np.zeros(n,dtype=np.int32),tracking_median_reprojection_px=np.full(n,np.nan),
        reprojection_error_px=errors,orientation_residual_degrees=angular_difference,
        orientation_consistent=valid&(angular_difference<=15),
        initial_imu_position_global_m=imu_calibration.initial_imu_position_global_m,
        rotation_global_from_native_imu_world=world_rotation,native_rotation_global=native_rotations,
        native_quaternion_global_wxyz=native_world_quats,cube_pose_global=cubes,cube_pose_global_raw=cubes_raw,
        cube_position_valid=cube_valid,cube_reprojection_error_px=cube_errors,
        cube_penetration_correction_m=corrections,mocap_head_global=world_head,
        camera_global=world_camera)
    report=dict(old)
    report.pop('heldout_table_tag_diagnostics_only',None)
    report.update(imu_calibration.to_dict())
    report.update(
        method='Initial simultaneous table-tag/mocap head mount calibration; mocap position + native Neon IMU orientation thereafter',
        position_source='mocap_head_calibrated',orientation_source='native_neon_imu_only',
        head_attachment_used=True,hardcoded_head_or_nose_offset_used=False,
        head_mount_calibration_file='head_mount_calibration.json',
        head_mount_translation_residual_median_m=mount.to_dict()['translation_residual_median_m'],
        head_mount_rotation_residual_median_deg=mount.to_dict()['rotation_residual_median_deg'],
        calibration_window_reference='first synchronized Neon/Motive rows',
        calibration_paired_frame_limit=frame_limit,
        calibration_window_native_source_frame_range=[int(frames[0]),int(frames[frame_limit-1])],
        calibration_window_timestamp_ns_range=[int(stamps[frames[0]]),int(stamps[frames[frame_limit-1]])],
        table_tag_used_after_initial_calibration=False,
        camera_pose_sources={'0':'missing mocap head','4':'mocap head plus measured fixed head-to-IMU translation'},
        position_frames=int(valid.sum()),position_coverage=float(valid.mean()),
        tag_pose_frames=int(np.isfinite(camera_initial).all(axis=(1,2)).sum()),
        plane_tracked_camera_frames=0,plane_relocalized_camera_frames=0,
        cube_pose_frames={str(i):int(cube_valid[:,i].sum()) for i in range(4)},
        cube_calibration=cube_report,cube_method='Cube tag PnP with native K/D and mocap-position/IMU-orientation camera pose',
        orientation_residual_reference='measured fixed head/IMU relation (diagnostic only; head never supplies IMU rotation)',
        reprojection_median_px=float(np.nanmedian(pixel_errors)),
        visual_imu_orientation_residual_median_deg=None,visual_imu_orientation_residual_p95_deg=None,
        head_imu_orientation_residual_median_deg=float(np.nanmedian(angular_difference)),
        head_imu_orientation_residual_p95_deg=float(np.nanquantile(angular_difference,.95)),
        orientation_disagreement_over_15deg_frames=int(np.sum(angular_difference>15)),
        visual_tracking_image_space='No visual odometry; raw tag PnP uses native K and D exactly once',
        translation_policy='Mocap Head plus measured fixed IMU lever arm; no integrated acceleration or visual-tracker translation',
        limitations=mount.to_dict()['limitations']+['Native IMU heading drift can still change orientation; it is not replaced by mocap.',
                    'Cross-take mount matrices are comparable only if the exported Motive Head frame definitions match.'])
    paths=[recording/'calibration.bin',recording/'imu ps1.raw',recording/'imu.dtype',
           recording/'Neon Scene Camera v1 ps1.time',recording/'info.json',
           session_path/'frame_alignment.csv',session_path/'mocap_aligned.csv',
           observations_path/'tag_detections.json',observations_path/'calibration.json',
           table_path,ASSETS_DIR/'neon/imu_reference.json',ASSETS_DIR/'neon/geometry.json']
    report['sources']=[{'path':str(p.resolve()),'sha256':source_hash(p)} for p in paths]
    geometry=json.loads((ASSETS_DIR/'neon/geometry.json').read_text())['camera_reference']
    p_g_i,r_g_i=imu_pose_in_cad(geometry['position_cad_m'],geometry['rotation_cad_from_opencv'])
    cad_from_imu=np.eye(4);cad_from_imu[:3,:3]=r_g_i;cad_from_imu[:3,3]=p_g_i
    mount_report=mount.to_dict()
    mount_report['T_head_from_glasses_cad']=(mount.transform_head_from_imu@inverse_transform(cad_from_imu)).tolist()
    mount_report['provenance']=report['sources']
    output_path.mkdir(parents=True)
    (output_path/'INCOMPLETE').write_text('Writing calibrated head/IMU result\n')
    np.savez_compressed(output_path/'imu_reconstruction.npz',**arrays)
    imu_calibration.save(output_path/'imu_calibration.json')
    (output_path/'head_mount_calibration.json').write_text(json.dumps(mount_report,indent=2)+'\n')
    (output_path/'calibration.json').write_text(json.dumps(report,indent=2)+'\n')
    shutil.copyfile(observations_path/'tag_detections.json',output_path/'tag_detections.json')
    _write_csv_exports(output_path,arrays)
    (output_path/'INCOMPLETE').unlink()
    return report


def _write_csv_exports(output, data):
    """Export native IDs/timestamps; NaNs remain missing outside mocap coverage."""
    rotations=data['imu_rotation_global']
    quats=Rotation.from_matrix(rotations).as_quat()[:,[3,0,1,2]]
    with (output/'imu_world_video.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['video_source_frame','timestamp_ns','position_valid','position_source','x_m','y_m','z_m','qw','qx','qy','qz'])
        for i,stamp in enumerate(data['video_timestamp_ns']):
            w.writerow([i,int(stamp),int(data['position_valid'][i]),int(data['camera_pose_source'][i]),
                        *data['imu_position_global_m'][i],*quats[i]])
    with (output/'imu_world_native.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['native_source_index','timestamp_ns','orientation_valid','qw','qx','qy','qz'])
        for i,stamp in enumerate(data['native_timestamp_ns']):
            w.writerow([i,int(stamp),int(data['native_orientation_valid'][i]),*data['native_quaternion_global_wxyz'][i]])
    with (output/'cube_world_video.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['video_source_frame','timestamp_ns','cube_tag_id','pose_valid','camera_pose_source',
                                  'x_m','y_m','z_m','qw','qx','qy','qz','raw_x_m','raw_y_m','raw_z_m','support_correction_m','reprojection_error_px'])
        for i,stamp in enumerate(data['video_timestamp_ns']):
            for tag in range(4):
                pose=data['cube_pose_global'][i,tag];valid=data['cube_position_valid'][i,tag]
                q=Rotation.from_matrix(pose[:3,:3]).as_quat()[[3,0,1,2]] if valid else [float('nan')]*4
                w.writerow([i,int(stamp),tag,int(valid),int(data['camera_pose_source'][i]),*pose[:3,3],*q,
                            *data['cube_pose_global_raw'][i,tag,:3,3],data['cube_penetration_correction_m'][i,tag],
                            data['cube_reprojection_error_px'][i,tag]])
