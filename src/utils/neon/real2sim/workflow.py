"""Offline real-to-sim reconstruction, first-person replay and held-out metrics.

Only initial table-tag/outline observations fit calibration. Later table outlines
measure accuracy; they never change a pose. Native IDs and quaternions remain
unaltered; a single frozen world registration is the only rotation calibration.
"""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import numpy as np
from scipy.spatial.transform import Rotation
from .projection import RectifiedView,project,table_corners,match_quad,polygon_mask,mask_iou,sample_polygon_edges
from .observations import observe_table,cube_colour_mask
from .calibration import fit_marker_camera


def _summary(values):
    a=np.asarray(values,float);a=a[np.isfinite(a)]
    return dict(count=int(len(a)),median=float(np.median(a)) if len(a) else None,
                p95=float(np.quantile(a,.95)) if len(a) else None)


def _write_json(path,payload):
    # All array NaNs are represented by null, never non-standard JSON NaN.
    def clean(x):
        if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(tuple,list)):return [clean(v) for v in x]
        if isinstance(x,np.ndarray):return clean(x.tolist())
        if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
        if isinstance(x,np.integer):return int(x)
        return x
    Path(path).write_text(json.dumps(clean(payload),indent=2)+'\n')


def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _draw_poly(image,points,colour,width=1):
    import cv2
    if np.isfinite(points).all():
        cv2.polylines(image,[np.rint(np.clip(points,-10000,10000)).astype(np.int32)],True,colour,width,cv2.LINE_AA)


def _visual_pose(corners,quad,matrix):
    """Independent table-outline PnP diagnostic ONLY, never a playback input."""
    import cv2
    if quad is None:return None
    ok,rv,tv=cv2.solvePnP(corners,quad,matrix,None,flags=cv2.SOLVEPNP_IPPE)
    if not ok:return None
    rv,tv=cv2.solvePnPRefineLM(corners,quad,matrix,None,rv,tv)
    r=cv2.Rodrigues(rv)[0]
    camera=np.eye(4);camera[:3,:3]=r.T;camera[:3,3]=-r.T@tv.ravel()
    error=np.sqrt(np.mean(np.sum((project(corners,camera,matrix)-quad)**2,axis=1)))
    return camera if error<3 else None


def reconstruct_and_compare(result_path,session_path,output_path,*,frame_limit=30,size=(640,480),stride=1,write_video=True):
    import cv2
    from utils.neon.camera import load_recording_camera_calibration
    from utils.neon.imu import camera_to_imu,sample_native_imu
    from utils.neon.imu_calibration import inverse_transform
    from utils.neon.cube_reconstruction import reconstruct_cubes
    from utils.neon.reconstruction_viewer import NeonReconstructionScene
    from utils.recording.session import load_session
    from utils.recording.head_marker_semantics import associate_head_markers
    from utils.recording.test_scene_avatar import match_session_frames
    from utils.paths import BACKGROUND_ASSETS_DIR
    result_path,session_path,output_path=map(lambda p:Path(p).resolve(),(result_path,session_path,output_path))
    if output_path.exists():raise FileExistsError(f'Use a fresh output directory: {output_path}')
    output_path.mkdir(parents=True)
    (output_path/'INCOMPLETE').write_text('Reconstructing and comparing original frames\n')
    old=json.loads((result_path/'calibration.json').read_text())
    recording=Path(old['recording']);video_path=Path(old['video_file'])
    session=load_session(session_path)
    with np.load(result_path/'imu_reconstruction.npz',allow_pickle=False) as archive:
        native={key:archive[key].copy() for key in archive.files}
    frames=match_session_frames(session,old,native['video_timestamp_ns'])
    stamps=native['video_timestamp_ns'][frames];n=len(frames)
    if not 3<=frame_limit<n:raise ValueError('Need calibration and held-out paired frames')
    factory=load_recording_camera_calibration(recording);view=RectifiedView(factory,size)
    detections=json.loads((result_path/'tag_detections.json').read_text())
    registered=native['imu_rotation_global'][frames]
    initial_camera=native['direct_tag_camera_global'][frames].copy()
    initial_camera[frame_limit:]=np.nan
    imu_from_camera=np.eye(4);imu_from_camera[:3,:3],imu_from_camera[:3,3]=camera_to_imu()
    table_path=BACKGROUND_ASSETS_DIR/'test_scene/table_reference.json'
    table=np.asarray(json.loads(table_path.read_text())['T_global_from_table'])
    corners=table_corners(table)
    semantics=associate_head_markers(session.marker_names,session.markers,registered)
    markers=semantics.positions
    from .tracking import CubeImageTracker
    tracker=CubeImageTracker()
    from .hand_contact import image_hand_contact
    image_contacts=np.full((n,4),-1,np.int8)
    from .motion_evidence import ImageObjectMotion
    object_motion=ImageObjectMotion();image_motion=np.full((n,4),np.nan)
    tracked_detections=[];cube_observation_sources=np.zeros((n,4),np.uint8)
    # Build image observations before fitting, with no simulator-derived ROI.
    masks=np.zeros((n,size[1],size[0]),bool);quads=[None]*n;confidence=np.zeros(n)
    tag_pixels=[None]*n;seed=None;last_quad=None
    cap=cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[0]));last=int(frames[0])-1
    for row,source in enumerate(frames):
        while last<int(source):
            ok,image=cap.read();last+=1
            if not ok:raise ValueError(f'Video ended at native frame {last}')
        cube_tags,cube_observation_sources[row]=tracker.update(image,detections[int(source)])
        tracked_detections.append(cube_tags)
        image_contacts[row]=image_hand_contact(image,cube_tags)
        image_motion[row]=object_motion.update(cube_tags,image_contacts[row])
        if cube_tags:seed=view.pixels(np.concatenate([d['corners'] for d in cube_tags])).mean(axis=0)
        observed=observe_table(view.image(image),seed)
        masks[row]=observed.mask;confidence[row]=observed.confidence
        quad=observed.quad
        if quad is not None:
            if last_quad is not None:quad=match_quad(quad,last_quad)
            elif np.isfinite(initial_camera[row]).all():quad=match_quad(quad,project(corners,initial_camera[row],view.matrix))
            else:quad=None
            if quad is not None:last_quad=quad;quads[row]=quad
        # No table-tag access after the explicitly bounded initial window.
        if row<frame_limit:
            table_tags=[d for d in detections[int(source)] if d['id']==4 and d['hamming']==0 and d['margin']>=20]
            if len(table_tags)==1:tag_pixels[row]=view.pixels(table_tags[0]['corners'])
        if row%200==0:print(f'Image observations {row+1}/{n}',flush=True)
    cap.release()
    tag_half=float(old['detection_boundary_width_m'])/2
    tag_local=np.array([[-tag_half,tag_half,0],[tag_half,tag_half,0],[tag_half,-tag_half,0],[-tag_half,-tag_half,0]])
    tag_transform=np.asarray(old['T_global_from_tag'])
    tag_world=tag_local@tag_transform[:3,:3].T+tag_transform[:3,3]
    calibration=fit_marker_camera(markers,('HeadTop','HeadFront','HeadSide'),registered,
        initial_camera@inverse_transform(imu_from_camera),imu_from_camera,corners,quads,tag_world,tag_pixels,view.matrix,frame_limit=frame_limit)
    imu_pose,marker_used=calibration.apply(markers,registered)
    camera_pose=imu_pose@imu_from_camera
    selected_detections=tracked_detections
    cube_pose,cube_raw,cube_valid,cube_errors,corrections,cube_report=reconstruct_cubes(
        selected_detections,camera_pose,np.full_like(camera_pose,np.nan),factory.matrix,factory.distortion,
        table,old['cube_nominal_edge_lengths_m'],boundary_reference=old['cube_calibration']['tags'],max_hamming=1)
    from .cube_initialization import initialize_cubes
    first=cv2.VideoCapture(str(video_path));first.set(cv2.CAP_PROP_POS_FRAMES,int(frames[0]));ok,first_image=first.read();first.release()
    if not ok:raise ValueError('Missing initial RGB frame')
    initial_cubes,rgb_initialization=initialize_cubes(view.image(first_image),masks[0],camera_pose[0],view.matrix,table,cube_pose[0])
    for j in range(4):
        if not cube_valid[0,j] and np.isfinite(initial_cubes[j]).all():
            cube_pose[0,j]=initial_cubes[j];cube_raw[0,j]=initial_cubes[j];cube_valid[0,j]=True
            corrections[0,j]=0.;cube_observation_sources[0,j]=3
    from .object_dynamics import reconstruct_object_dynamics,hand_observations
    cube_pnp=cube_pose.copy()
    cube_pose,motion_states,contact_owners,motion_measurement_used,dynamics_report=reconstruct_object_dynamics(
        cube_pnp,cube_valid,cube_observation_sources,hand_observations(session),(stamps-stamps[0])/1e9,
        table,old['cube_nominal_edge_lengths_m'],image_contact=image_contacts,image_motion=image_motion)
    _write_json(output_path/'object_dynamics.json',dynamics_report)
    cube_held_source=np.maximum.accumulate(np.where(cube_valid,np.arange(n)[:,None],-1),axis=0)
    _write_json(output_path/'cube_image_observations.json',selected_detections)
    # Same detections and cube scales in both paired baselines; only camera placement changes.
    baseline=NeonReconstructionScene(result_path,session=session_path,glasses_mount='legacy',max_mount_correction_m=.12)
    baseline_legacy=np.tile(np.eye(4),(n,1,1));baseline_legacy[:,:3,3]=baseline.positions;baseline_legacy[:,:3,:3]=baseline.rotations
    baseline_legacy=baseline_legacy@imu_from_camera
    baseline_calibrated=np.full_like(baseline_legacy,np.nan)
    try:
        baseline.set_glasses_mount('calibrated')
        baseline_calibrated=np.tile(np.eye(4),(n,1,1));baseline_calibrated[:,:3,3]=baseline.positions;baseline_calibrated[:,:3,:3]=baseline.rotations
        baseline_calibrated=baseline_calibrated@imu_from_camera
    except ValueError:
        pass  # An unavailable comparison never blocks the new reconstruction.
    baseline_report=baseline.residual_mount.to_dict() if baseline.residual_mount is not None else {'error':baseline.mount_calibration_error}
    del baseline
    # Assert raw quaternion-relative motion has not been replaced by image/head motion.
    delta=calibration.correction_world
    np.testing.assert_allclose(imu_pose[np.isfinite(imu_pose).all(axis=(1,2)),:3,:3],(delta@registered)[np.isfinite(imu_pose).all(axis=(1,2))],atol=1e-12)
    semantics.save(output_path/'head_marker_semantics.json',frames,stamps)
    fit_report=calibration.to_dict()
    fit_report.update(calibration_paired_frame_limit=frame_limit,calibration_native_frames=frames[calibration.fit_rows].tolist(),
                      calibration_timestamps_ns=stamps[calibration.fit_rows].tolist(),
                      initial_table_outline_observations=int(sum(q is not None for q in quads[:frame_limit])),
                      initial_table_tag_observations=int(sum(q is not None for q in tag_pixels[:frame_limit])),
                      original_imu_world_registration=native['rotation_global_from_native_imu_world'].tolist(),
                      rotation_global_from_native_imu_world=(delta@native['rotation_global_from_native_imu_world']).tolist(),
                      original_fixed_mount_baseline=baseline_report)
    _write_json(output_path/'camera_calibration.json',fit_report)
    np.savez_compressed(output_path/'real2sim_poses.npz',source_video_frames=frames,timestamp_ns=stamps,
        world_imu=imu_pose,world_camera=camera_pose,world_cube=cube_pose,world_cube_raw=cube_raw,world_cube_pnp=cube_pnp,
        cube_motion_state=motion_states,cube_contact_hand=contact_owners,
        cube_motion_measurement_used=motion_measurement_used,hand_image_contact=image_contacts,cube_image_motion_px=image_motion,
        cube_valid=cube_valid,cube_table_correction_m=corrections,marker_used=marker_used,
        cube_observation_source=cube_observation_sources,cube_held_source=cube_held_source,
        original_registered_imu_rotation=registered,world_registration_correction=delta,
        table_observed_quad=np.array([q if q is not None else np.full((4,2),np.nan) for q in quads]),
        table_observation_confidence=confidence,rectified_camera_matrix=view.matrix,
        native_camera_matrix=factory.matrix,native_distortion=factory.distortion,
        table_observed_mask_packed=np.packbits(masks,axis=-1),rectified_size=np.array(size))
    print(f'Initial image fit: {calibration.initial_pixel_rmse:.2f} -> {calibration.fitted_pixel_rmse:.2f} px; frozen rotation correction {fit_report["world_registration_correction_deg"]:.2f} deg',flush=True)
    from .rendering import CameraMatchedRenderer
    renderer=CameraMatchedRenderer(view.matrix,size)
    cap=cv2.VideoCapture(str(video_path));cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[0]));last=int(frames[0])-1
    writer=None;raw_writer=None;fps=float(cap.get(cv2.CAP_PROP_FPS))
    if write_video:
        writer=cv2.VideoWriter(str(output_path/'comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps/stride,(size[0]*2,size[1]*2))
        raw_writer=cv2.VideoWriter(str(output_path/'comparison_raw.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps/stride,(size[0]*2,size[1]))
        if not writer.isOpened() or not raw_writer.isOpened():raise ValueError('MP4 writer could not open')
    rows=[];preview_candidates=[];raw_preview_rows={0,min(60,n-1),min(535,n-1),n-1}
    modes={'legacy':baseline_legacy,'previous_calibrated':baseline_calibrated,'real2sim':camera_pose}
    try:
        for row in range(n):
            while last<int(frames[row]):
                ok,image=cap.read();last+=1
                if not ok:raise ValueError('Cannot read original source frame')
            if row%stride!=0:continue
            real=view.image(image);observed=masks[row]&view.valid
            metrics=dict(aligned_frame=row,source_video_frame=int(frames[row]),timestamp_ns=int(stamps[row]),
                         held_out=int(row>=frame_limit),table_confidence=float(confidence[row]))
            pair_errors=[];rigid_errors=[]
            for a in range(3):
                for b in range(a+1,3):
                    local=calibration.offsets_imu_to_markers[b]-calibration.offsets_imu_to_markers[a]
                    measured=markers[row,b]-markers[row,a]
                    if np.isfinite(local).all() and np.isfinite(measured).all():
                        predicted=imu_pose[row,:3,:3]@local
                        cosine=np.dot(predicted,measured)/(np.linalg.norm(predicted)*np.linalg.norm(measured))
                        pair_errors.append(float(np.degrees(np.arccos(np.clip(cosine,-1,1)))))
                        rigid_errors.append(abs(np.linalg.norm(local)-np.linalg.norm(measured)))
            metrics['imu_vs_head_marker_direction_deg']=float(np.median(pair_errors)) if pair_errors else np.nan
            metrics['head_marker_pair_length_error_m']=float(np.median(rigid_errors)) if rigid_errors else np.nan
            overlay=real.copy()
            visual=_visual_pose(corners,quads[row],view.matrix)
            metrics['table_outline_pose_valid']=int(visual is not None)
            if quads[row] is not None:_draw_poly(overlay,quads[row],(0,255,255) if visual is not None else (130,130,130),2)
            for mode,poses in modes.items():
                projected=project(corners,poses[row],view.matrix)
                simulated=polygon_mask(projected,size)&view.valid
                metrics[f'{mode}_table_iou']=mask_iou(observed,simulated) if observed.any() and np.isfinite(projected).all() else np.nan
                metrics[f'{mode}_table_corner_px']=float(np.linalg.norm(projected-quads[row],axis=1).mean()) if visual is not None else np.nan
                if mode=='real2sim':_draw_poly(overlay,projected,(255,255,0),2)
            metrics['imu_vs_table_rotation_deg']=np.nan
            metrics['camera_vs_table_position_m']=np.nan
            if visual is not None and np.isfinite(camera_pose[row]).all():
                metrics['imu_vs_table_rotation_deg']=float(np.degrees(Rotation.from_matrix(camera_pose[row,:3,:3].T@visual[:3,:3]).magnitude()))
                metrics['camera_vs_table_position_m']=float(np.linalg.norm(camera_pose[row,:3,3]-visual[:3,3]))
            if not np.isfinite(camera_pose[row]).all():
                rows.append(metrics);continue
            display_cubes=cube_pose[row].copy()
            for j in range(4):
                if not np.isfinite(display_cubes[j]).all() and cube_held_source[row,j]>=0:display_cubes[j]=cube_pose[cube_held_source[row,j],j]
            sim_rgb,sim_cube_masks=renderer.render(camera_pose[row],display_cubes,hold=False)
            sim=cv2.cvtColor(sim_rgb,cv2.COLOR_RGB2BGR);sim[~view.valid]=0
            raw_real=cv2.resize(image,size);raw_sim=view.raw_image(cv2.cvtColor(sim_rgb,cv2.COLOR_RGB2BGR))
            raw_overlay=raw_real.copy()
            _draw_poly(raw_overlay,project(sample_polygon_edges(corners),camera_pose[row],view.raw_matrix,factory.distortion),(255,255,0),2)
            for j in range(4):
                contours,_=cv2.findContours(sim_cube_masks[j].astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    raw_contour=view.raw_pixels(contour.reshape(-1,2).astype(float))
                    _draw_poly(raw_overlay,raw_contour,(255,100,255),1)
            metrics['cube_rest_count']=int(np.sum(motion_states[row]==0))
            metrics['cube_interaction_count']=int(np.sum(motion_states[row]==1))
            metrics['cube_settling_count']=int(np.sum(motion_states[row]==2))
            metrics['cube_localized_count']=int(np.sum(cube_held_source[row]>=0))
            metrics['cube_detected_count']=int(np.sum(cube_valid[row]&(cube_observation_sources[row]==1)))
            metrics['cube_tracked_count']=int(np.sum(cube_valid[row]&(cube_observation_sources[row]==2)))
            metrics['cube_rgb_initialized_count']=int(np.sum(cube_valid[row]&(cube_observation_sources[row]==3)))
            metrics['cube_held_count']=int(np.sum(~cube_valid[row]&(cube_held_source[row]>=0)))
            cv2.putText(raw_overlay,f'4 known cubes | localized {metrics["cube_localized_count"]} | detected {metrics["cube_detected_count"]} tracked {metrics["cube_tracked_count"]} RGB {metrics["cube_rgb_initialized_count"]} held {metrics["cube_held_count"]}',(8,40),0,.42,(255,255,0),1,cv2.LINE_AA)
            for tile,label in [(raw_overlay,'REAL NEON: original distorted pixel grid + SIM outlines'),(raw_sim,'MUJOCO: same lens distortion, same IMU camera pose')]:
                cv2.putText(tile,label,(8,20),0,.4,(255,255,255),1,cv2.LINE_AA)
            raw_combined=np.concatenate([raw_overlay,raw_sim],axis=1)
            if raw_writer is not None:raw_writer.write(raw_combined)
            # Compare RGB pixel differences on the observed tabletop envelope only.
            # This includes lighting/material differences and is explicitly not a pose-only score.
            diff=cv2.absdiff(real,sim);roi=observed&view.valid
            metrics['rgb_mae_table_0_255']=float(diff[roi].mean()) if roi.any() else np.nan
            detection_by_id={d['id']:d for d in selected_detections[row] if d['id'] in range(4) and d['hamming']<=1}
            for j in range(4):
                metrics[f'cube_{j}_colour_iou']=np.nan
                metrics[f'cube_{j}_support_correction_m']=float(corrections[row,j])
                if j not in detection_by_id or not cube_valid[row,j]:continue
                tag_pixels_rect=view.pixels(detection_by_id[j]['corners'])
                colour=cube_colour_mask(real,'red' if j in (0,2) else 'blue',tag_pixels_rect)
                # Simulated colour region excludes the printed top face by using RGB chroma.
                sim_colour=cube_colour_mask(sim,'red' if j in (0,2) else 'blue')&sim_cube_masks[j]
                metrics[f'cube_{j}_colour_observed_pixels']=int(np.count_nonzero(colour&view.valid))
                if np.count_nonzero(colour&view.valid)>=5 and np.count_nonzero(sim_colour&view.valid)>=5:
                    metrics[f'cube_{j}_colour_iou']=mask_iou(colour&view.valid,sim_colour&view.valid)
                cs,_=cv2.findContours(sim_cube_masks[j].astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay,cs,-1,(255,100,255),1)
            heat=cv2.applyColorMap(np.mean(diff,axis=2).astype(np.uint8),cv2.COLORMAP_TURBO)
            heat[~roi]=0
            labels=['RECTIFIED REAL RGB','MUJOCO: SAME NEON CAMERA','OVERLAY: observed yellow / simulated cyan','RGB DIFFERENCE: table ROI (appearance + geometry)']
            tiles=[real,sim,overlay,heat]
            for tile,label in zip(tiles,labels):
                cv2.rectangle(tile,(0,0),(size[0],42),(15,15,15),-1)
                cv2.putText(tile,label,(8,18),cv2.FONT_HERSHEY_SIMPLEX,.40,(255,255,255),1,cv2.LINE_AA)
                cv2.putText(tile,f'source {frames[row]} | {(stamps[row]-stamps[0])/1e9:.2f}s | '+('HELD OUT' if row>=frame_limit else 'INITIAL FIT'),(8,35),cv2.FONT_HERSHEY_SIMPLEX,.38,(255,255,255),1,cv2.LINE_AA)
            combined=np.concatenate([np.concatenate(tiles[:2],axis=1),np.concatenate(tiles[2:],axis=1)],axis=0)
            if writer is not None:writer.write(combined)
            if row in raw_preview_rows:
                cv2.imwrite(str(output_path/f'frame_{row:04d}.jpg'),combined)
                cv2.imwrite(str(output_path/f'raw_overlay_{row:04d}.jpg'),raw_combined)
            rows.append(metrics)
            if row%200==0:print(f'Matched render/metrics {row+1}/{n}',flush=True)
    finally:
        cap.release();renderer.close()
        if writer is not None:writer.release()
        if raw_writer is not None:raw_writer.release()
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with (output_path/'frame_metrics.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=columns);w.writeheader();w.writerows(rows)
    heldout=[r for r in rows if r['held_out']]
    summaries={key:_summary([r.get(key,np.nan) for r in heldout]) for key in columns if key not in ('aligned_frame','source_video_frame','timestamp_ns','held_out')}
    files=[result_path/'imu_reconstruction.npz',result_path/'tag_detections.json',result_path/'calibration.json',session_path/'frame_alignment.csv',session_path/'mocap_aligned.csv',recording/'calibration.bin',recording/'imu ps1.raw',table_path,Path(__file__),Path(__file__).with_name('calibration.py'),Path(__file__).with_name('projection.py'),Path(__file__).with_name('rendering.py'),Path(__file__).with_name('tracking.py'),Path(__file__).with_name('observations.py'),Path(__file__).with_name('cube_initialization.py'),Path(__file__).parent.parent/'cube_reconstruction.py',Path(__file__).with_name('object_dynamics.py'),Path(__file__).with_name('hand_contact.py'),Path(__file__).with_name('motion_evidence.py')]
    if write_video:
        _encode_web_video(output_path/'comparison.mp4')
        _encode_web_video(output_path/'comparison_raw.mp4')
    report=dict(method='Camera-matched real2sim: initial image calibration, raw marker translation, native IMU orientation, actual MuJoCo first-person render',
        result=str(result_path),session=str(session_path),video=str(video_path),frames=n,evaluated_frames=len(rows),stride=stride,
        rectified_resolution=size,metrics_pixel_space='Rectified image at stated resolution; no raw/rectified coordinate mixing',
        distortion_model='Recording calibration.bin: OpenCV 8-coefficient rational; rectification exactly once',
        raw_native_intrinsics=factory.matrix.tolist(),raw_native_distortion=factory.distortion.tolist(),rectified_intrinsics=view.matrix.tolist(),
        calibration=fit_report,held_out_metrics=summaries,cube_reconstruction=cube_report,
        object_dynamics=dynamics_report,
        initial_rgb_cube_estimates=rgb_initialization,
        cube_inventory=[dict(id=j,colour='red' if j in (0,2) else 'blue',edge_m=.05 if j<2 else .07) for j in range(4)],
        cube_observation_coverage={str(j):dict(detected=int(np.sum(cube_valid[:,j]&(cube_observation_sources[:,j]==1))),tracked=int(np.sum(cube_valid[:,j]&(cube_observation_sources[:,j]==2))),rgb_initialized=int(np.sum(cube_valid[:,j]&(cube_observation_sources[:,j]==3))),held=int(np.sum(~cube_valid[:,j]&(cube_held_source[:,j]>=0))),unlocalized=int(np.sum(cube_held_source[:,j]<0))) for j in range(4)},
        table_tag_used_after_initial_calibration=False,
        timestamp_mapping_modified=False,source_recordings_modified=False,
        calibration_time_metrics={label:{key:_summary([r.get(key,np.nan) for r in rows if lo<=r['aligned_frame']<hi]) for key in ['real2sim_table_corner_px','real2sim_table_iou','imu_vs_head_marker_direction_deg','imu_vs_table_rotation_deg']} for label,lo,hi in [('initial_fit',0,frame_limit),('early_heldout',frame_limit,min(n,150)),('late_heldout',max(frame_limit,n-300),n)]},
        calibration_assessment='Initial fit is internal consistency. Held-out table outline validates camera projection without later table-tag updates. A fixed calibration cannot remove time-varying native IMU orientation disagreement.',
        limitations=['Table mask is automatic white-table/green-floor segmentation; inspect previews and confidence; not manually annotated ground truth.',
                    'Nominal table is rectangular; physical side notches and occlusions affect silhouette metrics.',
                    'Cube tag reprojection is a fitting residual, not independent accuracy; colour regions provide an additional appearance-dependent check.',
                    'Unreadable initial cube tags may use explicitly marked RGB silhouette estimates with initial tabletop contact and quarter-turn yaw ambiguity; subsequent missing poses are held, not measured.',
                    'RGB pixel differences include approximate lighting, materials and missing real surroundings.',
                    'Raw quaternions are mandatory. No per-frame visual orientation replacement, IMU acceleration integration or timestamp correction.',
                    'Mocap table corner insets and cross-device clock agreement remain unverified.'],
        sources=[dict(path=str(p),sha256=_sha(p)) for p in files])
    _write_json(output_path/'report.json',report)
    _write_html(output_path,report)
    _plot_metrics(output_path,rows)
    (output_path/'INCOMPLETE').unlink()
    return report


def _plot_metrics(output,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True)
    t=np.array([(r['timestamp_ns']-rows[0]['timestamp_ns'])/1e9 for r in rows])
    for key,label in [('legacy','Legacy'),('previous_calibrated','Previous calibrated'),('real2sim','Image-calibrated raw markers + IMU')]:
        axes[0].plot(t,[r.get(key+'_table_iou',np.nan) for r in rows],label=label,linewidth=1)
        axes[1].plot(t,[r.get(key+'_table_corner_px',np.nan) for r in rows],label=label,linewidth=1)
    axes[0].set_ylabel('Table envelope IoU');axes[0].legend(fontsize=8);axes[0].set_ylim(0,1)
    axes[1].set_ylabel('Table corner error (px)')
    axes[2].plot(t,[r.get('imu_vs_table_rotation_deg',np.nan) for r in rows],color='darkred',linewidth=1)
    axes[2].set_ylabel('IMU vs outline rotation (deg)');axes[2].set_xlabel('Aligned time (s)')
    for ax in axes:ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(output/'alignment_metrics.png',dpi=150);plt.close(fig)


def _write_html(output,report):
    import html
    metrics=report['held_out_metrics']
    records=''.join(f'<tr><td>{html.escape(k)}</td><td>{v["count"]}</td><td>{v["median"]:.3f}</td><td>{v["p95"]:.3f}</td></tr>' for k,v in metrics.items() if v['median'] is not None)
    text=f'''<!doctype html><meta charset="utf-8"><title>Neon real2sim validation</title>
<style>body{{font:16px sans-serif;max-width:1280px;margin:30px auto;background:#151b24;color:#eef}}video,img{{max-width:100%}}td,th{{padding:7px;text-align:left;border-bottom:1px solid #456}}code{{color:#8de}}</style>
<h1>Camera-matched Neon / MuJoCo comparison</h1><p>{report['frames']} aligned frames. Native IMU rotation; one fixed initial calibration. No later table-tag updates.</p>
<video controls src="comparison_raw.mp4"></video><details><summary>Rectified RGB / render / overlay / pixel difference</summary><video controls src="comparison.mp4"></video></details><img src="alignment_metrics.png">
<p>Yellow: RGB-observed table envelope. Cyan: fixed-world table projected through the reconstructed camera. Magenta: rendered cube outlines. Pixel units: {report['rectified_resolution']} rectified image.</p>
<h2>Held-out metrics</h2><table><tr><th>Metric</th><th>Count</th><th>Median</th><th>95th percentile</th></tr>{records}</table>
<p>Initial fit RMSE: {report['calibration']['fitted_reprojection_rmse_px']:.2f}px. This is not held-out accuracy.</p>
<h2>Limits</h2><ul>{''.join('<li>'+html.escape(s)+'</li>' for s in report['limitations'])}</ul>
<p><a href="report.json">Full report and source hashes</a> | <a href="frame_metrics.csv">Per-frame metrics</a></p>'''
    (output/'index.html').write_text(text)


def _encode_web_video(path):
    """Use local FFmpeg for browser-playable H.264 when available."""
    import subprocess
    executable=shutil.which('ffmpeg')
    if not executable:return
    temporary=path.with_name(path.stem+'_h264.mp4')
    subprocess.run([executable,'-v','error','-y','-i',str(path),'-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(temporary)],check=True)
    temporary.replace(path)
