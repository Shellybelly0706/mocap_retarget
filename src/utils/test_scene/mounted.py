"""Paired test reconstruction using the predefined three-marker Neon mount."""
import csv
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from utils.paths import ASSETS_DIR
from utils.neon.marker_pose import finalize_mounted_motion, mount_reference, reconstruct_marker_poses
from utils.neon.camera import load_recording_camera_calibration
from utils.neon.imu import camera_to_imu, sample_native_imu
from utils.neon.apriltag import AprilTag52Detector
from utils.neon.cube_reconstruction import reconstruct_cubes
from utils.neon.real2sim.projection import RectifiedView, table_corners, project, match_quad
from utils.neon.real2sim.observations import observe_table
from utils.optitrack.csv import load_csv_export
from utils.synchronization.preprocessing import file_sha256
from utils.test_scene.geometry import cube_tag_references
from utils.test_scene.pipeline import stats, write_json


def _table_outline_error(quads, corners, camera, view):
    errors = np.full(len(camera), np.nan)
    rows = np.flatnonzero(np.isfinite(quads).all(axis=(1, 2)) & np.isfinite(camera).all(axis=(1, 2)))
    for row in rows:
        prediction = project(corners, camera[row], view.matrix)
        if np.isfinite(prediction).all():
            errors[row] = np.linalg.norm(match_quad(quads[row], prediction) - prediction, axis=1).mean()
    return errors


def run_mounted(recording, session, output, *, body_mesh=None, target_layout=None, render=True,
                cube_tracking=True, sensor_fusion=False, kalman_fusion=False):
    recording, session, output = [Path(p).resolve() for p in (recording,session,output)]
    if output.exists():
        raise FileExistsError(output)
    if cube_tracking and target_layout is None:
        raise ValueError('Image cube tracking requires --target-layout; explicit legacy cube processing is available separately')
    if render:
        from utils.test_scene.pipeline import ffmpeg_binary
        ffmpeg_binary()
    alignment = json.loads((session/'alignment.json').read_text())
    if (session/'INCOMPLETE').exists():
        raise ValueError('Incomplete global-time preprocessing')
    video = recording/'Neon Scene Camera v1 ps1.mp4'
    if Path(alignment['sources']['neon_video']['path']).resolve() != video:
        raise ValueError('Aligned session belongs to another Neon recording')
    for source in alignment['sources'].values():
        if file_sha256(Path(source['path'])) != source['sha256']:
            raise ValueError('Preprocessing input changed')
    mapping = list(csv.DictReader((session/'frame_alignment.csv').open()))
    frames = np.array([int(r['neon_source_frame']) for r in mapping])
    stamps = np.array([int(r['timestamp_ns']) for r in mapping])
    if body_mesh is not None:
        with np.load(body_mesh) as cached_body:
            if not np.array_equal(cached_body['timestamp_ns'],stamps) or not np.array_equal(cached_body['source_video_frames'],frames):
                raise ValueError('Body cache does not match the authoritative source timeline')
    native_stamps = np.fromfile(video.with_suffix('.time'),dtype='<i8')
    if not np.array_equal(native_stamps[frames],stamps):
        raise ValueError('Authoritative timestamp mapping differs from native source')
    motion = load_csv_export(session/'mocap_aligned.csv')
    def neon_points(group):
        names, points = motion.point_groups[group]
        ids = [i for i,n in enumerate(names) if n.startswith('RigidBody_Neon:')]
        return points[:,ids], [names[i] for i in ids]
    observed, names = neon_points('Marker')
    measured, measured_report = reconstruct_marker_poses(observed,names)
    solved, solved_names = neon_points('Rigid Body Marker')
    mounted, mount_report = reconstruct_marker_poses(solved,solved_names,point_group='Rigid Body Marker')
    if measured_report['marker_mapping'] != mount_report['marker_mapping']:
        raise ValueError('Measured and Motive-reconstructed marker identity mappings disagree')
    raw_names, raw_points = motion.point_groups['Marker']
    final_motion, gap_report = finalize_mounted_motion(
        mounted, observed, raw_names, raw_points, stamps, mount_report['marker_mapping'],
        measured_valid=measured['mocap_pose_valid'])
    mounted.update(final_motion)
    camera = mounted['mocap_camera']
    valid = mounted['mocap_pose_valid']
    n = len(frames)
    sampled = sample_native_imu(recording,stamps)
    ic = np.eye(4);ic[:3,:3],ic[:3,3] = camera_to_imu()
    wi = camera @ np.linalg.inv(ic)
    initial = np.flatnonzero(mounted['mocap_pose_source_code'][:30] == 3)
    if len(initial) < 3:
        raise ValueError('Insufficient initial mounted poses for a labelled native-IMU baseline')
    registration = Rotation.from_matrix(wi[initial,:3,:3] @ sampled.rotations[initial].transpose(0,2,1)).mean().as_matrix()
    imu_camera = np.full_like(camera,np.nan)
    imu_camera[valid] = np.eye(4)
    imu_camera[valid,:3,:3] = registration @ sampled.rotations[valid] @ ic[:3,:3]
    imu_camera[valid,:3,3] = camera[valid,:3,3]
    differences = np.full(n,np.nan)
    differences[valid] = np.degrees(Rotation.from_matrix(camera[valid,:3,:3] @ imu_camera[valid,:3,:3].transpose(0,2,1)).magnitude())
    print('Mounted camera finalized after raw marker geometry checks; cube processing cannot change it',flush=True)
    factory = load_recording_camera_calibration(recording);view = RectifiedView(factory)
    table_path = ASSETS_DIR/'background/test_scene/table_reference.json'
    table = np.array(json.loads(table_path.read_text())['T_global_from_table'])
    corners = table_corners(table)
    output.mkdir(parents=True);(output/'INCOMPLETE').write_text('Mounted reconstruction in progress\n')
    observations=[];quads=np.full((n,4,2),np.nan);errors=np.full(n,np.nan)
    cap=cv2.VideoCapture(str(video));cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[0]));last=int(frames[0])-1
    try:
        with AprilTag52Detector() as detector:
            for i,source in enumerate(frames):
                while last<source:
                    ok,image=cap.read();last+=1
                    if not ok:raise ValueError('Video ended before its native timestamp sequence')
                found=detector.detect(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY));observations.append(found)
                tags=[d for d in found if d['id']<4]
                seed=view.pixels(np.concatenate([t['corners'] for t in tags])).mean(axis=0) if tags else None
                outline=observe_table(view.image(image),seed)
                if outline.quad is not None and valid[i]:
                    predicted=project(corners,camera[i],view.matrix)
                    if np.isfinite(predicted).all():
                        quads[i]=match_quad(outline.quad,predicted)
                        errors[i]=np.linalg.norm(quads[i]-predicted,axis=1).mean()
                if i%100==0:print('Mounted reconstruction',i,n,flush=True)
    finally:cap.release()
    refs=cube_tag_references();edges=np.array([r['cube_edge_m'] for r in refs]);prints=np.array([r['printed_pattern_width_m'] for r in refs])
    cube,raw,cube_valid,cube_errors,correction,cube_report=reconstruct_cubes(observations,camera,np.full_like(camera,np.nan),factory.matrix,factory.distortion,table,edges,boundary_reference=refs,max_hamming=1)
    imu_cube,imu_raw,imu_valid,_,imu_correction,_=reconstruct_cubes(observations,imu_camera,np.full_like(camera,np.nan),factory.matrix,factory.distortion,table,edges,boundary_reference=refs,max_hamming=1)
    body_ids=[i for i,name in enumerate(raw_names) if name.startswith('Skeleton_Wen:') or name.startswith('RigidBody_Neon:')]
    empty_cube=np.full_like(cube,np.nan)
    mounted.pop('mocap_raw_markers')
    mounted['mocap_reconstructed_marker_valid'] = mounted.pop('mocap_marker_valid')
    arrays=dict(source_video_frames=frames,timestamp_ns=stamps,
        world_camera=imu_camera,world_cube=imu_cube,world_cube_raw=imu_raw,cube_valid=imu_valid,
        cube_held=~imu_valid,cube_support_correction_m=imu_correction,
        position_source=valid.astype(np.uint8),table_quad=quads,table_error_px=np.full(n,np.nan),
        raw_markers=raw_points[:,body_ids],imu_native=sampled.rotations,
        visual_camera=np.full_like(camera,np.nan),visual_cube=empty_cube,
        visual_cube_valid=np.zeros_like(cube_valid),visual_cube_support_correction_m=np.full_like(correction,np.nan),
        visual_source=np.zeros(n,np.uint8),visual_table_error_px=np.full(n,np.nan),visual_outline_anchor=np.zeros(n,bool),
        **mounted,mocap_cube=cube,mocap_cube_raw=raw,mocap_cube_valid=cube_valid,
        mocap_cube_support_correction_m=correction,mocap_table_error_px=errors,
        mocap_camera_measured=measured['mocap_camera'],mocap_glasses_measured=measured['mocap_glasses'],
        mocap_measured_pose_valid=measured['mocap_pose_valid'],
        mocap_measured_marker_fit_residual_m=measured['mocap_marker_fit_residual_m'],
        mocap_raw_markers=observed,mocap_raw_marker_valid=measured['mocap_marker_valid'],
        imu_mocap_angle_deg=differences)
    arrays['raw_marker_names']=np.array([raw_names[i] for i in body_ids])
    sensor_report = None
    if sensor_fusion:
        from utils.neon.imu import sample_camera_gyro_steps
        from utils.neon.sensor_fusion import SOURCES, TRUST, fuse_camera_poses, head_camera_poses

        mount_valid = mounted['mocap_pose_source_code'] == 3
        head_camera, head_initial = head_camera_poses(camera, mount_valid, raw_names, raw_points)
        gyro_steps = sample_camera_gyro_steps(recording, stamps)
        fused_camera, fused_rotation, rotation_weights, position_weights = fuse_camera_poses(
            camera, mount_valid, head_camera, gyro_steps)
        _, _, cad_camera = mount_reference()
        fused_error = _table_outline_error(quads, corners, fused_camera, view)
        arrays.update(sensor_fused_camera=fused_camera, sensor_fused_glasses=fused_camera @ np.linalg.inv(cad_camera),
            sensor_fused_rotation=fused_rotation, sensor_fused_rotation_weights=rotation_weights,
            sensor_fused_position_weights=position_weights, sensor_fused_table_error_px=fused_error)
        sensor_report = dict(method='Causal weighted rotation mean with an absolute mount observation and two relative motion predictions',
            sources=list(SOURCES), relative_trust=TRUST.tolist(), head_registration_rows=head_initial.tolist(),
            orientation='Use the native gyro in fixed camera axes and observed rigid head-marker motion from the previous estimate',
            position='Geometry-validated mount position and camera displacement from the head markers',
            scope='Estimated camera diagnostic. The standard scene and cube processing use the original mounted camera.',
            heldout_table_corner_error_px=stats(fused_error),
            full_pose_frames=int(np.isfinite(fused_camera).all(axis=(1,2)).sum()),
            all_sources_orientation_frames=int((rotation_weights > 0).all(axis=1).sum()),
            head_and_imu_only_orientation_frames=int(((rotation_weights[:,0] == 0) & (rotation_weights[:,1:] > 0).all(axis=1)).sum()))
    kalman_report = None
    if kalman_fusion:
        from utils.neon.attitude_filter import AttitudeNoise, filter_mounted_attitude
        from utils.neon.imu import sample_camera_gyro_steps

        noise = AttitudeNoise()
        gyro_steps = sample_camera_gyro_steps(recording, stamps)
        directly_tracked = mounted['mocap_pose_source_code'] == 3
        filtered, attitude, bias, gain = filter_mounted_attitude(camera, directly_tracked, gyro_steps, stamps, noise)
        _, _, cad_camera = mount_reference()
        kalman_error = _table_outline_error(quads, corners, filtered, view)
        arrays.update(kalman_camera=filtered, kalman_glasses=filtered @ np.linalg.inv(cad_camera),
            kalman_rotation=attitude, kalman_gyro_bias_deg_s=bias, kalman_attitude_gain=gain,
            kalman_table_error_px=kalman_error)
        kalman_report = dict(method='Multiplicative error-state Kalman attitude filter',
            measurement='Existing mounted camera orientation, including its original offline head-marker gap estimates',
            prediction='Native Neon gyro increments in camera axes with estimated gyro bias',
            position='Existing mounted camera translation', noise_assumptions=asdict(noise),
            heldout_table_corner_error_px=stats(kalman_error))
    layout_report=None
    if target_layout is not None:
        from utils.test_scene.cube_layout import known_layout_replay
        layout_arrays,layout_report=known_layout_replay(arrays,observations,factory,table,target_layout)
        arrays.update(layout_arrays)
    object_report=None
    fusion_report=None
    decoded=observations
    if cube_tracking:
        # Fresh video observations flow through the normal processing stages.
        # No previous scene/pose cache is used to produce this result.
        from utils.test_scene.rgb_tag_tracking import fuse_tag_observations
        from utils.test_scene.cube_layout import seed_legacy_tracks
        from utils.test_scene.cube_processing import tracking_layer
        print('Fusing fresh tag/RGB observations',flush=True)
        observations,sources,scores=fuse_tag_observations(video,frames,decoded)
        fused,fused_raw,fused_valid,_,fused_correction,fused_report=reconstruct_cubes(
            observations,camera,np.full_like(camera,np.nan),factory.matrix,factory.distortion,
            table,edges,boundary_reference=refs,max_hamming=0)
        arrays.update(mocap_cube_decoded=arrays['mocap_cube'].copy(),
            mocap_cube_decoded_raw=arrays['mocap_cube_raw'].copy(),
            mocap_cube_decoded_valid=arrays['mocap_cube_valid'].copy(),
            mocap_cube=seed_legacy_tracks(fused,fused_valid,arrays['cube_initial_pose']),
            mocap_cube_raw=fused_raw,mocap_cube_valid=fused_valid,
            mocap_cube_support_correction_m=fused_correction,
            mocap_cube_rgb_sources=sources,mocap_cube_rgb_scores=scores)
        for key in ('mocap_cube_layout','cube_layout_state','cube_layout_slot'):
            arrays.pop(key,None)
        print('Estimating cube motion from image evidence with fixed mocap camera',flush=True)
        additions,object_report=tracking_layer(arrays,observations,factory,table,edges)
        arrays.update(additions)
        fusion_report=dict(method='Fresh decodes + bidirectional RGB patch tracking before cube PnP',
            camera_pose='mocap',camera_changed=False,timestamps_changed=False,
            counts={str(k):np.sum(sources==k,axis=0).tolist() for k in range(3)})
        cube_report=fused_report
    # Dict expansion above keeps the reconstructed marker residual distinct
    # from raw measured positions and their original missing masks.
    np.savez_compressed(output/'poses.npz',**arrays)
    metric=stats(errors)
    report=dict(method='Motive three-marker left mount + fixed CAD camera reference',
        recording=str(recording),video=str(video),session=str(session),frames=n,
        available_camera_modes=['mocap','imu'],default_camera_pose='mocap',
        calibration={'initial_calibration_source_frame_limit':30,'rotation_global_from_native_imu_world':registration.tolist(),
                     'mount_registration_rows':initial.tolist(),
                     'source':'Fixed initial geometry-validated mounted-mocap registration; native quaternion baseline only'},
        mounted_glasses=mount_report,measured_marker_diagnostic=measured_report,glass_head_reconstruction=gap_report,
        body_mesh=str(Path(body_mesh).resolve()) if body_mesh else None,
        target_layout=str(Path(target_layout).resolve()) if target_layout else None,
        cube_layout_prior=layout_report,
        marker_names=[raw_names[i] for i in body_ids],cube_edges_m=edges,cube_printed_widths_m=prints,
        cube_report=cube_report,heldout_table_corner_error_px=metric,
        table_metric_scope='RGB table-outline comparison; table pose remains the December 4 baseline and was not fitted to these camera poses',
        validation_status='INSUFFICIENT_VALIDATION' if metric['count']==0 else 'FAILED' if metric['median']>5 else 'PROVISIONAL',
        imu_vs_mocap_angle_deg=stats(differences[30:]),
        source_hashes={str(p):file_sha256(p) for p in [video,video.with_suffix('.time'),recording/'calibration.bin',session/'frame_alignment.csv',session/'mocap_aligned.csv',ASSETS_DIR/'neon/marker_mount.json',ASSETS_DIR/'neon/geometry.json',table_path]},
        limitations=['Motive rigid-body poses are reconstructed; raw marker gaps remain separately reported.',
          'Mount fit residual is not independent camera accuracy. CAD lens opening and worn placement are nominal.',
          'IMU is an explicitly separate fixed-registration baseline, never replaced by mocap rotation.',
          'No motion lag is fitted; capture-computer clock agreement is not independently verified.',
          'Body fitting and supported/held cubes are estimates; unobserved fingers and legs are not reconstructed.'])
    report['rendering_projection']=dict(version=2,method='Actual MuJoCo raster K and pixel centres -> unchanged native rational8 lens model',camera_pose_changed=False,native_intrinsics_changed=False)
    report['processing_pipeline']=dict(
        version=3,from_raw_recording=True,
        stages=['global_timestamp_alignment','mounted_marker_geometry_check_and_raw_head_gap_estimation',
                'fresh_apriltag_detection']+(['declared_initial_layout'] if target_layout is not None else [])
                +(['tag_rgb_fusion','cube_pnp','image_evidence_cube_tracking'] if cube_tracking else ['cube_pnp'])
                +['validation','export'],
        cached_scene_input=False,cached_body_display_only=body_mesh is not None,
        contact_mask_used=False,cube_tracking_enabled=bool(cube_tracking))
    if sensor_report is not None:
        report['sensor_fusion'] = sensor_report
        report['processing_pipeline']['stages'].insert(2, 'glasses_head_imu_sensor_fusion_diagnostic')
    if kalman_report is not None:
        report['kalman_fusion'] = kalman_report
        report['processing_pipeline']['stages'].insert(2, 'mounted_camera_neon_gyro_kalman_diagnostic')
    if object_report is not None:
        report['object_tracking']=object_report
        report['rgb_fusion']=fusion_report
        report['mocap_cube_report']=cube_report
        write_json(output/'original_detections.json',decoded)
    if body_mesh is not None:
        fit_report=Path(body_mesh).parent/'fitting_report.json'
        if fit_report.is_file():
            body=json.loads(fit_report.read_text())
            report['body_fit_summary']={key:body.get(key) for key in
                ('marker_error','per_marker_error','finger_mapping','finger_optimization_active','hand_reconstruction')}
    write_json(output/'detections.json',observations);write_json(output/'report.json',report)
    if render:
        from utils.test_scene.pipeline import render_comparison
        render_comparison(output,mocap_mode=True)
    (output/'INCOMPLETE').unlink()
    return report
