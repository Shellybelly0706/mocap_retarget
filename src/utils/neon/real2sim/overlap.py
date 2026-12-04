"""Reproducible three-way real/sim overlays and fixed camera-transform evaluation."""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np
from .camera_alignment import fit_fixed_camera_alignment,camera_corner_errors
from .projection import RectifiedView,project,table_corners,sample_polygon_edges,polygon_mask
from .workflow import _summary,_write_json,_visual_pose,_encode_web_video


def _poly(image,points,colour):
    import cv2
    if np.isfinite(points).all():cv2.polylines(image,[np.rint(np.clip(points,-10000,10000)).astype(np.int32)],True,colour,1,cv2.LINE_AA)


def evaluate_camera_options(directory,output=None,*,stride=1):
    import cv2
    from utils.neon.imu import camera_to_imu
    from utils.neon.camera import load_recording_camera_calibration
    from utils.recording.session import load_session
    from utils.recording.head_marker_semantics import associate_head_markers
    from utils.neon.reconstruction_viewer import NeonReconstructionScene
    from utils.paths import BACKGROUND_ASSETS_DIR
    from .rendering import CameraMatchedRenderer
    directory=Path(directory).resolve();output=Path(output).resolve() if output else directory/'camera_alignment'
    if output.exists():raise FileExistsError(f'Use a fresh comparison directory: {output}')
    if (directory/'INCOMPLETE').exists():raise ValueError('Parent real2sim run is incomplete')
    parent=json.loads((directory/'report.json').read_text());fit_initial=json.loads((directory/'camera_calibration.json').read_text())
    source_report=json.loads((Path(parent['result'])/'calibration.json').read_text())
    session=load_session(Path(parent['session']))
    with np.load(directory/'real2sim_poses.npz',allow_pickle=False) as archive:z={key:archive[key].copy() for key in archive.files}
    frames=z['source_video_frames'];stamps=z['timestamp_ns'];times=(stamps-stamps[0])/1e9
    factory=load_recording_camera_calibration(Path(source_report['recording']))
    size=tuple(map(int,z['rectified_size']));view=RectifiedView(factory,size)
    table=np.asarray(json.loads((BACKGROUND_ASSETS_DIR/'test_scene/table_reference.json').read_text())['T_global_from_table'])
    corners=table_corners(table);quads=z['table_observed_quad']
    sensor_rotations=z['world_imu'][:,:3,:3]
    markers=associate_head_markers(session.marker_names,session.markers,sensor_rotations).positions
    imu_from_camera=np.eye(4);imu_from_camera[:3,:3],imu_from_camera[:3,3]=camera_to_imu()
    reliable=[]
    for row,q in enumerate(quads):
        if not np.isfinite(q).all():continue
        visual=_visual_pose(corners,q,view.matrix)
        if visual is not None and (visual[:3,3]-table[:3,3])@table[:3,2]>0:reliable.append(row)
    fit=fit_fixed_camera_alignment(markers,sensor_rotations,np.asarray(fit_initial['marker_offsets_in_imu_m'],float),
        imu_from_camera,corners,quads,reliable,view.matrix,times)
    fitted_sensor,fitted_camera=fit.apply(markers,sensor_rotations,imu_from_camera)
    original=NeonReconstructionScene(Path(parent['result']),session=Path(parent['session']),glasses_mount='legacy')
    hardcoded_sensor=np.tile(np.eye(4),(len(frames),1,1))
    hardcoded_sensor[:,:3,:3]=original.rotations;hardcoded_sensor[:,:3,3]=original.positions
    modes={'hardcoded':hardcoded_sensor@imu_from_camera,'calibrated':z['world_camera'],'real2sim':fitted_camera}
    output.mkdir(parents=True);(output/'INCOMPLETE').write_text('Rendering aligned overlays\n')
    report=fit.to_dict();evaluation={};per_frame={name:camera_corner_errors(camera,corners,quads,reliable,view.matrix) for name,camera in modes.items()}
    rows=np.asarray(reliable)
    for name in modes:
        evaluation[name]={}
        for split,ids in [('training',fit.training_rows),('held_out',fit.evaluation_rows),('initial_window',rows[rows<30])]:
            selected=np.isin(rows,ids)
            evaluation[name][split]=_summary(per_frame[name][selected])
    reference=evaluation['calibrated']['held_out']['median'];candidate=evaluation['real2sim']['held_out']['median']
    improvement=(reference-candidate)/reference if reference else 0.
    # These are explicit conservative deployment checks, not surveyed tolerances.
    physical_ok=report['lever_arm_correction_m']<=.05 and report['rotation_correction_deg']<=10 and not report['at_parameter_bound']
    enough_gain=improvement>=.10
    marker_reference_camera=imu_from_camera.copy();marker_reference_camera[:3,3]-=fit.marker_offsets_imu[0]
    report.update(evaluation=evaluation,pixel_space=f'{size[0]}x{size[1]} rectified pixels; raw overlays use matching distortion',
        held_out_median_improvement_fraction=improvement,conservative_transform_check_passed=physical_ok,
        materially_improves_held_out=enough_gain,recommended_default='real2sim' if physical_ok and enough_gain else 'calibrated',
        recommendation_reason='Real2sim is a fixed fitted candidate; prefer initial calibration unless held-out improvement and modest transform checks both pass.',
        comparison_scene='Identical fixed world table/cube trajectories in all three views; only the camera transform changes',
        native_quaternion_data_modified=False,original_timestamps_modified=False,
        source_real2sim=str(directory),parent_pose_sha256=hashlib.sha256((directory/'real2sim_poses.npz').read_bytes()).hexdigest(),
        parent_mocap_sha256=hashlib.sha256((Path(parent['session'])/'mocap_aligned.csv').read_bytes()).hexdigest(),
        fixed_T_imu_from_camera=imu_from_camera.tolist(),
        T_head_marker_reference_from_camera=marker_reference_camera.tolist(),
        head_marker_reference='HeadTop-centred rigid reference with axes parallel to the reconstructed IMU')
    # Pose files retain unchanged native source IDs; this is a fixed calibration,
    # not a per-frame video-pose replacement.
    np.savez_compressed(output/'camera_alignment.npz',source_video_frames=frames,timestamp_ns=stamps,
        world_imu=fitted_sensor,world_camera=fitted_camera,world_rotation_correction=fit.world_rotation_correction,
        marker_offsets_imu=fit.marker_offsets_imu,training_rows=fit.training_rows,evaluation_rows=fit.evaluation_rows)
    _write_json(output/'report.json',report)
    with (output/'frame_errors.csv').open('w',newline='') as stream:
        w=csv.writer(stream);w.writerow(['aligned_frame','source_video_frame','split',*modes])
        for i,row in enumerate(rows):w.writerow([row,frames[row],'training' if row in fit.training_rows else 'held_out',*[per_frame[name][i] for name in modes]])
    renderer=CameraMatchedRenderer(view.matrix,size)
    cap=cv2.VideoCapture(parent['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[0]))
    fps=cap.get(cv2.CAP_PROP_FPS)
    header=48;movie_size=(size[0]*3,size[1]+header)
    writer=cv2.VideoWriter(str(output/'overlay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps/stride,movie_size)
    if not writer.isOpened():raise ValueError('Could not open overlap movie')
    train_set=set(map(int,fit.training_rows));test_set=set(map(int,fit.evaluation_rows));error_lookup={int(row):i for i,row in enumerate(rows)}
    last=int(frames[0])-1
    try:
        for row,source in enumerate(frames):
            while last<int(source):
                ok,image=cap.read();last+=1
                if not ok:raise ValueError('Source video ended during overlap comparison')
            if row%stride:continue
            real=cv2.resize(image,size);tiles=[]
            for name,cameras in modes.items():
                camera=cameras[row]
                if not np.isfinite(camera).all():tile=real.copy()
                else:
                    rgb,_=renderer.render(camera,z['world_cube'][row],hold=False,segmentation=False)
                    simulated=view.raw_image(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
                    predicted=project(sample_polygon_edges(corners),camera,view.raw_matrix,factory.distortion)
                    roi=polygon_mask(predicted,size).astype(np.uint8)
                    if np.isfinite(quads[row]).all():
                        observed=view.raw_pixels(sample_polygon_edges(quads[row]));roi|=polygon_mask(observed,size).astype(np.uint8)
                    roi=cv2.dilate(roi,np.ones((9,9),np.uint8)).astype(bool)
                    blended=cv2.addWeighted(real,.5,simulated,.5,0)
                    tile=real.copy();tile[roi]=blended[roi]
                    _poly(tile,predicted,(255,0,255))
                    if np.isfinite(quads[row]).all():_poly(tile,view.raw_pixels(sample_polygon_edges(quads[row])),(0,255,255))
                tile=np.pad(tile,((header,0),(0,0),(0,0)),constant_values=20)
                split='FIT' if row in train_set else 'HELD OUT' if row in test_set else 'NO RELIABLE CORNER SCORE'
                error=per_frame[name][error_lookup[row]] if row in error_lookup else np.nan
                cv2.putText(tile,f'{name.upper()} | {split} | corner {error:.1f}px',(10,20),0,.46,(255,255,255),1,cv2.LINE_AA)
                cv2.putText(tile,f'Neon {source} | {times[row]:.3f}s | yellow real / magenta sim',(10,39),0,.4,(255,255,255),1,cv2.LINE_AA)
                tiles.append(tile)
            combined=np.concatenate(tiles,axis=1);writer.write(combined)
            if row in {0,60,158,400,535,600,700,len(frames)-1}:cv2.imwrite(str(output/f'overlay_{row:04d}.jpg'),combined)
            if row%200==0:print(f'Overlap comparison {row+1}/{len(frames)}',flush=True)
    finally:cap.release();writer.release();renderer.close()
    _encode_web_video(output/'overlay.mp4')
    _plot(output,rows,times,per_frame,fit)
    html=f'''<!doctype html><meta charset="utf-8"><title>Three camera transform options</title>
<style>body{{font:16px sans-serif;background:#151b24;color:white;max-width:1600px;margin:25px auto}}video,img{{max-width:100%}}pre{{white-space:pre-wrap}}</style>
<h1>Real/sim overlap: hardcoded, initial calibrated, offline real2sim</h1>
<p>Same source frame, K/D and world scene. Native quaternion input unchanged. 50% blend within the tabletop comparison region; yellow real outline, magenta simulation.</p>
<video controls src="overlay.mp4"></video><img src="errors.png">
<p>Recommended default: {report['recommended_default']}. This includes transform-size and held-out checks; the candidate remains available for comparison.</p>
<pre>{json.dumps(evaluation,indent=2)}</pre><a href="report.json">Transform and evaluation report</a> | <a href="frame_errors.csv">Frame errors</a>'''
    (output/'index.html').write_text(html);(output/'INCOMPLETE').unlink()
    return report


def _plot(output,rows,times,errors,fit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,4))
    for name,values in errors.items():ax.plot(times[rows],values,label=name,linewidth=1)
    ax.set(xlabel='Aligned time (s)',ylabel='Mean table corner error (rectified pixels)');ax.legend();ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(output/'errors.png',dpi=150);plt.close(fig)
