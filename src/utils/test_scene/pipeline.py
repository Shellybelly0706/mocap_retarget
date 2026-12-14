"""Standalone initial-AprilTag registration experiment, with native IMU rotation."""
from pathlib import Path
import csv,json,hashlib,subprocess,shutil,sys
import numpy as np
import cv2
from scipy.spatial.transform import Rotation,Slerp
from scipy.optimize import least_squares
from utils.paths import REPOSITORY_ROOT as ROOT
from utils.neon.camera import load_recording_camera_calibration
from utils.neon.imu import camera_to_imu,sample_native_imu
from utils.neon.imu_calibration import calibrate_initial_imu,inverse_transform
from utils.neon.apriltag import AprilTag52Detector
from utils.neon.cube_reconstruction import reconstruct_cubes
from utils.neon.real2sim.projection import RectifiedView,project,table_corners,match_quad,sample_polygon_edges
from utils.neon.real2sim.observations import observe_table
from utils.neon.real2sim.cube_initialization import initialize_cubes
from utils.neon.real2sim.rendering import CameraMatchedRenderer


def write_json(path,value):
    def clean(x):
        if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(tuple,list,np.ndarray)):return [clean(v) for v in x]
        if isinstance(x,(np.integer,)):return int(x)
        if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
        return x
    Path(path).write_text(json.dumps(clean(value),indent=2)+'\n')


def stats(values):
    x=np.asarray(values);x=x[np.isfinite(x)]
    return dict(count=len(x),median=float(np.median(x)),p95=float(np.quantile(x,.95))) if len(x) else dict(count=0)


def tag_camera(detections,k,d,world_tag):
    """Both planar candidates, refined in distorted pixels; reject below-plane poses."""
    h=.015;xyz=np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]])
    proposals=[]
    for tag in detections:
        if tag['id']!=4 or tag['hamming']!=0 or tag['margin']<20:continue
        xy=np.array(tag['corners']);ok,rvs,tvs,_=cv2.solvePnPGeneric(xyz,xy,k,d,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:continue
        for rv,tv in zip(rvs,tvs):
            rv,tv=cv2.solvePnPRefineLM(xyz,xy,k,d,rv,tv)
            ct=np.eye(4);ct[:3,:3]=cv2.Rodrigues(rv)[0];ct[:3,3]=tv.ravel()
            if np.any((xyz@ct[:3,:3].T+ct[:3,3])[:,2]<=0):continue
            wc=world_tag@inverse_transform(ct)
            if (wc[:3,3]-world_tag[:3,3])@(-world_tag[:3,2])<.15:continue
            err=np.linalg.norm(cv2.projectPoints(xyz,rv,tv,k,d)[0].reshape(-1,2)-xy,axis=1).mean()
            if err<1.:proposals.append((err,wc))
    return min(proposals,key=lambda x:x[0])[1] if proposals else np.full((4,4),np.nan)


def fixed_rotation_translation(world_points,pixels,matrix,rotation):
    """Solve camera centre from perspective rays with fixed, supplied rotation."""
    rays=np.c_[pixels,np.ones(len(pixels))]@np.linalg.inv(matrix).T
    rows=[];rhs=[]
    for point,(x,y,_) in zip(world_points,rays):
        b=np.array([[1.,0,-x],[0,1.,-y]])@rotation.T
        rows.extend(b);rhs.extend(b@point)
    center=np.linalg.lstsq(rows,rhs,rcond=None)[0]
    pose=np.eye(4);pose[:3,:3]=rotation;pose[:3,3]=center
    if np.any((world_points-center)@rotation[:,2]<=0):return None
    return pose


def run(recording,output,session=None,calibration_frames=30):
    recording=Path(recording).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True);(output/'INCOMPLETE').write_text('Processing\n')
    factory=load_recording_camera_calibration(recording);view=RectifiedView(factory)
    video=recording/'Neon Scene Camera v1 ps1.mp4';stamps=np.fromfile(video.with_suffix('.time'),dtype='<i8')
    frames=np.arange(len(stamps));markers=None;marker_names=[]
    inputs=[video,video.with_suffix('.time'),recording/'calibration.bin',recording/'imu ps1.raw']
    if session:
        session=Path(session).resolve()
        report=json.loads((session/'alignment.json').read_text())
        if Path(report['sources']['neon_video']['path']).resolve()!=video:raise ValueError('Wrong globally aligned take')
        for entry in report['sources'].values():
            if hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Preprocessing input hash changed')
        mapping=list(csv.DictReader((session/'frame_alignment.csv').open()))
        frames=np.array([int(r['neon_source_frame']) for r in mapping]);paired=np.array([int(r['timestamp_ns']) for r in mapping])
        if not np.array_equal(stamps[frames],paired):raise ValueError('Global frame mapping mismatch')
        from utils.optitrack.csv import load_csv_export
        motion=load_csv_export(session/'mocap_aligned.csv');names,points=motion.point_groups['Bone Marker']
        ids=[i for i,name in enumerate(names) if name.split(':')[-1] in ('HeadTop','HeadFront','HeadSide')]
        if len(ids)!=3:raise ValueError('Need three original head tracks')
        markers=points[:,ids];marker_names=[names[i] for i in ids]
        inputs.extend([session/'alignment.json',session/'frame_alignment.csv',session/'mocap_aligned.csv'])
    stamps=stamps[frames];n=len(frames);times=(stamps-stamps[0])/1e9
    sampled=sample_native_imu(recording,stamps)
    table_path=ROOT/'assets/background/test_scene/table_reference.json';table=np.array(json.loads(table_path.read_text())['T_global_from_table']);corners=table_corners(table)
    tt=np.eye(4);tt[:3,:3]=np.diag([1.,-1.,-1.]);tt[:3,3]=[-.025,.025,.00003];world_tag=table@tt
    ic=np.eye(4);ic[:3,:3],ic[:3,3]=camera_to_imu()
    tag_poses=np.full((n,4,4),np.nan);quads=np.full((n,4,2),np.nan);observations=[];masks=[];first=None;previous=None;seed=None
    cap=cv2.VideoCapture(str(video));cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[0]));last=int(frames[0])-1
    with AprilTag52Detector() as detector:
        for i,source in enumerate(frames):
            while last<source:
                ok,im=cap.read();last+=1
                if not ok:raise ValueError('Video ended early')
            if i==0:first=view.image(im)
            found=detector.detect(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY));observations.append(found)
            # Later tag 4 detections are stored for RGB annotations only.
            if i<calibration_frames:tag_poses[i]=tag_camera(found,factory.matrix,factory.distortion,world_tag)
            tags=[d for d in found if d['id']<4]
            if tags:seed=view.pixels(np.concatenate([t['corners'] for t in tags])).mean(axis=0)
            obs=observe_table(view.image(im),seed);masks.append(obs.mask)
            if obs.quad is not None:
                anchor=previous
                if anchor is None and np.isfinite(tag_poses[i]).all():anchor=project(corners,tag_poses[i],view.matrix)
                if anchor is not None and np.isfinite(anchor).all():
                    previous=match_quad(obs.quad,anchor);quads[i]=previous
            if i%200==0:print(recording.name,'detect',i,n,flush=True)
    cap.release();write_json(output/'detections.json',observations)
    calibration=calibrate_initial_imu(tag_poses,sampled.rotations,ic,frames,stamps,frame_limit=calibration_frames);calibration.save(output/'imu_calibration.json')
    imu_r=calibration.rotation_global_from_native_imu_world@sampled.rotations
    camera_r=imu_r@ic[:3,:3];camera=np.full((n,4,4),np.nan);position_source=np.zeros(n,np.uint8);offsets=None
    if markers is not None:
        eligible=np.flatnonzero(np.isfinite(tag_poses).all(axis=(1,2)));eligible=eligible[calibration.inliers]
        initial_imu=tag_poses[eligible]@inverse_transform(ic);offsets=np.full((3,3),np.nan)
        for j in range(3):
            good=np.isfinite(markers[eligible,j]).all(axis=1)
            if good.sum()>=3:offsets[j]=np.median(np.einsum('nji,nj->ni',imu_r[eligible[good]],markers[eligible[good],j]-initial_imu[good,:3,3]),axis=0)
        if not np.isfinite(offsets).all(axis=1).any():raise ValueError('No initial simultaneous raw-marker/tag observations')
        predictions=markers-np.einsum('nij,mj->nmi',imu_r,offsets)
        for i in range(n):
            good=np.isfinite(predictions[i]).all(axis=1)
            if good.any():
                wi=np.eye(4);wi[:3,:3]=imu_r[i];wi[:3,3]=np.median(predictions[i,good],axis=0);camera[i]=wi@ic;position_source[i]=1
    else:
        last_center=None
        for i in range(n):
            pose=None
            if i<calibration_frames and np.isfinite(tag_poses[i]).all():
                pose=tag_poses[i].copy();pose[:3,:3]=camera_r[i];position_source[i]=2
            elif np.isfinite(quads[i]).all():
                pose=fixed_rotation_translation(corners,quads[i],view.matrix,camera_r[i])
                if pose is not None and .15<(pose[:3,3]-table[:3,3])@table[:3,2]<2.5:position_source[i]=3
                else:pose=None
            if pose is not None:last_center=pose[:3,3]
            if last_center is not None:
                camera[i]=np.eye(4);camera[i,:3,:3]=camera_r[i];camera[i,:3,3]=last_center
                if pose is None:position_source[i]=4
    # Independent visual path, explicitly authorized as a backward IMU diagnostic.
    # Full camera rotation here is never substituted into the IMU path.
    from utils.neon.planar_tracking import track_table_plane
    visual=np.full_like(camera,np.nan)
    for i,q in enumerate(quads):
        if not np.isfinite(q).all():continue
        ok,rv,tv=cv2.solvePnP(corners,q,view.matrix,None,flags=cv2.SOLVEPNP_IPPE)
        if not ok:continue
        rv,tv=cv2.solvePnPRefineLM(corners,q,view.matrix,None,rv,tv)
        pose=np.eye(4);pose[:3,:3]=cv2.Rodrigues(rv)[0].T;pose[:3,3]=-pose[:3,:3]@tv.ravel()
        err=np.linalg.norm(project(corners,pose,view.matrix)-q,axis=1).mean()
        if err<3 and .15<(pose[:3,3]-table[:3,3])@table[:3,2]<2.5:visual[i]=pose
    anchor_mask=np.isfinite(visual).all(axis=(1,2))
    for i in range(min(calibration_frames,n)):
        if not anchor_mask[i] and np.isfinite(tag_poses[i]).all():visual[i]=tag_poses[i]
    tracking_video=session/'front_camera_aligned.mp4' if session else video
    visual,visual_source,_,_=track_table_plane(tracking_video,visual,factory.matrix,factory.distortion,table,observations)
    if markers is None:
        last_center=None
        for i in range(n):
            if np.isfinite(visual[i]).all():
                last_center=visual[i,:3,3];position_source[i]=2 if i<calibration_frames else 3
            elif last_center is not None:position_source[i]=4
            if last_center is not None:
                camera[i]=np.eye(4);camera[i,:3,:3]=camera_r[i];camera[i,:3,3]=last_center
    # The 7 cm cubes carry centred 5 cm prints: never use cube edge as tag scale.
    from utils.test_scene.geometry import cube_tag_references
    refs=cube_tag_references();edges=np.array([ref['cube_edge_m'] for ref in refs]);printed_widths=np.array([ref['printed_pattern_width_m'] for ref in refs])
    measured,raw,valid,errors,correction,cube_report=reconstruct_cubes(observations,camera,np.full_like(camera,np.nan),factory.matrix,factory.distortion,table,edges,boundary_reference=refs,max_hamming=1)
    initial,init_report=initialize_cubes(first,masks[0],camera[0],view.matrix,table,measured[0]);cubes=np.full_like(measured,np.nan);held=np.zeros((n,4),bool)
    previous=initial.copy()
    for i in range(n):
        for j in range(4):
            if valid[i,j]:
                p=measured[i,j].copy()
                if np.isfinite(previous[j]).all():
                    p[:3,3]=.4*p[:3,3]+.6*previous[j,:3,3]
                    p[:3,:3]=Slerp([0,1],Rotation.from_matrix(np.stack([previous[j,:3,:3],p[:3,:3]])))(.4).as_matrix()
                # Conservative support only, not a claim of recovered contact dynamics.
                normal=table[:3,2];height=normal@(p[:3,3]-table[:3,3]);extent=np.abs(normal@p[:3,:3])@np.full(3,edges[j]/2)
                p[:3,3]+=normal*max(0.,extent-height);previous[j]=p
            else:held[i,j]=True
            cubes[i,j]=previous[j]
    visual_measured,visual_raw,visual_valid,_,visual_correction,visual_cube_report=reconstruct_cubes(observations,visual,np.full_like(visual,np.nan),factory.matrix,factory.distortion,table,edges,boundary_reference=refs,max_hamming=1)
    visual_cube=visual_measured.copy();visual_previous=np.full((4,4,4),np.nan)
    for i in range(n):
        if np.isfinite(visual[i]).all() and not np.isfinite(visual_previous).all() and i<calibration_frames:
            cap=cv2.VideoCapture(str(video));cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[i]));ok,img=cap.read();cap.release()
            if ok:visual_previous,_=initialize_cubes(view.image(img),masks[i],visual[i],view.matrix,table,visual_previous)
        for j in range(4):
            if visual_valid[i,j]:visual_previous[j]=visual_measured[i,j]
            visual_cube[i,j]=visual_previous[j]
    valid_visual=np.isfinite(visual).all(axis=(1,2));angles=np.full(n,np.nan);rotvec=np.full((n,3),np.nan)
    inferred_imu=visual@inverse_transform(ic)
    if valid_visual.any():rotvec[valid_visual]=np.degrees(Rotation.from_matrix(inferred_imu[valid_visual,:3,:3]@imu_r[valid_visual].transpose(0,2,1)).as_rotvec())
    angles[valid_visual]=np.linalg.norm(rotvec[valid_visual],axis=1)
    visual_table_errors=np.full(n,np.nan)
    for i in np.flatnonzero(valid_visual):
        if np.isfinite(quads[i]).all():visual_table_errors[i]=np.linalg.norm(project(corners,visual[i],view.matrix)-quads[i],axis=1).mean()
    # After removing one constant frame offset, the remaining variation tests whether
    # initial registration alone can account for the difference. Diagnostic only.
    registration_candidates=inferred_imu[valid_visual,:3,:3]@sampled.rotations[valid_visual].transpose(0,2,1)
    variation=np.array([])
    if len(registration_candidates):
        const=Rotation.from_matrix(registration_candidates).mean().as_matrix()
        variation=np.degrees(Rotation.from_matrix(const.T@registration_candidates).magnitude())
    write_json(output/'imu_analysis.json',dict(visual_pose_coverage=float(valid_visual.mean()),outline_anchor_frames=int(anchor_mask.sum()),tracked_frames=int(np.sum(visual_source>1)),imu_vs_visual_angle_deg=stats(angles[calibration_frames:]),fixed_registration_remaining_variation_deg=stats(variation),world_z_component_deg=stats(abs(rotvec[calibration_frames:,2])),visual_table_fit_error_px=stats(visual_table_errors),interpretation='Time-varying visual/IMU disagreement is evidence of inconsistency, not proof of hardware failure. Visual planar ambiguity, segmentation, nominal extrinsics and clock agreement remain possible causes.',global_time_mapping_modified=False,imu_quaternions_modified=False,table_tag_pose_used_after_initial=False))
    table_errors=np.full(n,np.nan)
    for i in range(n):
        if np.isfinite(quads[i]).all() and np.isfinite(camera[i]).all():table_errors[i]=np.linalg.norm(project(corners,camera[i],view.matrix)-quads[i],axis=1).mean()
    np.savez_compressed(output/'poses.npz',source_video_frames=frames,timestamp_ns=stamps,world_camera=camera,world_cube=cubes,world_cube_raw=raw,cube_valid=valid,cube_held=held,cube_support_correction_m=correction,position_source=position_source,table_quad=quads,table_error_px=table_errors,raw_markers=markers if markers is not None else np.empty((n,0,3)),imu_native=sampled.rotations,visual_camera=visual,visual_cube=visual_cube,visual_cube_raw=visual_raw,visual_cube_valid=visual_valid,visual_cube_support_correction_m=visual_correction,visual_source=visual_source,visual_outline_anchor=anchor_mask,visual_table_error_px=visual_table_errors,imu_visual_angle_deg=angles,imu_visual_rotation_vector_deg=rotvec)
    heldout=table_errors[calibration_frames:];metric=stats(heldout)
    report=dict(method='Initial table tag registration + native Neon quaternion rotation',recording=str(recording),video=str(video),session=str(session) if session else None,frames=n,calibration=calibration.to_dict(),table_tag_updates_after_initial=False,orientation='fixed world registration @ native quaternion @ manufacturer camera transform',position_sources={'1':'raw marker constellation with fixed initial lever arms','2':'initial tag','3':'RGB table-plane camera translation; native IMU rotation retained','4':'held last translation; orientation continues'},position_counts={int(s):int(np.sum(position_source==s)) for s in np.unique(position_source)},marker_names=marker_names,marker_offsets_imu=offsets,cube_edges_m=edges,cube_printed_widths_m=printed_widths,cube_initialization=init_report,cube_report=cube_report,visual_cube_report=visual_cube_report,heldout_table_corner_error_px=metric,table_metric_scope='Independent later outline validation for paired takes; translation-fitting residual for Neon-only, not independent accuracy',validation_status='INSUFFICIENT_VALIDATION' if metric['count']==0 else 'FAILED' if metric.get('median',1e9)>5 else 'PROVISIONAL',limitations=['No SMPL-X or hardcoded face attachment','Initial tag small; planar pose and measured world pose uncertainty remain','Cubes low-pass filtered and held on missed detection; support is a prior, not measured dynamics','All cube prints are nominal 5 cm, independently checked against RGB top-face extent; physical ruler measurement still sets exact tolerance','Neon-only camera translation is visually estimated; missing positions held and labelled'],source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs+[table_path,ROOT/'assets/neon/imu_reference.json']})
    report['experiment_source_hashes']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in [ROOT/'src/utils/test_scene',ROOT/'assets/background/test_scene'] for p in folder.rglob('*') if p.is_file() and '__pycache__' not in str(p)}
    write_json(output/'report.json',report)
    render_comparison(output)
    render_comparison(output,visual_mode=True)
    from utils.test_scene.analysis import analyze
    analyze(output)
    (output/'INCOMPLETE').unlink();return report


def ffmpeg_binary():
    """Use PATH or the active interpreter's conda environment, on each OS."""
    found=shutil.which('ffmpeg')
    if found:return found
    directory=Path(sys.executable).parent
    for name in ('ffmpeg','ffmpeg.exe'):
        candidate=directory/name
        if candidate.is_file():return str(candidate)
    raise FileNotFoundError('FFmpeg is missing; install/update the supported mocap_torch environment')


def render_comparison(output,visual_mode=False,mocap_mode=False):
    output=Path(output);destination=output/'mocap' if mocap_mode else output/'visual' if visual_mode else output;destination.mkdir(exist_ok=True);report=json.loads((output/'report.json').read_text());z=dict(np.load(output/'poses.npz'));
    if visual_mode:
        z['world_camera']=z['visual_camera'];z['world_cube']=z['visual_cube'];z['table_error_px']=z['visual_table_error_px'];z['position_source']=z['visual_source']
    if mocap_mode:
        z['world_camera']=z['mocap_camera'];z['world_cube']=z['mocap_cube'];z['table_error_px']=z['mocap_table_error_px'];z['position_source']=z['mocap_pose_valid'].astype(np.uint8)
        from utils.test_scene.cube_processing import mocap_cube_layer
        z['world_cube'],cube_layer=mocap_cube_layer(z,tracking=True,contact=True)
    frames=z['source_video_frames'];factory=load_recording_camera_calibration(Path(report['recording']));view=RectifiedView(factory)
    table=np.array(json.loads((ROOT/'assets/background/test_scene/table_reference.json').read_text())['T_global_from_table']);corners=table_corners(table)
    renderer=CameraMatchedRenderer(view.matrix,view.size,body_mesh=report.get('body_mesh'),target_layout=report.get('target_layout'));renderer.set_cube_print_widths(report['cube_printed_widths_m']);cap=cv2.VideoCapture(report['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[0]));last=int(frames[0])-1
    writer=cv2.VideoWriter(str(destination/'comparison_source.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),float(1e9/np.median(np.diff(z['timestamp_ns']))),(1920,528));assert writer.isOpened()
    samples={0,60,194,245,477,535,838,len(frames)-1};panels=[]
    try:
        for i,f in enumerate(frames):
            while last<f:ok,im=cap.read();last+=1
            if not ok:raise ValueError('Video ended during render')
            real=cv2.resize(im,view.size);pose=z['world_camera'][i]
            sim=np.zeros_like(real)
            renderer.set_body_frame(i)
            if np.isfinite(pose).all():rgb,_=renderer.render(pose,z['world_cube'][i],hold=False,segmentation=False);sim=view.raw_image(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),source_matrix=renderer.pixel_matrix)
            overlay=cv2.addWeighted(real,.5,sim,.5,0)
            if np.isfinite(pose).all():
                xy=project(sample_polygon_edges(corners),pose,view.raw_matrix,factory.distortion)
                if np.isfinite(xy).all():cv2.polylines(overlay,[np.rint(np.clip(xy,-10000,10000)).astype('int32')],True,(255,0,255),1,cv2.LINE_AA)
            q=z['table_quad'][i]
            if np.isfinite(q).all():cv2.polylines(overlay,[np.rint(view.raw_pixels(sample_polygon_edges(q))).astype('int32')],True,(0,255,255),1,cv2.LINE_AA)
            tiles=[]
            sim_title='SIM / FIXED MOCAP + IMAGE CUBE TRACKS' if mocap_mode and 'mocap_cube_tracking' in z else 'SIM / MOCAP + LEGACY BOX MOTION' if mocap_mode and 'cube_initial_pose' in z else 'SIM / MOCAP MOUNT' if mocap_mode else 'SIM / VISUAL DIAGNOSTIC' if visual_mode else 'SIM / INITIAL TAG + NATIVE IMU'
            for title,img in [('REAL NEON',real),(sim_title,sim),('50% OVERLAY: yellow observed / magenta predicted',overlay)]:
                tile=np.pad(img,((48,0),(0,0),(0,0)),constant_values=20);cv2.putText(tile,title,(8,18),0,.45,(255,255,255),1,cv2.LINE_AA)
                cv2.putText(tile,f'row {i} | native {f} | error {z["table_error_px"][i]:.1f}px | position source {z["position_source"][i]}',(8,38),0,.4,(230,230,230),1,cv2.LINE_AA);tiles.append(tile)
            combined=np.hstack(tiles);writer.write(combined)
            if i in samples:cv2.imwrite(str(destination/f'comparison_{i:04d}.jpg'),combined)
            if i%200==0:print(output.name,'render',i,len(frames),flush=True)
    finally:writer.release();cap.release();renderer.close()
    subprocess.run([ffmpeg_binary(),'-v','error','-i',str(destination/'comparison_source.mp4'),'-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(destination/'comparison.mp4')],check=True)
    (destination/'comparison_source.mp4').unlink()
    heading='Mocap mount comparison' if mocap_mode else 'Visual diagnostic comparison' if visual_mode else 'Initial tag + native IMU comparison'
    (destination/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{background:#17202b;color:white;font:16px sans-serif}img,video{max-width:100%}pre{white-space:pre-wrap}</style><h1>'+heading+'</h1><p>'+report['validation_status']+' | '+report['table_metric_scope']+'</p><video controls src="comparison.mp4"></video>'+''.join(f'<p>Row {i}</p><img src="comparison_{i:04d}.jpg">' for i in sorted(samples) if (destination/f'comparison_{i:04d}.jpg').exists())+'<pre>'+json.dumps(report['heldout_table_corner_error_px'],indent=2)+'</pre>')

