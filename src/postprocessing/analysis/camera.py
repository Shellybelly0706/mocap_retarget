"""Read-only mounted-camera calibration, projection and image-consistency audit."""
from pathlib import Path
import hashlib,json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from common.paths import ASSETS_DIR
from common.scene.geometry import TABLE_REFERENCE
from common.camera.calibration import load_recording_camera_calibration,load_scene_camera_calibration
from common.camera.projection import RectifiedView,project
from common.reporting import stats, write_json
from common.camera.tag_pose import tag_camera


def renderer_projection_checks(arrays,view,indices):
    from postprocessing.rendering.camera import CameraMatchedRenderer
    from postprocessing.rendering.skeleton import project_view
    renderer=CameraMatchedRenderer(view.matrix,view.size)
    checks=[]
    # Sample rays across the recorded sensor, including its distorted edges.
    xx,yy=np.meshgrid(np.linspace(16,624,9),np.linspace(16,464,7))
    raw_pixels=np.c_[xx.ravel(),yy.ravel()]
    rectified=cv2.undistortPointsIter(raw_pixels.reshape(-1,1,2),view.raw_matrix,view.distortion,None,view.matrix,
        (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,100,1e-10)).reshape(-1,2)
    rays=np.c_[rectified,np.ones(len(rectified))]@np.linalg.inv(view.matrix).T
    try:
        for i in indices:
            camera=arrays['mocap_camera'][i]
            points=rays@camera[:3,:3].T+camera[:3,3]
            renderer.render(camera,np.full((4,4,4),np.nan),hold=False,segmentation=False)
            rendered=project_view(points,renderer.renderer.scene,*view.size)
            expected=project(points,camera,renderer.pixel_matrix)
            direct=project(points,camera,view.raw_matrix,view.distortion)
            raster_rays=np.c_[rendered,np.ones(len(rendered))]@np.linalg.inv(renderer.pixel_matrix).T
            warped=cv2.projectPoints(raster_rays,np.zeros(3),np.zeros(3),view.raw_matrix,view.distortion)[0].reshape(-1,2)
            checks.append(dict(frame=int(i),rectified_max_px=float(np.linalg.norm(rendered-expected,axis=1).max()),
                raw_640_max_px=float(np.linalg.norm(warped-direct,axis=1).max()),
                exact_warp_roundtrip_max_px=float(np.linalg.norm(view.raw_pixels(project(points,camera,view.matrix))-direct,axis=1).max())))
    finally:renderer.close()
    return checks


def rasterized_projection_checks(arrays,view,indices):
    """Measure actual rendered fiducial pixels, not an analytic projection helper.

    The baseline is the previous warp that treated the requested pinhole K as
    the raster K. The corrected warp uses the compiled renderer pixel matrix.
    Both use exactly the same recorded lens parameters and input camera poses.
    """
    import mujoco
    from postprocessing.rendering.camera import CameraMatchedRenderer
    renderer=CameraMatchedRenderer(view.matrix,view.size)
    renderer.option.geomgroup[:]=0
    width,height=view.size
    xx,yy=np.meshgrid(np.array([20,80,160,320,480,560,620])*width/640,
        np.array([20,80,240,400,460])*height/480)
    expected=np.c_[xx.ravel(),yy.ravel()]
    native=expected*np.array([view.native_matrix[0,0]/view.raw_matrix[0,0],view.native_matrix[1,1]/view.raw_matrix[1,1]])
    rectified=view.pixels(native)
    rays=np.c_[rectified,np.ones(len(rectified))]@np.linalg.inv(view.matrix).T
    rows=[]
    try:
        for frame in indices:
            camera=arrays['mocap_camera'][frame]
            renderer.render(camera,np.full((4,4,4),np.nan),hold=False,segmentation=False)
            for depth in (.4,1.,2.):
                for index,(ray,target) in enumerate(zip(rays,expected)):
                    position=camera[:3,3]+camera[:3,:3]@(ray*depth)
                    scene=renderer.renderer.scene;scene.ngeom=1
                    geom=scene.geoms[0]
                    mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.full(3,.006*depth),position,np.eye(3).ravel(),np.ones(4))
                    geom.emission=1.;geom.category=mujoco.mjtCatBit.mjCAT_DECOR
                    rgb=renderer.renderer.render().copy()
                    row=dict(frame=int(frame),depth_m=depth,index=index,target_pixel=target)
                    for name,matrix in (('previous',None),('corrected',renderer.pixel_matrix)):
                        warped=view.raw_image(rgb,source_matrix=matrix)
                        gray=cv2.cvtColor(warped,cv2.COLOR_RGB2GRAY)
                        iy,ix=np.nonzero(gray>100)
                        if not len(ix):
                            row[name+'_error_px']=np.nan;continue
                        weights=gray[iy,ix].astype(float)
                        center=np.array([np.average(ix,weights=weights),np.average(iy,weights=weights)])
                        row[name+'_center_pixel']=center
                        row[name+'_error_px']=float(np.linalg.norm(center-target))
                    rows.append(row)
    finally:renderer.close()
    result=dict(count=len(rows),missing=sum(not np.isfinite(r['corrected_error_px']) for r in rows),
        pixel_canvas=list(view.size),pose_count=len(indices),depths_m=[.4,1.,2.],
        scope='End-to-end raster/lens-model consistency on a synthetic scene; not physical real-camera calibration accuracy')
    for name in ('previous','corrected'):
        errors=np.array([r[name+'_error_px'] for r in rows]);finite=errors[np.isfinite(errors)]
        result[name+'_error_px']={**stats(errors),'maximum':float(finite.max()) if len(finite) else None}
    return result,rows


def audit_mounted_camera(result,output):
    from pupil_labs.neon_recording.calib import Calibration
    from preprocessing.neon.imu import camera_to_imu
    result,output=Path(result).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError(output)
    report=json.loads((result/'report.json').read_text())
    recording=Path(report['recording']);video=Path(report['video'])
    calibration=load_recording_camera_calibration(recording)
    downloaded=load_scene_camera_calibration(ASSETS_DIR/'neon/scene_camera_370641.json')
    with np.load(result/'poses.npz') as z:arrays=dict(z)
    frames=arrays['source_video_frames'];stamps=arrays['timestamp_ns']
    native=np.fromfile(video.with_suffix('.time'),dtype='<i8')
    if not np.array_equal(native[frames],stamps):raise ValueError('Scene source timestamps no longer match the original video')
    hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
        (result/'poses.npz',result/'report.json',recording/'calibration.bin',ASSETS_DIR/'neon/geometry.json',ASSETS_DIR/'neon/marker_mount.json')}
    original_camera=arrays['mocap_camera'].copy()
    output.mkdir(parents=True);(output/'INCOMPLETE').write_text('Read-only camera audit in progress\n')
    view=RectifiedView(calibration)
    indices=np.unique(np.linspace(0,len(frames)-1,12).astype(int))
    projection_checks=renderer_projection_checks(arrays,view,indices)
    raster_checks,raster_rows=rasterized_projection_checks(arrays,view,np.unique([0,len(frames)//2,len(frames)-1]))
    imu_R,imu_t=camera_to_imu()
    official_R=Rotation.from_euler('x',-102,degrees=True).as_matrix()
    geometry=json.loads((ASSETS_DIR/'neon/geometry.json').read_text())
    decoded_path=result/'original_detections.json'
    if not decoded_path.exists():decoded_path=result/'detections.json'
    detections=json.loads(decoded_path.read_text())
    table=np.array(json.loads(TABLE_REFERENCE.read_text())['T_global_from_table'])
    table_tag=np.eye(4);table_tag[:3,:3]=np.diag([1.,-1.,-1.]);table_tag[:3,3]=[-.025,.025,.00003]
    world_tag=table@table_tag;h=.015
    xyz=np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]])@world_tag[:3,:3].T+world_tag[:3,3]
    times=(stamps-stamps[0])/1e9
    def speed(rotations):return np.rad2deg(Rotation.from_matrix(rotations[1:]@rotations[:-1].transpose(0,2,1)).magnitude())/np.diff(times)
    speed_m=speed(arrays['mocap_camera'][:,:3,:3]);speed_i=speed(arrays['imu_native'])
    sources=arrays.get('mocap_pose_source_code',np.full(len(frames),3))
    rows=[]
    for i,found in enumerate(detections):
        tags=[d for d in found if d['id']==4 and d['hamming']==0 and d['margin']>=30]
        if not tags:continue
        observed=np.array(tags[0]['corners'])
        predicted=project(xyz,original_camera[i],calibration.matrix,calibration.distortion)
        if not np.isfinite(predicted).all():continue
        no_distortion=project(xyz,original_camera[i],calibration.matrix,np.zeros(8))
        area=float(abs(cv2.contourArea(observed.astype(np.float32))))
        estimate=tag_camera(tags,calibration.matrix,calibration.distortion,world_tag)
        angle=float(np.rad2deg(Rotation.from_matrix(original_camera[i,:3,:3].T@estimate[:3,:3]).magnitude())) if np.isfinite(estimate).all() else np.nan
        rows.append(dict(frame=i,source_frame=int(frames[i]),timestamp_ns=int(stamps[i]),
            corner_error_native_px=float(np.linalg.norm(predicted-observed,axis=1).mean()),
            no_distortion_error_native_px=float(np.linalg.norm(no_distortion-observed,axis=1).mean()),
            observed_area_px2=area,full_marker_tracking=bool(sources[i]==3),
            low_mocap_angular_speed=bool(i>0 and speed_m[i-1]<8),
            tag_pose_rotation_difference_deg=angle,
            observed_native_pixels=observed,predicted_native_pixels=predicted))
    reliable=[r for r in rows if r['full_marker_tracking'] and r['observed_area_px2']>900]
    quiet=[r for r in reliable if r['frame']>320 and r['low_mocap_angular_speed']]
    lag=[];full=(sources[1:]==3)&(sources[:-1]==3)
    for offset in range(-24,25):
        a=np.arange(len(speed_m));b=a+offset;valid=(b>=0)&(b<len(speed_i));a,b=a[valid],b[valid]
        valid=full[a]&(speed_m[a]<400)&(speed_i[b]<400)
        lag.append(dict(offset_rows=offset,approx_seconds=float(offset*np.median(np.diff(times))),
            correlation=float(np.corrcoef(speed_m[a[valid]],speed_i[b[valid]])[0,1])))
    summary=dict(
        recording=str(recording),result=str(result),frames=len(frames),
        intrinsics=dict(serial=calibration.serial,resolution=calibration.resolution,
            physical_accuracy_validated=False,
            downloaded_equals_recording_matrix=bool(np.array_equal(calibration.matrix,downloaded.matrix)),
            downloaded_equals_recording_distortion=bool(np.array_equal(calibration.distortion,downloaded.distortion)),
            matrix=calibration.matrix,distortion=calibration.distortion,
            model='OpenCV rational8: k1 k2 p1 p2 k3 k4 k5 k6',
            scene_extrinsics_affine_matrix=Calibration(recording/'calibration.bin').scene_extrinsics_affine_matrix),
        manufacturer_imu_transform=dict(rotation_matches_official=bool(np.array_equal(imu_R,official_R)),
            translation_matches_official=bool(np.array_equal(imu_t,[0.,-.0013,-.00662])),
            used_to_drive_mocap_camera=False),
        renderer=dict(checks=projection_checks,rasterized_checks=raster_checks,pixel_canvas='640x480 raw-distorted after rectified pinhole rendering',
            maximum_raw_pixel_difference=max(x['raw_640_max_px'] for x in projection_checks),
            note='The lens warp uses the actual MuJoCo raster K, including pixel centres and square-pixel focal geometry. Synthetic consistency does not establish real-camera accuracy.'),
        mount_geometry_policy='User hand-measured marker layout is authoritative and unchanged; this audit does not prove a faulty mount',
        optical_reference=geometry['camera_reference'],
        table_tag=dict(scope='Diagnostic against the fixed December 4 table/tag reference; no camera/table correction is fitted or applied',
            all_corner_errors_native_px=stats([r['corner_error_native_px'] for r in rows]),
            full_tracking_large_tag_errors_native_px=stats([r['corner_error_native_px'] for r in reliable]),
            quiet_later_large_tag_errors_native_px=stats([r['corner_error_native_px'] for r in quiet]),
            no_distortion_errors_native_px=stats([r['no_distortion_error_native_px'] for r in rows]),
            full_tracking_large_tag_rotation_difference_deg=stats([r['tag_pose_rotation_difference_deg'] for r in reliable]),
            pose_estimate_warning='Single small planar tag poses are noisy/ambiguous; rotation discrepancies are diagnostic estimates, not replacement ground truth'),
        timing_diagnostic=dict(source_timestamps_exact=True,angular_speed_correlations=lag,
            best_offset=max(lag,key=lambda x:x['correlation']),
            scope='Cross-correlation only; no timestamps, camera trajectory or native orientations shifted. A weak one-frame peak does not explain the persistent quiet-frame image discrepancy.'),
        conclusions=[('Downloaded intrinsics/distortion match the raw recording exactly.' if np.array_equal(calibration.matrix,downloaded.matrix) and np.array_equal(calibration.distortion,downloaded.distortion) and calibration.serial==downloaded.serial else 'Downloaded calibration differs from this recording; native per-recording calibration is used.'),
            ('Renderer/projection conventions agree within one pixel.' if max(x['raw_640_max_px'] for x in projection_checks)<1 else 'Renderer/projection mismatch exceeds one pixel; investigate the rendering chain.'),
            'Synthetic camera-model consistency is distinct from physical calibration accuracy; the measured mount geometry remains fixed.',
            'A large world/image disagreement remains even in low-motion frames. This is upstream of the SMPL-X hand fit.',
            'Table placement/reference error and residual clock disagreement are not fully excluded; raw hand-marker image checks are needed to separate remaining optical-frame and source-alignment issues.'],
        camera_changed=False,table_changed=False,intrinsics_changed=False,source_arrays_changed=False,
        source_hashes=hashes,
        references=['https://pupil-labs.github.io/pl-camera/latest/',
            'https://docs.pupil-labs.com/alpha-lab/undistort/',
            'https://docs.pupil-labs.com/alpha-lab/imu-transformations/',
            'https://github.com/pupil-labs/neon_mocap_localization/'])
    np.testing.assert_array_equal(original_camera,arrays['mocap_camera'])
    for path,before in hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=before:raise RuntimeError('Audit changed a source file')
    write_json(output/'audit.json',summary);write_json(output/'table_tag_observations.json',rows)
    write_json(output/'raster_fiducials.json',raster_rows)
    np.savez_compressed(output/'motion_diagnostic.npz',times=times,angular_speed_mocap=speed_m,angular_speed_native_imu=speed_i)
    (output/'INCOMPLETE').unlink();return summary
