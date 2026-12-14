"""Reusable tag/RGB cube reconstruction without changing camera or clock data."""
from pathlib import Path
import hashlib,json,shutil
import numpy as np
from utils.test_scene.rgb_tag_tracking import fuse_tag_observations
from utils.test_scene.geometry import cube_tag_references
from utils.test_scene.pipeline import write_json
from utils.neon.cube_reconstruction import reconstruct_cubes
from utils.neon.camera import load_recording_camera_calibration
from utils.avatars.table_scene import load_table_reference


def run_fusion(result,output,camera_pose='visual'):
    if camera_pose not in ('visual','mocap'):raise ValueError('Fusion needs visual or mocap camera mode')
    prefix=camera_pose
    result=Path(result).resolve();output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False);(output/'INCOMPLETE').write_text('RGB fusion processing\n')
    z=dict(np.load(result/'poses.npz'));report=json.loads((result/'report.json').read_text())
    decoded_path=result/'original_detections.json'
    if not decoded_path.is_file():decoded_path=result/'detections.json'
    detections=json.loads(decoded_path.read_text())
    factory=load_recording_camera_calibration(Path(report['recording']))
    fused,sources,scores=fuse_tag_observations(report['video'],z['source_video_frames'],detections)
    refs=cube_tag_references();edges=np.array([r['cube_edge_m'] for r in refs]);table=np.array(load_table_reference()['T_global_from_table'])
    camera=z[prefix+'_camera']
    poses,raw,valid,error,correction,cube_report=reconstruct_cubes(fused,camera,np.full_like(camera,np.nan),factory.matrix,factory.distortion,table,edges,boundary_reference=refs,max_hamming=0)
    if prefix=='mocap' and 'cube_initial_pose' in z:
        from utils.test_scene.cube_layout import seed_legacy_tracks
        poses=seed_legacy_tracks(poses,valid,z['cube_initial_pose'])
    else:
        previous=z[prefix+'_cube'][0].copy()
        for i in range(len(poses)):
            for j in range(4):
                if valid[i,j]:previous[j]=poses[i,j]
                poses[i,j]=previous[j]
    z.update({prefix+'_cube':poses,prefix+'_cube_raw':raw,prefix+'_cube_valid':valid,prefix+'_cube_support_correction_m':correction})
    source_key='' if prefix=='visual' else 'mocap_'
    z.update({source_key+'cube_rgb_sources':sources,source_key+'cube_rgb_scores':scores})
    if prefix=='mocap':
        for key in ('mocap_cube_layout','cube_layout_state','cube_layout_slot'):
            z.pop(key,None)
    if prefix=='mocap':
        # Observation updates invalidate every derived object cache. Rebuild
        # through the same stage used by the raw mounted pipeline.
        for key in list(z):
            if key.startswith(('mocap_cube_contact_','cube_tracking_')) or key in ('mocap_cube_tracking','mocap_cube_tracking_state'):
                z.pop(key)
        report.pop('contact_replay',None)
        report.pop('object_tracking',None)
        if 'cube_initial_pose' in z:
            from utils.test_scene.cube_processing import tracking_layer
            additions,tracking_report=tracking_layer(z,fused,factory,table,edges)
            z.update(additions);report['object_tracking']=tracking_report
    np.savez_compressed(output/'poses.npz',**z)
    write_json(output/'detections.json',fused)
    shutil.copy2(decoded_path,output/'original_detections.json')
    for name in ['imu_calibration.json','imu_analysis.json','imu_analysis.png']:
        if (result/name).exists():shutil.copy2(result/name,output/name)
    report[prefix+'_cube_report']=cube_report
    report['rgb_fusion']=dict(source_result=str(result),source_poses_sha256=hashlib.sha256((result/'poses.npz').read_bytes()).hexdigest(),source_detections_sha256=hashlib.sha256(decoded_path.read_bytes()).hexdigest(),sources={'0':'no image measurement; held world target','1':'decoded AprilTag','2':'RGB patch tracked from a previously decoded ID'},counts={str(k):np.sum(sources==k,axis=0).tolist() for k in range(3)},camera_changed=False,timestamps_changed=False,method='Forward/backward Lucas-Kanade tracks, RANSAC local homography, image bounds and reference patch correlation >0.72. No tag ID guessed from colour; tracking ends on failure. Pose uses recording lens calibration and physical 3cm detector boundaries.',limitations=['Camera tracking uncertainty remains, especially with cropped table; later table tag is not used','RGB patch tracking is not an independent tag decode or independent camera ground truth','Held objects finish easing to a fixed accepted world target; hidden motion is not recovered','Smoothing is a reversible display estimate with lag; native quaternions remain unchanged'])
    report['rgb_fusion']['camera_pose']=camera_pose
    write_json(output/'report.json',report)
    (output/'INCOMPLETE').unlink()
    return report['rgb_fusion']
