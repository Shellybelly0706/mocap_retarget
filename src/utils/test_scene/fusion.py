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


def run_fusion(result,output):
    result=Path(result).resolve();output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False);(output/'INCOMPLETE').write_text('RGB fusion processing\n')
    z=dict(np.load(result/'poses.npz'));report=json.loads((result/'report.json').read_text())
    detections=json.loads((result/'detections.json').read_text())
    factory=load_recording_camera_calibration(Path(report['recording']))
    fused,sources,scores=fuse_tag_observations(report['video'],z['source_video_frames'],detections)
    refs=cube_tag_references();edges=np.array([r['cube_edge_m'] for r in refs]);table=np.array(load_table_reference()['T_global_from_table'])
    poses,raw,valid,error,correction,cube_report=reconstruct_cubes(fused,z['visual_camera'],np.full_like(z['visual_camera'],np.nan),factory.matrix,factory.distortion,table,edges,boundary_reference=refs,max_hamming=0)
    previous=z['visual_cube'][0].copy()
    for i in range(len(poses)):
        for j in range(4):
            if valid[i,j]:previous[j]=poses[i,j]
            poses[i,j]=previous[j]
    z.update(visual_cube=poses,visual_cube_raw=raw,visual_cube_valid=valid,visual_cube_support_correction_m=correction,cube_rgb_sources=sources,cube_rgb_scores=scores)
    np.savez_compressed(output/'poses.npz',**z)
    write_json(output/'detections.json',fused)
    shutil.copy2(result/'detections.json',output/'original_detections.json')
    for name in ['imu_calibration.json','imu_analysis.json','imu_analysis.png']:
        if (result/name).exists():shutil.copy2(result/name,output/name)
    report['visual_cube_report']=cube_report
    report['rgb_fusion']=dict(source_result=str(result),source_poses_sha256=hashlib.sha256((result/'poses.npz').read_bytes()).hexdigest(),source_detections_sha256=hashlib.sha256((result/'detections.json').read_bytes()).hexdigest(),sources={'0':'no image measurement; held world target','1':'decoded AprilTag','2':'RGB patch tracked from a previously decoded ID'},counts={str(k):np.sum(sources==k,axis=0).tolist() for k in range(3)},camera_changed=False,timestamps_changed=False,method='Forward/backward Lucas-Kanade tracks, RANSAC local homography, image bounds and reference patch correlation >0.72. No tag ID guessed from colour; tracking ends on failure. Pose uses recording lens calibration and physical 3cm detector boundaries.',limitations=['Camera tracking uncertainty remains, especially with cropped table; later table tag is not used','RGB patch tracking is not an independent tag decode or independent camera ground truth','Held objects finish easing to a fixed accepted world target; hidden motion is not recovered','Smoothing is a reversible display estimate with lag; native quaternions remain unchanged'])
    write_json(output/'report.json',report)
    (output/'INCOMPLETE').unlink()
    return report['rgb_fusion']
