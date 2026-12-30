"""Rebuild the object layer of a saved mounted scene using the shared tracker."""

import json
from pathlib import Path
import shutil

import numpy as np

from common.camera.calibration import load_recording_camera_calibration
from common.reporting import write_json
from common.scene.geometry import cube_tag_references, load_table_reference
from preprocessing.alignment.recording import file_sha256
from preprocessing.neon.rgb_tag_tracking import fuse_tag_observations
from reconstruction.objects.cube_pose import reconstruct_cubes
from reconstruction.objects.initial_layout import seed_world_holds


def run_fusion(result, output):
    from reconstruction.objects.processing import tracking_layer

    result, output = Path(result).resolve(), Path(output).resolve()
    if (result/'INCOMPLETE').exists() or (result.parent/'INCOMPLETE').exists():
        raise ValueError('Incomplete source result')
    if output.exists():
        raise FileExistsError(output)
    with np.load(result/'poses.npz') as source:
        arrays = dict(source)
    if 'calibrated_camera' not in arrays or 'cube_initial_pose' not in arrays:
        raise ValueError('Rebuilding objects requires vision_calibration and a declared cube layout')
    report = json.loads((result/'report.json').read_text())
    if 'vision_calibration' not in report:
        raise ValueError('Rebuild requires a vision_calibration scene')
    report.update(available_camera_modes=['vision_calibration'], default_camera_pose='vision_calibration')
    decoded_path = result/'original_detections.json'
    if not decoded_path.is_file():
        decoded_path = result/'detections.json'
    detections = json.loads(decoded_path.read_text())
    factory = load_recording_camera_calibration(Path(report['recording']))
    fused, sources, scores = fuse_tag_observations(report['video'], arrays['source_video_frames'], detections)
    refs = cube_tag_references()
    edges = np.array([ref['cube_edge_m'] for ref in refs])
    table = np.array(load_table_reference()['T_global_from_table'])
    camera = arrays['calibrated_camera']
    poses, raw, valid, _, correction, cube_report = reconstruct_cubes(fused, camera, np.full_like(camera, np.nan),
        factory.matrix, factory.distortion, table, edges, boundary_reference=refs, max_hamming=0)
    arrays.update(mocap_cube=seed_world_holds(poses, valid, arrays['cube_initial_pose']), mocap_cube_raw=raw,
        mocap_cube_valid=valid, mocap_cube_support_correction_m=correction,
        mocap_cube_rgb_sources=sources, mocap_cube_rgb_scores=scores)
    obsolete = {'mocap_cube_layout', 'cube_layout_state', 'cube_layout_slot', 'mocap_cube_tracking', 'mocap_cube_tracking_state'}
    for key in list(arrays):
        if key in obsolete or key.startswith(('mocap_cube_contact_', 'cube_tracking_')):
            arrays.pop(key)
    report.pop('contact_replay', None)
    tracked, report['object_tracking'] = tracking_layer(arrays, fused, factory, table, edges)
    arrays.update(tracked)
    report['mocap_cube_report'] = cube_report
    report['rgb_fusion'] = dict(source_result=str(result), source_poses_sha256=file_sha256(result/'poses.npz'),
        source_detections_sha256=file_sha256(decoded_path), camera_pose='vision_calibration',
        counts={str(k): np.sum(sources == k, axis=0).tolist() for k in range(3)},
        camera_changed=False, timestamps_changed=False, method='Fresh bidirectional RGB patch tracking and shared world-space cube reconstruction')
    output.mkdir(parents=True, exist_ok=False)
    incomplete = output/'INCOMPLETE'
    incomplete.write_text('Object rebuild in progress\n')
    np.savez_compressed(output/'poses.npz', **arrays)
    write_json(output/'detections.json', fused)
    shutil.copy2(decoded_path, output/'original_detections.json')
    write_json(output/'report.json', report)
    incomplete.unlink()
    return report['rgb_fusion']
