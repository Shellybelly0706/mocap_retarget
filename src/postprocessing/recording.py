"""Export generic recording trajectories with explicit coverage and replay metadata."""
import json
from pathlib import Path
import numpy as np

from common.paths import ASSETS_DIR, saved_scene_path
from common.scene.geometry import TABLE_REFERENCE
from common.reporting import stats, write_json
from preprocessing.alignment.recording import file_sha256


def apply_scene_description(report, scene_asset):
    spec = json.loads(scene_asset.read_text())
    report['static_scene_objects'] = [item for item in spec['objects'] if 'transfers' not in item]
    report['object_description'] = spec['description']
    report['object_reconstruction'] = spec.get('transfer_tracking')
    report['animated_scene_objects'] = [item for item in spec['objects'] if 'transfers' in item]
    if spec.get('folding_sheets'):
        report['animated_scene_objects'].extend(spec['folding_sheets'])
        report['object_reconstruction'] = dict(method='Annotated rigid-panel sheet folds on the native video timeline')
    if report['object_reconstruction']:
        report['limitations'] = list(dict.fromkeys(
            [s for s in report['limitations'] if not s.startswith('Task objects')] + spec.get('limitations', [])))


def refresh_scene(result, scene_asset=None):
    """Regenerate a recording comparison and its scene metadata from the saved poses."""
    import os
    from tempfile import TemporaryDirectory
    from common.scene.assembly import scene_sources
    from postprocessing.rendering.recording_comparison import render_recording_comparison

    result = Path(result)
    report = json.loads((result / 'report.json').read_text())
    # Refresh the moved scene inputs only when a new export is requested.
    for source in list(report.get('source_hashes', {})):
        moved = saved_scene_path(source)
        if moved != Path(source):
            del report['source_hashes'][source]
            report['source_hashes'][str(moved)] = file_sha256(moved)
    if scene_asset is not None:
        if report.get('pipeline_kind') != 'recording':
            raise ValueError('Scene-asset overrides require a general recording result')
        old = report.get('scene_asset')
        if old is not None:
            for path in scene_sources(saved_scene_path(old)):
                report['source_hashes'].pop(str(path), None)
        report['scene_asset'] = str(Path(scene_asset).resolve(strict=True))
    if report.get('scene_asset'):
        asset = saved_scene_path(report['scene_asset'])
        report['scene_asset'] = str(asset)
        if asset.suffix == '.json':
            apply_scene_description(report, asset)
        report['source_hashes'].update({str(path): file_sha256(path) for path in scene_sources(asset)})
    with TemporaryDirectory(dir=result.parent) as temp:
        stage = Path(temp)
        os.link(result / 'poses.npz', stage / 'poses.npz')
        if report.get('pipeline_kind') != 'recording':
            os.link(result / 'detections.json', stage / 'detections.json')
        from common.camera.calibration import load_recording_camera_calibration
        from preprocessing.neon.gaze import export_gaze
        recording = Path(report['recording'])
        calibration = load_recording_camera_calibration(recording)
        with np.load(stage / 'poses.npz') as arrays:
            report['gaze'] = export_gaze(stage, recording, arrays['timestamp_ns'], calibration.resolution)
        write_json(stage / 'report.json', report)
        render_recording_comparison(stage)
        for path in sorted(stage.glob('comparison*')):
            path.replace(result / path.name)
        (stage / 'gaze.npz').replace(result / 'gaze.npz')
        (stage / 'report.json').replace(result / 'report.json')


def export_recording(measurements, arrays, reports, output, *, body_mesh=None, render=True, background='none', scene_asset=None):
    output = Path(output).resolve()
    body_mesh = Path(body_mesh).resolve() if body_mesh is not None else None
    camera_valid = np.isfinite(arrays['calibrated_camera']).all(axis=(1, 2))
    sources, counts = np.unique(arrays['wear_head_valid'], return_counts=True)
    inputs = [measurements.video, measurements.video.with_suffix('.time'),
              measurements.recording / 'calibration.bin', measurements.session / 'frame_alignment.csv',
              measurements.session / 'mocap_aligned.csv',
              ASSETS_DIR / 'neon/geometry.json']
    if 'mocap_camera' in arrays:
        inputs.append(ASSETS_DIR / 'neon/marker_mount.json')
    if background == 'table':
        inputs.append(TABLE_REFERENCE)
    if body_mesh:
        inputs.append(body_mesh)
    if scene_asset is not None:
        from common.scene.assembly import scene_sources
        scene_asset = Path(scene_asset).resolve()
        inputs.extend(scene_sources(scene_asset))
    reconstruction = ['mounted_head_motion', 'native_imu_reference'] if 'world_camera' in arrays else []
    if 'kalman_camera' in arrays:
        reconstruction.append('kalman_attitude_fusion')
    if body_mesh:
        reconstruction.append('smplx_mesh')
    report = dict(**reports, pipeline_kind='recording',
        method='Fixed head-local vision calibration and optional fitted body/hands on native recording frames',
        recording=str(measurements.recording), video=str(measurements.video), session=str(measurements.session),
        frames=len(measurements.frames), body_mesh=str(body_mesh) if body_mesh else None,
        background=background, scene_asset=str(scene_asset) if scene_asset is not None else None,
        target_layout=None, object_reconstruction=None,
        available_camera_modes=['vision_calibration'], default_camera_pose='vision_calibration',
        validation_status='NOT_INDEPENDENTLY_VALIDATED',
        camera_coverage=dict(valid_frames=int(camera_valid.sum()), total_frames=len(camera_valid),
            pose_source_counts={str(int(k)): int(v) for k, v in zip(sources, counts)}),
        imu_vs_mocap_angle_deg=stats(arrays['imu_mocap_angle_deg'][~arrays['imu_reference_used']]) if 'imu_reference_used' in arrays else None,
        source_hashes={str(p): file_sha256(p) for p in inputs},
        processing_pipeline=dict(version=5, kind='recording', cube_tracking_enabled=False,
            stages=dict(preprocessing=['global_timestamp_alignment', 'mount_geometry_outlier_checks', 'native_imu_sampling'],
                reconstruction=reconstruction, postprocessing=['coverage_analysis', 'recording_export'] + (['comparison_movie'] if render else []))),
        limitations=['Clock agreement and worn optical calibration are not independently validated.',
            'Body, hand joint poses and head-marker gap bridges are fitted estimates.',
            'Task objects are visible in source video; their 3-D poses are not reconstructed.',
            'The optional measured table is static context and does not constrain camera or body fitting.'])
    stages = report['processing_pipeline']['stages']
    if 'world_camera' not in arrays:
        stages['preprocessing'] = ['global_timestamp_alignment']
    stages['preprocessing'].append('vision_calibration')
    stages['reconstruction'].insert(0, 'rigid_head_glasses')
    if body_mesh:
        stages['reconstruction'].append('calibrated_glasses_head_supervision')
    if scene_asset is not None and scene_asset.suffix == '.json':
        apply_scene_description(report, scene_asset)
    if body_mesh and (body_mesh.parent / 'fitting_report.json').is_file():
        fitting = json.loads((body_mesh.parent / 'fitting_report.json').read_text())
        report['body_fit_summary'] = {key: fitting.get(key) for key in (
            'marker_error', 'per_marker_error', 'finger_mapping', 'finger_optimization_active', 'hand_reconstruction', 'glass_head_supervision')}
    output.mkdir(parents=True, exist_ok=False)
    incomplete = output / 'INCOMPLETE'
    incomplete.write_text('Recording export in progress\n')
    if any(measurements.recording.glob('gaze ps*.raw')):
        from preprocessing.neon.gaze import export_gaze
        report['gaze'] = export_gaze(output, measurements.recording, arrays['timestamp_ns'], measurements.calibration.resolution)
    np.savez_compressed(output / 'poses.npz', **arrays)
    write_json(output / 'report.json', report)
    if render:
        from postprocessing.rendering.recording_comparison import render_recording_comparison
        render_recording_comparison(output)
    incomplete.unlink()
    return report
