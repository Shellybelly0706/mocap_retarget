"""Validate reconstructed trajectories and export a replayable scene."""

import json
from pathlib import Path

import numpy as np

from common.camera.projection import RectifiedView, match_quad, project, table_corners
from common.paths import ASSETS_DIR
from common.reporting import stats, write_json
from preprocessing.alignment.recording import file_sha256
from common.scene.geometry import TABLE_REFERENCE


def _table_status(metric):
    """Report measurement availability without imposing a pixel target."""
    return 'MEASURED' if metric['count'] else 'NO_OBSERVATIONS'


def _outline_errors(quads, corners, poses, matrix, *, rematch=False):
    errors = np.full(len(poses), np.nan)
    rows = np.flatnonzero(np.isfinite(quads).all(axis=(1, 2)) & np.isfinite(poses).all(axis=(1, 2)))
    for i in rows:
        predicted = project(corners, poses[i], matrix)
        if np.isfinite(predicted).all():
            observed = match_quad(quads[i], predicted) if rematch else quads[i]
            errors[i] = np.linalg.norm(observed - predicted, axis=1).mean()
    return errors


def export_scene(measurements, arrays, reports, output, target_layout, *, body_mesh=None, render=True):
    output = Path(output).resolve()
    view = RectifiedView(measurements.calibration)
    table = np.array(json.loads(TABLE_REFERENCE.read_text())['T_global_from_table'])
    corners = table_corners(table)
    quads = arrays['table_quad']
    if 'world_camera' in arrays:
        arrays['imu_table_error_px'] = _outline_errors(quads, corners, arrays['world_camera'], view.matrix, rematch=True)
        reports['calibration']['heldout_table_corner_error_px'] = stats(arrays['imu_table_error_px'])
    if 'mocap_camera' in arrays:
        arrays['mocap_table_error_px'] = _outline_errors(quads, corners, arrays['mocap_camera'], view.matrix, rematch=True)
    session, recording, video = measurements.session, measurements.recording, measurements.video
    body_mesh = Path(body_mesh).resolve() if body_mesh is not None else None
    reconstruction_steps = ['mounted_head_motion', 'native_imu_reference', 'initial_cube_layout', 'cube_pnp', 'image_evidence_cube_tracking']
    if 'kalman_camera' in arrays:
        arrays['kalman_table_error_px'] = _outline_errors(quads, corners, arrays['kalman_camera'], view.matrix, rematch=True)
        reports['kalman_fusion']['heldout_table_corner_error_px'] = stats(arrays['kalman_table_error_px'])
        reconstruction_steps.insert(2, 'kalman_attitude_fusion')
    if body_mesh:
        reconstruction_steps.append('smplx_mesh')
    stages = dict(preprocessing=['global_timestamp_alignment', 'mount_geometry_outlier_checks', 'native_imu_sampling',
            'apriltag_detection', 'rgb_tag_observation_fusion'], reconstruction=reconstruction_steps,
        postprocessing=['analysis', 'scene_export'] + (['comparison_movie'] if render else []))
    report = dict(**reports, method='Head-driven vision calibration and fixed camera geometry',
        recording=str(recording), video=str(video), session=str(session), frames=len(measurements.frames),
        available_camera_modes=['vision_calibration'], default_camera_pose='vision_calibration', body_mesh=str(body_mesh) if body_mesh else None,
        target_layout=str(Path(target_layout).resolve()),
        table_metric_scope='RGB table-outline comparison in the fixed December 4 table frame',
        imu_vs_mocap_angle_deg=stats(arrays['imu_mocap_angle_deg'][~arrays['imu_reference_used']]) if 'imu_reference_used' in arrays else None,
        source_hashes={str(path): file_sha256(path) for path in (video, video.with_suffix('.time'), recording/'calibration.bin',
            session/'frame_alignment.csv', session/'mocap_aligned.csv',
            ASSETS_DIR/'neon/geometry.json', TABLE_REFERENCE)},
        rendering_projection=dict(version=2, method='MuJoCo raster pixel centres to native rational8 lens model',
            camera_pose_changed=False, native_intrinsics_changed=False),
        processing_pipeline=dict(version=4, stages=stages, cached_scene_input=False, contact_mask_used=False,
            cube_tracking_enabled=True),
        limitations=['Geometry checks assess marker consistency and coverage.',
            'Capture computer clock agreement and worn optical calibration lack independent measurements.',
            'Body fitting, marker-gap motion, and supported or held cube poses are estimates.'])
    if 'mocap_camera' in arrays:
        path = ASSETS_DIR/'neon/marker_mount.json'
        report['source_hashes'][str(path)] = file_sha256(path)
    stages = report['processing_pipeline']['stages']
    if 'world_camera' not in arrays:
        stages['preprocessing'] = ['global_timestamp_alignment', 'apriltag_detection', 'rgb_tag_observation_fusion']
        stages['reconstruction'] = reconstruction_steps[2:]
    stages['preprocessing'].append('vision_calibration')
    stages['reconstruction'].insert(0, 'rigid_head_glasses')
    if body_mesh:
        stages['reconstruction'].append('calibrated_glasses_head_supervision')
    arrays['calibrated_table_error_px'] = _outline_errors(
        quads, corners, arrays['calibrated_camera'], view.matrix, rematch=True)
    vision = report['vision_calibration']
    vision_metric = stats(arrays['calibrated_table_error_px'])
    vision['heldout_table_corner_error_px'] = vision_metric
    vision['validation_status'] = _table_status(vision_metric)
    report['heldout_table_corner_error_px'] = vision_metric
    report['validation_status'] = vision['validation_status']
    if body_mesh:
        fit_report = body_mesh.parent / 'fitting_report.json'
        if fit_report.is_file():
            body = json.loads(fit_report.read_text())
            report['body_fit_summary'] = {key: body.get(key) for key in (
                'marker_error', 'per_marker_error', 'finger_mapping', 'finger_optimization_active', 'hand_reconstruction', 'glass_head_supervision')}
    output.mkdir(parents=True, exist_ok=False)
    incomplete = output / 'INCOMPLETE'
    incomplete.write_text('Scene export in progress\n')
    if any(measurements.recording.glob('gaze ps*.raw')):
        from preprocessing.neon.gaze import export_gaze
        report['gaze'] = export_gaze(output, measurements.recording, arrays['timestamp_ns'], measurements.calibration.resolution)
    np.savez_compressed(output / 'poses.npz', **arrays)
    write_json(output / 'original_detections.json', measurements.decoded_tags)
    write_json(output / 'detections.json', measurements.image_tags)
    write_json(output / 'report.json', report)
    if render:
        from postprocessing.rendering.comparison import render_comparison
        render_comparison(output)
    incomplete.unlink()
    return report
