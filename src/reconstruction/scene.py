"""Build camera, glasses and cube trajectories from prepared measurements."""

from dataclasses import asdict
import json

import numpy as np
from scipy.spatial.transform import Rotation

from common.camera.mount import mount_reference
from common.camera.projection import RectifiedView, match_quad, project, table_corners
from common.scene.geometry import TABLE_REFERENCE, cube_tag_references
from preprocessing.neon.imu import camera_to_imu
from reconstruction.camera.attitude_filter import AttitudeNoise, filter_mounted_attitude
from reconstruction.camera.mounted import finalize_mounted_motion
from reconstruction.objects.cube_pose import reconstruct_cubes
from reconstruction.objects.initial_layout import known_layout_replay, seed_world_holds
from reconstruction.objects.processing import tracking_layer


from reconstruction.camera.trajectories import reconstruct_camera as _camera_trajectories


def _match_table_outlines(outlines, camera, corners, matrix):
    matched = np.full_like(outlines, np.nan)
    usable = np.isfinite(outlines).all(axis=(1, 2)) & np.isfinite(camera).all(axis=(1, 2))
    for row in np.flatnonzero(usable):
        predicted = project(corners, camera[row], matrix)
        if np.isfinite(predicted).all():
            matched[row] = match_quad(outlines[row], predicted)
    return matched


def reconstruct_scene(measurements, target_layout):
    arrays, reports = _camera_trajectories(measurements)
    table = np.array(json.loads(TABLE_REFERENCE.read_text())['T_global_from_table'])
    camera = arrays['mocap_camera']
    calibration = measurements.calibration
    refs = cube_tag_references()
    edges = np.array([ref['cube_edge_m'] for ref in refs])
    prints = np.array([ref['printed_pattern_width_m'] for ref in refs])
    no_pose = np.full_like(camera, np.nan)
    points = [i for i, name in enumerate(measurements.raw_names) if name.startswith(('Skeleton_Wen:', 'RigidBody_Neon:'))]
    arrays.update(timestamp_ns=measurements.timestamps, source_video_frames=measurements.frames,
        raw_markers=measurements.raw_points[:, points], raw_marker_names=np.array([measurements.raw_names[i] for i in points]),
        table_quad=_match_table_outlines(measurements.table_outlines, camera, table_corners(table), RectifiedView(calibration).matrix))

    def estimate_cubes(tags, poses, max_hamming):
        return reconstruct_cubes(tags, poses, no_pose, calibration.matrix, calibration.distortion,
            table, edges, boundary_reference=refs, max_hamming=max_hamming)

    cube, raw, valid, _, _, _ = estimate_cubes(measurements.decoded_tags, camera, 1)
    imu_cube, imu_raw, imu_valid, _, imu_correction, _ = estimate_cubes(measurements.decoded_tags, arrays['world_camera'], 1)
    initial, layout_report = known_layout_replay(arrays, measurements.decoded_tags, calibration, table, target_layout)
    fused, fused_raw, fused_valid, _, correction, cube_report = estimate_cubes(measurements.image_tags, camera, 0)
    arrays.update(initial, world_cube=imu_cube, world_cube_raw=imu_raw, cube_valid=imu_valid,
        cube_held=~imu_valid, cube_support_correction_m=imu_correction,
        mocap_cube_decoded=cube, mocap_cube_decoded_raw=raw, mocap_cube_decoded_valid=valid,
        mocap_cube=seed_world_holds(fused, fused_valid, initial['cube_initial_pose']), mocap_cube_raw=fused_raw,
        mocap_cube_valid=fused_valid, mocap_cube_support_correction_m=correction,
        mocap_cube_rgb_sources=measurements.tag_sources, mocap_cube_rgb_scores=measurements.tag_scores)
    object_arrays, object_report = tracking_layer(arrays, measurements.image_tags, calibration, table, edges)
    arrays.update(object_arrays)
    reports.update(cube_layout_prior=layout_report, cube_edges_m=edges, cube_printed_widths_m=prints,
        marker_names=arrays['raw_marker_names'], cube_report=cube_report, mocap_cube_report=cube_report,
        object_tracking=object_report, rgb_fusion=dict(method='Fresh decodes and bidirectional RGB patch tracking before cube PnP',
            camera_pose='mocap', camera_changed=False, timestamps_changed=False,
            counts={str(k): np.sum(measurements.tag_sources == k, axis=0).tolist() for k in range(3)}))
    return arrays, reports
