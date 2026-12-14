"""Global Neon CAD/camera poses from the measured three-marker left mount.

Measured Motive ``Marker`` positions and explicitly selected reconstructed
``Rigid Body Marker`` positions remain distinct, including their gap coverage.
"""
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from utils.paths import ASSETS_DIR


def mount_reference(directory=None):
    directory = Path(directory or ASSETS_DIR / 'neon')
    metadata = json.loads((directory / 'marker_mount.json').read_text())
    active = [m for m in metadata['mounts'] if m.get('marker_present', True)]
    if len(active) != 3:
        raise ValueError('The measured test configuration must have three active markers')
    # These positions already include the measured hinge-to-clamp placement.
    points = np.asarray([m['ball_center_neon_local_m'] for m in active], float)
    if np.linalg.svd(points-points.mean(axis=0), compute_uv=False)[1] < .005:
        raise ValueError('Mount reference is degenerate or poorly conditioned')
    camera = json.loads((directory / 'geometry.json').read_text())['camera_reference']
    cad_camera = np.eye(4)
    cad_camera[:3, :3] = camera['rotation_cad_from_opencv']
    cad_camera[:3, 3] = camera['position_cad_m']
    return [int(m['marker']) for m in active], points, cad_camera


def rigid_pose(source, target):
    """Proper rigid transform, without scale changes or temporal alignment."""
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source-a).T @ (target-b))
    correction = np.diag([1., 1., np.linalg.det(vt.T @ u.T)])
    rotation = vt.T @ correction @ u.T
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, b-rotation@a
    residual = np.linalg.norm(source@rotation.T+pose[:3, 3]-target, axis=1)
    return pose, residual


def reconstruct_marker_poses(observed, names, *, directory=None, max_residual_m=.003,
                             point_group='Marker'):
    """Freeze a geometry-validated label mapping; leave every unsupported row NaN.

    ``observed`` is the selected XYZ array in the global Motive frame,
    metres, on the authoritative aligned timeline. All three measured positions
    are required for an unconstrained pose. No IMU, head/face fit, interpolation,
    tag update or motion-lag fit supplies missing data. With the explicit
    ``point_group='Rigid Body Marker'`` option these are Motive-reconstructed
    points, never claimed as direct observations.
    """
    observed = np.asarray(observed, float)
    if point_group not in ('Marker', 'Rigid Body Marker'):
        raise ValueError('Specify measured Marker or reconstructed Rigid Body Marker explicitly')
    if observed.ndim != 3 or observed.shape[1:] != (3, 3) or len(names) != 3 or len(set(names)) != 3:
        raise ValueError('Need three unique measured marker tracks, shape (frames, 3, 3)')
    ids, reference, cad_camera = mount_reference(directory)
    complete = np.isfinite(observed).all(axis=(1, 2))
    if complete.sum() < 3:
        raise ValueError('Need at least three complete measured marker frames to validate identities')
    pairs = np.array([[0, 1], [0, 2], [1, 2]])
    measured_edges = np.nanmedian(np.linalg.norm(
        observed[complete][:, pairs[:, 0]]-observed[complete][:, pairs[:, 1]], axis=-1), axis=0)
    candidates = []
    for order in permutations(range(3)):
        points = reference[list(order)]
        edges = np.linalg.norm(points[pairs[:, 0]]-points[pairs[:, 1]], axis=-1)
        candidates.append((float(np.sqrt(np.mean((edges-measured_edges)**2))), order))
    candidates.sort()
    score, order = candidates[0]
    if score > .002 or candidates[1][0]-score < .001:
        raise ValueError(f'Marker/CAD triangle identity mismatch or ambiguity: best={score*1000:.3f} mm, runner-up={candidates[1][0]*1000:.3f} mm')
    source = reference[list(order)]
    n = len(observed)
    poses = np.full((n, 4, 4), np.nan)
    residuals = np.full((n, 3), np.nan)
    accepted = np.zeros(n, bool)
    for row in np.flatnonzero(complete):
        target = observed[row]
        if np.linalg.svd(target-target.mean(axis=0), compute_uv=False)[1] < .005:
            continue
        pose, residual = rigid_pose(source, target)
        residuals[row] = residual
        if residual.max() <= max_residual_m:
            poses[row] = pose
            accepted[row] = True
    report = {
        'method': ('Measured' if point_group == 'Marker' else 'Motive-reconstructed')+' three-marker left mount, fixed CAD registration, rigid SE(3) fit',
        'marker_mapping': {str(name): ids[index] for name, index in zip(names, order)},
        'active_cad_marker_ids': ids,
        'position_group': point_group,
        'measured_positions': point_group == 'Marker',
        'marker_edge_median_m': measured_edges.tolist(),
        'mapping_edge_rms_m': score,
        'mapping_runner_up_edge_rms_m': candidates[1][0],
        'frames': n, 'complete_position_frames': int(complete.sum()),
        'accepted_frames': int(accepted.sum()), 'coverage': float(accepted.mean()),
        'missing_marker_frames': int((~complete).sum()),
        'rejected_geometry_frames': int((complete & ~accepted).sum()),
        'max_per_marker_residual_m': max_residual_m,
        'fit_residual_scope': 'In-sample rigidity check; not independent camera or mount accuracy',
        'camera_reference': 'Nominal CAD lens opening and manufacturer camera/IMU transform, not a measured worn optical calibration',
        'world_frame': 'Source Motive global frame, metres; no additional registration',
        'motion_lag_applied_s': 0., 'missing_pose_policy': 'NaN; no gap filling',
    }
    return {'mocap_glasses': poses, 'mocap_camera': poses @ cad_camera,
            'mocap_marker_valid': np.isfinite(observed).all(axis=-1),
            'mocap_pose_valid': accepted, 'mocap_marker_fit_residual_m': residuals,
            'mocap_raw_markers': observed.copy()}, report


def finalize_mounted_motion(mounted, measured_points, raw_names, raw_points, timestamps, mapping, *, measured_valid):
    """Keep geometry-validated Motive poses and bridge unsupported intervals."""
    from utils.smplx.glass_head import continuous_head_marker_bridge, marker_supported_gap_poses

    ids, reference, cad_camera = mount_reference()
    local = np.array([reference[ids.index(mapping[name])] for name in mapping])
    original = mounted['mocap_glasses']
    original_camera = mounted['mocap_camera']
    complete = np.isfinite(measured_points).all(axis=(1, 2))
    motive_valid = np.isfinite(original).all(axis=(1, 2)) & np.isfinite(original_camera).all(axis=(1, 2))
    rejected_geometry = complete & ~measured_valid
    supported = complete & measured_valid & motive_valid
    bridge_report = {'gaps': [], 'scope': 'All mounted poses supported; no gap estimates required'}
    if supported.all():
        poses = original.copy()
        source = np.full(len(poses), 3, np.uint8)
    else:
        columns = []
        for label in ('HeadTop', 'HeadFront', 'HeadSide'):
            candidates = [i for i, name in enumerate(raw_names) if name.rsplit(':', 1)[-1] == label]
            if len(candidates) != 1:
                raise ValueError(f'Raw-head gap policy requires one unambiguous {label} track')
            columns.append(candidates[0])
        bridge, bridge_report = continuous_head_marker_bridge(original, supported, raw_points[:, columns], timestamps)
        # A rejected triangle cannot tell us which of its individual markers to trust.
        usable_points = measured_points.copy()
        usable_points[complete & ~supported] = np.nan
        poses, source = marker_supported_gap_poses(original, usable_points, local, bridge)
    camera = original_camera.copy()
    camera[~supported] = poses[~supported] @ cad_camera
    updates = dict(motive_glasses_original=original.copy(), motive_camera_original=original_camera.copy(),
        mocap_glasses=poses, mocap_camera=camera, mocap_pose_source_code=source,
        mocap_pose_valid=np.isfinite(poses).all(axis=(1, 2)))
    report = dict(method='Geometry-validated mounted-marker reference plus raw-head-marker gap estimates',
        counts={str(k): int(np.sum(source == k)) for k in range(5)},
        rejected_complete_geometry_rows=np.flatnonzero(rejected_geometry).tolist(),
        geometry_valid_rows_without_motive_pose=np.flatnonzero(complete & measured_valid & ~motive_valid).tolist(),
        full_supported_glasses_unchanged=True, continuous_head_prior=bridge_report,
        source_codes={'3': 'geometry-validated original glasses', '2': 'two-marker + raw-head estimate',
                      '1': 'one-marker + raw-head estimate', '4': 'raw-head estimate without usable mount pose',
                      '0': 'missing'},
        body_used=False, visual_camera_used=False, native_imu_changed=False, timestamps_changed=False)
    return updates, report
