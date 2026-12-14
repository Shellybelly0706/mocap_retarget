"""Validate Motive observations against the measured glasses-marker triangle."""
from itertools import permutations

import numpy as np

from common.camera.mount import mount_reference
from common.rigid import rigid_pose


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
