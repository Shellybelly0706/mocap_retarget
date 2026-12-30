"""Head marker geometry shared by vision calibration and sensor diagnostics."""
import numpy as np

from common.reporting import stats

HEAD = ('HeadTop', 'HeadFront', 'HeadSide')


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / norm(x)[..., None]


def head_tracks(names, points):
    columns = []
    for label in HEAD:
        matches = [i for i, name in enumerate(names) if name.rsplit(':', 1)[-1] == label]
        if len(matches) != 1:
            raise ValueError(f'Vision calibration needs one unambiguous {label} track')
        columns.append(matches[0])
    return points[:, columns]


def head_frames(head):
    """Origin at HeadTop, X toward HeadFront, XY plane through HeadSide."""
    top, front, side = head.transpose(1, 0, 2)
    edges = norm(head - np.roll(head, 1, axis=1))
    cross = np.cross(front - top, side - top)
    valid = np.isfinite(head).all(axis=(1, 2)) & (edges.min(axis=1) > .02) & (norm(cross) > .001)
    if not valid.any():
        raise ValueError('No complete nondegenerate head triangles')
    median = np.median(edges[valid], axis=0)
    valid &= np.max(np.abs(edges - median), axis=1) <= .012
    x = unit(front[valid] - top[valid])
    z = unit(cross[valid])
    result = np.full((len(head), 4, 4), np.nan)
    result[valid] = np.eye(4)
    result[valid, :3, :3] = np.stack((x, np.cross(z, x), z), axis=-1)
    result[valid, :3, 3] = top[valid]
    return result, valid


def mount_candidates(head, measured):
    """Select direct, head-consistent mount triangles over the entire take."""
    world_head, valid = head_frames(head)
    markers = measured['mocap_raw_markers']
    local = (markers - world_head[:, None, :3, 3]) @ world_head[:, :3, :3]
    eligible = valid & measured['mocap_pose_valid'] & np.isfinite(local).all(axis=(1, 2))
    # A glove can pass the three-point rigidity check far away from the head.
    near = eligible & (norm(local.mean(axis=1)) < .35)
    if near.sum() < 3:
        raise ValueError('Need at least 3 directly observed mount triangles near the head')
    reference = np.median(local[near], axis=0)
    fit = near & (norm(local-reference).max(axis=1) <= .012)
    fit &= measured['mocap_marker_fit_residual_m'].max(axis=1) <= .0015
    if fit.sum() < max(3, .30 * near.sum()):
        raise ValueError('No stable head-to-glasses registration. Check for mislabeled markers or remounting.')
    return world_head, fit


def head_geometry_check(head, valid):
    """Flag changes in the supposedly rigid head triangle without altering poses."""
    edges = norm(head - np.roll(head, 1, axis=1))
    reference = np.median(edges[valid], axis=0)
    deviation = np.max(np.abs(edges - reference), axis=1)
    threshold = .004
    suspect = valid & (deviation > threshold)
    report = dict(edge_order=['Top-Side', 'Front-Top', 'Side-Front'], reference_mm=reference*1000,
                  warning_threshold_mm=threshold*1000, warning_rows=int(suspect.sum()),
                  max_edge_change_mm=stats(deviation[valid]*1000))
    return suspect, report
