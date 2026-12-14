"""Finalize supported glasses observations and estimate missing mount poses."""
import numpy as np

from common.camera.mount import mount_reference
from reconstruction.camera.head_motion import continuous_head_marker_bridge, marker_supported_gap_poses


def finalize_mounted_motion(mounted, measured_points, raw_names, raw_points, timestamps, mapping, *, measured_valid):
    """Keep geometry-validated Motive poses and bridge unsupported intervals."""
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
