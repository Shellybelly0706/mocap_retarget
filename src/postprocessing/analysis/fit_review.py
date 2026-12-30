"""Verify the shared fit profile and report errors on measured hand markers."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pipeline.fitting import eye_alignment
from postprocessing.analysis.fingertip_standoff import load_fingertip_standoff
from reconstruction.smplx.aligned import shape_refinement_settings
from reconstruction.smplx.aligned_hands import MAX_HAND_GAP_FRAMES, aligned_hand_settings
from reconstruction.smplx.arm_refinement import ARM_REFINEMENT_ITERATIONS
from preprocessing.markers.gap_filling import GapFillSettings
from reconstruction.smplx.marker_offsets import MARKER_STANDOFF_M


def marker_errors(fit):
    errors = 1000 * np.linalg.norm(fit['staged_hand_model_marker_positions'] -
                                   fit['staged_hand_observed_positions'], axis=-1)
    observed = fit['staged_hand_observed_valid'] & np.isfinite(errors)
    semantics = fit['staged_hand_marker_semantics'].astype(str)
    result = {}
    for side, prefix in [('left', 'L'), ('right', 'R')]:
        use = observed & np.char.startswith(semantics, prefix)[None, :]
        values = errors[use]
        result[side] = dict(samples=int(use.sum()), median_mm=float(np.median(values)) if values.size else None,
                            p95_mm=float(np.percentile(values, 95)) if values.size else None)
    return result


def calibrated_head_review(mesh_path, body, report, arrays, checks):
    """Check that the two fits and saved replay used one trajectory. Measure fit in 3-D."""
    from common.camera.mount import camera_reference
    from common.reporting import stats
    from preprocessing.head_markers import head_frames, head_tracks

    glasses = arrays['calibrated_glasses']
    valid = arrays['wear_head_valid']
    warning = arrays['wear_head_geometry_warning']
    vision = report['vision_calibration']
    digest = hashlib.sha256(glasses.tobytes()).hexdigest()
    world_head, supported = head_frames(head_tracks(arrays['raw_marker_names'], arrays['raw_markers']))
    checks['fixed_wear_transform'] = bool(
        valid.any() and np.array_equal(valid, supported)
        and np.allclose(world_head @ vision['T_head_from_glasses'], glasses, rtol=0, atol=1e-10, equal_nan=True)
        and np.array_equal(np.isfinite(glasses).all(axis=(1, 2)), valid)
        and int(warning.sum()) == vision['head_geometry']['warning_rows'])
    checks['calibrated_camera'] = bool(
        report['default_camera_pose'] == 'vision_calibration'
        and report['default_camera_pose'] in report['available_camera_modes']
        and np.allclose(glasses @ camera_reference(), arrays['calibrated_camera'],
                        rtol=0, atol=1e-10, equal_nan=True))

    def matches(fit):
        target = fit.get('glass_head_supervision') or {}
        return bool(fit.get('fit_completed') and target.get('trajectory') == 'calibrated_glasses'
                    and target.get('glasses_sha256') == digest
                    and target.get('supported_frames') == int((valid & ~warning).sum())
                    and target.get('estimated_prior_frames') == int((valid & warning).sum())
                    and target.get('excluded_frames') == int((~valid).sum()))

    checks['final_glasses_trajectory'] = vision.get('glasses_sha256') == digest and matches(body)
    root = mesh_path.parent.parent
    for stage in ('body_glasses', 'body_shape'):
        path = root/stage/'fitting_report.json'
        checks[stage + '_trajectory'] = path.is_file() and matches(json.loads(path.read_text()))
        if checks[stage + '_trajectory']:
            with np.load(path.parent/'body_global.npz') as mesh:
                checks[stage + '_trajectory'] = all(np.array_equal(mesh[key], arrays[key])
                                                     for key in ('timestamp_ns', 'source_video_frames'))

    target = body['glass_head_supervision']
    with np.load(mesh_path) as mesh:
        heads = mesh['head_pose_world']
        nose = mesh['vertices'][:, target['bridge_vertices']]
        surface = np.einsum('nic,i->nc', nose, target['bridge_weights'])
    if body.get('hand_reconstruction') and checks['body_shape_trajectory']:
        with np.load(root/'body_shape/body_global.npz') as shaped:
            checks['head_preserved_after_hands'] = np.array_equal(shaped['head_pose_world'], heads)

    # Same nasal landmark and forward clearance as the SMPL-X objective.
    bridge = glasses[:, :3, 3] + glasses[:, :3, :3] @ target['cad_bridge_m']
    distance = np.linalg.norm(surface + .014 * heads[:, :3, 2] - bridge, axis=1) * 1000
    rotation = heads[:, :3, :3].transpose(0, 2, 1) @ glasses[:, :3, :3]
    angle = np.degrees(np.arccos(np.clip((rotation.trace(axis1=1, axis2=2) - 1) / 2, -1, 1)))
    checks['finite_head_alignment'] = bool(valid.any() and np.isfinite(distance[valid]).all()
                                           and np.isfinite(angle[valid]).all())

    def summarize(values):
        rows = np.flatnonzero(valid & np.isfinite(values))
        summary = stats(values[rows])
        if len(rows):
            worst = int(rows[values[rows].argmax()])
            summary.update(maximum=float(values[worst]), worst_row=worst,
                           worst_source_frame=int(arrays['source_video_frames'][worst]))
        return summary

    return dict(glasses_sha256=digest, registration_rows=vision['registration_rows'],
                geometry_warning_rows=int(warning.sum()), bridge_error_mm=summarize(distance),
                head_angle_deg=summarize(angle), scope='In-sample anatomical constraints on the final mesh')


def check_fit(scene):
    scene = Path(scene)
    report = json.loads((scene / 'report.json').read_text())
    if not report.get('body_mesh'):
        raise ValueError('This recording has no fitted body mesh')
    mesh_path = Path(report['body_mesh'])
    body = json.loads((mesh_path.parent / 'fitting_report.json').read_text())
    settings = asdict(shape_refinement_settings())
    # Finger PCA settings only affect body passes that optimize fingers.
    if not body['settings'].get('optimize_fingers'):
        settings.pop('hand_pca_components', None)
    checks = dict(completed=bool(body['fit_completed']), glasses_guided=bool(body.get('glass_head_supervision')),
                  shape_and_attachments=all(body['settings'].get(k) == v for k, v in settings.items()))
    with np.load(scene / 'poses.npz') as arrays:
        results = dict(recording=report['recording'], frames=len(arrays['timestamp_ns']), checks=checks,
                       eye_alignment=eye_alignment(mesh_path, arrays))
        results['fit_profile'] = 'per_take_calibrated'
        results['calibrated_head'] = calibrated_head_review(mesh_path, body, report, arrays, checks)
        vision = report['vision_calibration']
        fit_ids = vision['fit']['source_frames']
        checks['vision_references'] = bool(
            vision['method'] == 'vision_calibration' and not vision['optical']['changed']
            and not set(fit_ids).intersection(vision['check']['source_frames'])
            and np.array_equal(arrays['wear_registration_inlier'], np.isin(arrays['source_video_frames'], fit_ids)))
        results['vision_calibration'] = dict(fit=vision['fit'], check=vision['check'])
        if 'imu_reference_used' in arrays:
            reliable = arrays['mount_reference_valid']
            reference_rows = np.flatnonzero(reliable)[:30]
            imu_rows = np.flatnonzero(arrays['imu_reference_used'])
            checks['screened_references'] = bool(
                len(imu_rows) >= 3 and np.array_equal(reference_rows, imu_rows)
                and np.all(arrays['mocap_pose_source_code'][reliable] == 3)
                and report['calibration']['mount_registration_rows'] == imu_rows.tolist()
                and report['calibration']['mount_registration_source_frames']
                == arrays['source_video_frames'][imu_rows].tolist())
            if 'kalman_head_estimate' in arrays:
                checks['kalman_reference'] = bool(
                    report['kalman_fusion']['initialization_row'] == reference_rows[0]
                    and not np.any(arrays['kalman_head_estimate'] & reliable)) if len(reference_rows) else False
            results['reference_selection'] = dict(
                reliable_direct_frames=int(reliable.sum()), imu_frames=len(imu_rows),
                first_source_frame=int(arrays['source_video_frames'][imu_rows[0]]) if len(imu_rows) else None)
        if 'heldout_table_corner_error_px' in vision:
            results['independent_table_check'] = dict(status=vision['validation_status'],
                imu_px=report.get('calibration', {}).get('heldout_table_corner_error_px'),
                calibrated_px=vision['heldout_table_corner_error_px'],
                kalman_px=report.get('kalman_fusion', {}).get('heldout_table_corner_error_px'))
    hands = body.get('hand_reconstruction')
    results['has_hand_fit'] = bool(hands)
    if hands:
        checks.update(staged_hands=hands.get('fit_completed') and hands['settings'] == asdict(aligned_hand_settings()),
                      short_gap_settings=hands['gap_filling']['settings'] == asdict(GapFillSettings(maximum_gap_frames=MAX_HAND_GAP_FRAMES)),
                      wrist_flip_repair=bool(hands['wrist_flip_repair']['enabled']),
                      wrist_association=bool(hands['wrist_marker_association']['enabled']),
                      wrist_alignment=bool(hands['wrist_marker_alignment']['enabled']),
                      arm_refinement=hands.get('arm_refinement', {}).get('iterations') == ARM_REFINEMENT_ITERATIONS)
        with np.load(mesh_path.parent / 'smplx_fit.npz') as fit, np.load(mesh_path) as mesh:
            display = SimpleNamespace(vertices=mesh['vertices'], source_frames=mesh['source_video_frames'],
                                      timestamps=mesh['timestamp_ns'])
            guides = load_fingertip_standoff(mesh_path, display)
            if guides is None:
                raise ValueError('Hand fit and replay mesh lack matching fingertip attachment data')
            distances = np.linalg.norm(guides[0] - guides[1], axis=-1)
            checks['fingertip_standoff'] = bool(distances.shape == (results['frames'], 10) and
                                                np.allclose(distances, MARKER_STANDOFF_M, atol=2e-6, rtol=0))
            results['hand_marker_errors'] = marker_errors(fit)
    return results
