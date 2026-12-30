"""Body and hand fitting on an authoritative recording timeline."""
import json
from pathlib import Path
import numpy as np


def _check_body_timeline(body_mesh, measurements):
    with np.load(body_mesh) as cached:
        if (not np.array_equal(cached['timestamp_ns'], measurements.timestamps)
                or not np.array_equal(cached['source_video_frames'], measurements.frames)):
            raise ValueError('Body cache does not match the authoritative source timeline')


def validate_reused_body(body_mesh, measurements, profile):
    """Reuse a mesh only when it was fitted to these calibrated glasses."""
    _check_body_timeline(body_mesh, measurements)
    report = Path(body_mesh).parent / 'fitting_report.json'
    target = (json.loads(report.read_text()).get('glass_head_supervision') or {}) if report.is_file() else {}
    if target.get('trajectory') != 'calibrated_glasses' or target.get('glasses_sha256') != profile['glasses_sha256']:
        raise ValueError('Glasses calibration differs from the saved body. Refit the recording from C3D.')


def eye_alignment(body_mesh, arrays):
    """Report vertical eye-midpoint error on geometry-supported glasses frames."""
    with np.load(body_mesh) as mesh:
        if not np.array_equal(mesh['timestamp_ns'], arrays['timestamp_ns']) or not np.array_equal(
                mesh['source_video_frames'], arrays['source_video_frames']):
            raise ValueError('Body/glasses timelines differ')
        eye_midpoints = mesh['joints'][:, [23, 24]].mean(axis=1)
    poses = arrays['calibrated_glasses']
    valid = arrays['wear_head_valid'] & np.isfinite(poses).all(axis=(1, 2))
    valid &= np.isfinite(eye_midpoints).all(axis=1)
    local = np.einsum('nji,nj->ni', poses[valid, :3, :3], eye_midpoints[valid] - poses[valid, :3, 3])
    from reconstruction.smplx.glass_head import EYE_MIDPOINT_HEIGHT_M
    error = np.abs(local[:, 1] - EYE_MIDPOINT_HEIGHT_M) * 1000
    return dict(tracked_frames=int(valid.sum()), target_height_m=EYE_MIDPOINT_HEIGHT_M,
                median_vertical_error_mm=float(np.median(error)) if len(error) else None,
                p95_vertical_error_mm=float(np.percentile(error, 95)) if len(error) else None,
                trajectory='calibrated_glasses',
                scope='Anatomical eye midpoint relative to the selected glasses. In-sample fit metric.')


def validate_resume(output, motive, recording, c3d, timezone):
    """Verify the raw sources and first body pass before reusing completed stages."""
    from common.paths import SMPLX_ASSETS_DIR
    from preprocessing.alignment.recording import file_sha256
    body, session = output / 'body', output / 'aligned'
    if not (output/'INCOMPLETE').is_file() or (output/'scene').exists():
        raise ValueError('Resume requires an interrupted run without an existing scene directory')
    if not (body/'fitting_report.json').is_file():
        raise ValueError('Resume requires a completed initial SMPL-X fit')
    missing = False
    for stage in ('body', 'body_glasses', 'body_shape', 'hands'):
        folder = output/stage
        if not folder.exists():
            missing = True
        elif missing or (folder/'INCOMPLETE').exists():
            raise ValueError(f'Cannot resume with an incomplete or out-of-order stage at {folder}')
    info = json.loads((body/'fitting_report.json').read_text())
    alignment = json.loads((session/'alignment.json').read_text())
    if (not info['fit_completed'] or info.get('glass_head_supervision') or not c3d
            or info['alignment_sha256'] != file_sha256(session/'frame_alignment.csv')
            or info['source_sha256'] != file_sha256(c3d)
            or info['model_sha256'] != file_sha256(SMPLX_ASSETS_DIR/'SMPLX_NEUTRAL.npz')
            or alignment['motive_timezone'] != timezone
            or any(file_sha256(Path(s['path'])) != s['sha256'] for s in alignment['sources'].values())
            or Path(alignment['sources']['motive_csv']['path']).resolve() != Path(motive).resolve()
            or Path(alignment['sources']['neon_video']['path']).parent.resolve() != Path(recording).resolve()):
        raise ValueError('Initial body does not match this raw take, alignment or model')
    return alignment


def _verified_stages(destination, arrays, hand_layout):
    """Match all saved targets and IDs before using a stage as a warm start."""
    from dataclasses import asdict
    import hashlib
    from preprocessing.alignment.recording import file_sha256
    from reconstruction.smplx.aligned import shape_refinement_settings
    from reconstruction.smplx.aligned_hands import aligned_hand_settings

    initial = json.loads((destination/'body/fitting_report.json').read_text())
    digest = hashlib.sha256(arrays['calibrated_glasses'].tobytes()).hexdigest()
    stages = set()
    for name in ('body', 'body_glasses', 'body_shape', 'hands'):
        folder = destination/name
        if not folder.exists():
            break
        info = json.loads((folder/'fitting_report.json').read_text())
        if not info['fit_completed'] or any(info[k] != initial[k] for k in (
                'alignment_sha256', 'source_sha256', 'model_sha256', 'vposer_checkpoint_sha256')):
            raise ValueError(f'Unverified fit inputs in {folder}')
        for file in ('body_global.npz', 'smplx_fit.npz'):
            with np.load(folder/file) as fit:
                if not all(np.array_equal(fit[key], arrays[key]) for key in ('timestamp_ns', 'source_video_frames')):
                    raise ValueError(f'Fit timeline mismatch in {folder}')
        if name != 'body':
            target = info.get('glass_head_supervision') or {}
            if target.get('trajectory') != 'calibrated_glasses' or target.get('glasses_sha256') != digest:
                raise ValueError(f'Per-take glasses targets changed since {folder}')
        if name == 'body_shape' and info['settings'] != asdict(shape_refinement_settings()):
            raise ValueError('Saved shape settings differ from this reconstruction')
        if name == 'hands' and (not hand_layout or info['marker_standoff']['source_layout_sha256'] != file_sha256(hand_layout)
                or info['hand_reconstruction']['settings'] != asdict(aligned_hand_settings())):
            raise ValueError('Saved hand layout or settings differ from this reconstruction')
        stages.add(name)
    return stages


def _fit_body(session, c3d, destination, device, hand_layout, arrays, *, resume_fit=False):
    from reconstruction.smplx.aligned import fit_aligned_body, shape_refinement_settings

    body = destination / 'body'
    stages = _verified_stages(destination, arrays, hand_layout) if resume_fit else set()
    if stages:
        print('Reusing verified fits on identical source rows:', sorted(stages), flush=True)
    if 'body' not in stages:
        print('Fitting the aligned SMPL-X body', flush=True)
        fit_aligned_body(session, c3d, body, device=device)
    guided = destination / 'body_glasses'
    if 'body_glasses' not in stages:
        print('Refining the fitted head against the per-take calibrated glasses', flush=True)
        fit_aligned_body(session, c3d, guided, device=device, glass_result=arrays,
                         head_reference=body/'body_global.npz', warm_start=body/'smplx_fit.npz')
    body = destination / 'body_shape'
    if 'body_shape' not in stages:
        print('Refining subject shape and marker attachments with glasses supervision', flush=True)
        fit_aligned_body(session, c3d, body, device=device, settings=shape_refinement_settings(),
                         glass_result=arrays, head_reference=guided/'body_global.npz',
                         warm_start=guided/'smplx_fit.npz')
    if hand_layout is not None:
        from reconstruction.smplx.aligned_hands import reconstruct_aligned_hands

        hands = destination / 'hands'
        if 'hands' not in stages:
            print('Reconstructing hands from the explicit marker layout', flush=True)
            reconstruct_aligned_hands(body, c3d, hand_layout, hands, device=device)
        body = hands
    mesh = body / 'body_global.npz'
    from common.reporting import write_json
    write_json(body / 'eye_alignment.json', eye_alignment(mesh, arrays))
    return mesh
