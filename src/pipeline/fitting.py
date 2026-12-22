"""Body and hand fitting on an authoritative recording timeline."""
import numpy as np


def _check_body_timeline(body_mesh, measurements):
    with np.load(body_mesh) as cached:
        if (not np.array_equal(cached['timestamp_ns'], measurements.timestamps)
                or not np.array_equal(cached['source_video_frames'], measurements.frames)):
            raise ValueError('Body cache does not match the authoritative source timeline')


def eye_alignment(body_mesh, arrays):
    """Report vertical eye-midpoint error on geometry-supported glasses frames."""
    with np.load(body_mesh) as mesh:
        if not np.array_equal(mesh['timestamp_ns'], arrays['timestamp_ns']) or not np.array_equal(
                mesh['source_video_frames'], arrays['source_video_frames']):
            raise ValueError('Body/glasses timelines differ')
        eye_midpoints = mesh['joints'][:, [23, 24]].mean(axis=1)
    poses = arrays['mocap_glasses']
    valid = (arrays['mocap_pose_source_code'] == 3) & np.isfinite(poses).all(axis=(1, 2))
    valid &= np.isfinite(eye_midpoints).all(axis=1)
    local = np.einsum('nji,nj->ni', poses[valid, :3, :3], eye_midpoints[valid] - poses[valid, :3, 3])
    from reconstruction.smplx.glass_head import EYE_MIDPOINT_HEIGHT_M
    error = np.abs(local[:, 1] - EYE_MIDPOINT_HEIGHT_M) * 1000
    return dict(tracked_frames=int(valid.sum()), target_height_m=EYE_MIDPOINT_HEIGHT_M,
                median_vertical_error_mm=float(np.median(error)) if len(error) else None,
                p95_vertical_error_mm=float(np.percentile(error, 95)) if len(error) else None,
                scope='Fitted anatomical eye midpoint in Neon CAD coordinates on supported mount frames')


def _fit_body(session, c3d, destination, device, hand_layout, arrays):
    from reconstruction.smplx.aligned import fit_aligned_body, shape_refinement_settings

    body = destination / 'body'
    print('Fitting the aligned SMPL-X body', flush=True)
    fit_aligned_body(session, c3d, body, device=device)
    guided = destination / 'body_glasses'
    print('Refining the fitted head against the tracked glasses', flush=True)
    fit_aligned_body(session, c3d, guided, device=device, glass_result=(session, arrays),
                     head_reference=body/'body_global.npz', warm_start=body/'smplx_fit.npz')
    body = destination / 'body_shape'
    print('Refining subject shape and marker attachments with glasses supervision', flush=True)
    fit_aligned_body(session, c3d, body, device=device, settings=shape_refinement_settings(),
                     glass_result=(session, arrays), head_reference=guided/'body_global.npz',
                     warm_start=guided/'smplx_fit.npz')
    if hand_layout is not None:
        from reconstruction.smplx.aligned_hands import reconstruct_aligned_hands

        hands = destination / 'hands'
        print('Reconstructing hands from the explicit marker layout', flush=True)
        reconstruct_aligned_hands(body, c3d, hand_layout, hands, device=device)
        body = hands
    mesh = body / 'body_global.npz'
    from common.reporting import write_json
    write_json(body / 'eye_alignment.json', eye_alignment(mesh, arrays))
    return mesh
