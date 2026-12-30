"""Fit SMPL-X on exact global-time-paired source rows and export world meshes."""
from dataclasses import asdict,replace
import csv
import json
from pathlib import Path

import numpy as np

from common.paths import ASSETS_DIR, DATA_DIR
from preprocessing.alignment.recording import file_sha256
from common.rigid import rigid_pose


def shape_refinement_settings():
    """Body and attachment calibration used by the verified 1210/3 hand fit."""
    from reconstruction.smplx.torch_fitting import FitSettings
    return FitSettings(batch_size=64, overlap=8, fit_shape=True, learning_rate=.003,
                       latent_weight=.3, shape_weight=1., head_weight=20., temporal_weight=.001,
                       calibration_frames=24, calibration_iterations=300, pose_iterations=250,
                       polish_iterations=30, marker_calibration_rounds=1, marker_radius_m=.03)


def fit_aligned_body(session, c3d, output, *, device='auto', settings=None, glass_result=None, head_reference=None,warm_start=None,marker_offset_m=.01,finger_layout=None):
    import torch
    from preprocessing.markers.layout_io import atomic_json_write
    from reconstruction.smplx.torch_data import prepare_observations
    from reconstruction.smplx.torch_fitting import FitSettings, SurfaceMarkerModel, fit_marker_sequence, select_device
    from reconstruction.smplx.models import SMPLX_TO_MUJOCO
    from reconstruction.smplx.vposer import VPoserPrior
    from preprocessing.optitrack.csv import load_csv_export
    from preprocessing.optitrack.c3d import load_c3d

    session, c3d, output = map(Path, (session, c3d, output))
    if output.exists():
        raise FileExistsError(output)
    alignment = json.loads((session/'alignment.json').read_text())
    if (session/'INCOMPLETE').exists():
        raise ValueError('Incomplete global-time preprocessing')
    for source in alignment['sources'].values():
        if file_sha256(Path(source['path'])) != source['sha256']:
            raise ValueError('Alignment source changed')
    mapping = list(csv.DictReader((session/'frame_alignment.csv').open()))
    rows = np.array([int(r['mocap_source_row']) for r in mapping])
    motion = load_c3d(c3d)
    labels = {n.rsplit(':', 1)[-1] for n in motion.labels if n.startswith('Skeleton_Wen:')}
    reference = ASSETS_DIR/'avatar/smplx/marker_layout/Zixuan_upper_25/marker_layout.json'
    layout = json.loads(reference.read_text())
    # Reuse known anatomical label seeds only. Unknown custom/finger markers
    # never acquire an automatic anatomical identity.
    for group in layout['markersets']:
        group['indices'] = {k:v for k,v in group['indices'].items() if k in labels}
    selected = {k for g in layout['markersets'] for k in g['indices']}
    # Current explicit user anatomy; hairline height remains subject-specific.
    # Soft scalp preferences must not force unnatural neck/torso compensation.
    rules={'HeadTop':{'region':'crown','surface_tolerance_m':.005},
        'HeadFront':{'region':'forehead_midline_hairline','midline_x_m':0.,'surface_tolerance_m':.005,'hairline_height':'estimated from this subject'},
        'HeadSide':{'region':'right_scalp','surface_tolerance_m':.005}}
    layout['anatomical_constraints']={k:v for k,v in rules.items() if k in selected}
    head_indices={k:v for g in layout['markersets'] for k,v in g['indices'].items() if k in rules}
    for group in layout['markersets']:
        group['indices']={k:v for k,v in group['indices'].items() if k not in rules}
    layout['markersets'].append({'type':'body','distance_from_skin':.001,'indices':head_indices})
    layout['provenance'] = {'reference': str(reference), 'reference_sha256': file_sha256(reference),
        'policy': 'Known anatomical label seeds reused; attachments fitted per take. Custom and unmapped finger markers excluded.'}
    if finger_layout is not None:
        finger_layout=Path(finger_layout)
        fingers=json.loads(finger_layout.read_text())
        groups=[g for g in fingers['markersets'] if g['type'] in ('finger_left','finger_right')]
        if not groups:raise ValueError('Explicit finger layout has no left/right finger groups')
        for group in groups:
            if not set(group['indices']).issubset(labels):raise ValueError('Requested finger labels are absent from this take')
            if set(group['indices'])&selected:raise ValueError('Finger mapping duplicates a body marker label')
            layout['markersets'].append(group)
        layout['finger_mapping']={'layout':str(finger_layout.resolve()),'sha256':file_sha256(finger_layout),
            'status':'User-authorized trial of previous mapping; inspect for anatomical consistency',
            'markers':{k:v for g in groups for k,v in g['indices'].items()}}
    from reconstruction.smplx.marker_offsets import with_marker_standoff
    layout=with_marker_standoff(layout,marker_offset_m)
    output.mkdir(parents=True)
    (output/'INCOMPLETE').write_text('SMPL-X fit in progress\n')
    atomic_json_write(output/'marker_layout.json', layout)
    obs = prepare_observations(c3d, output/'marker_layout.json', subject_prefix='Skeleton_Wen',
                               source_up='z', source_rows=rows)
    csv_motion = load_csv_export(session/'mocap_aligned.csv')
    names, points = csv_motion.point_groups['Marker']
    common = [n for n in obs.all_labels if n in names and n.startswith('Skeleton_Wen:')]
    if len(common) < 3:
        raise ValueError('Need matching measured C3D/CSV body labels')
    a = obs.all_positions[:, [obs.all_labels.index(n) for n in common]] @ SMPLX_TO_MUJOCO.T
    b = points[:, [names.index(n) for n in common]]
    valid = np.isfinite(a).all(axis=-1) & np.isfinite(b).all(axis=-1)
    registration, residual = rigid_pose(a[valid], b[valid])
    if np.median(residual) > .001 or np.quantile(residual, .95) > .005:
        raise ValueError('C3D/CSV same-row world registration failed; check source take and row IDs')
    glass_constraint=None
    if glass_result is not None:
        if head_reference is None:raise ValueError('A reference fitted body cache is required for the initial anatomical shape')
        from reconstruction.smplx.glass_head import prepare_glass_head
        stamps=np.array([int(r['timestamp_ns']) for r in mapping])
        glass_constraint=prepare_glass_head(glass_result,head_reference,stamps,registration)
        obs=replace(obs,head_glasses=glass_constraint)
    settings = settings or (FitSettings(batch_size=64,overlap=8,fit_shape=False,learning_rate=.003,
        latent_weight=.3,head_weight=20.,temporal_weight=.001,
        calibration_iterations=120,pose_iterations=250,polish_iterations=30,marker_calibration_rounds=0)
        if warm_start else FitSettings(batch_size=64, overlap=8, fit_shape=True))
    settings.validate()
    chosen = select_device(device)
    model_path = ASSETS_DIR/'avatar/smplx/SMPLX_NEUTRAL.npz'
    prior = VPoserPrior(DATA_DIR/'priors/vposer/V02_05', chosen)
    model = SurfaceMarkerModel(model_path, prior, obs, settings, chosen)
    model.checkpoint_path=output/'pose_checkpoint.npz'
    if warm_start:
        with np.load(warm_start) as warm:model.warm_start=dict(warm)
    report = {**obs.report, **prior.provenance, 'model_sha256':file_sha256(model_path),
        'alignment':str(session.resolve()), 'alignment_sha256':file_sha256(session/'frame_alignment.csv'),
        'source_c3d':str(c3d.resolve()), 'settings':asdict(settings),
        'C3D_to_Motive_global':registration.tolist(), 'C3D_CSV_registration_p95_m':float(np.quantile(residual,.95)),
        'clock_policy':'Exact globally aligned Motive source rows; no interpolation or fitted lag',
        'glasses_attachment':'No glasses constraint in the initial body fit',
        'marker_standoff':layout['marker_standoff'],
        'fit_completed':False}
    if warm_start:report['warm_start']=str(Path(warm_start).resolve())
    if finger_layout is not None:report['finger_mapping']=layout['finger_mapping']
    if glass_constraint is not None:
        report['glass_head_supervision'] = glass_constraint.report
        report['glasses_attachment'] = 'Head fitted to per-take calibrated glasses. Body never drives glasses.'
    atomic_json_write(output/'fitting_report.json', report)
    result, diagnostics = fit_marker_sequence(model, obs, settings)
    result.update(timestamp_ns=np.array([int(r['timestamp_ns']) for r in mapping]),
                  source_video_frames=np.array([int(r['neon_source_frame']) for r in mapping]),
                  source_c3d_sha256=file_sha256(c3d), model_sha256=file_sha256(model_path))
    np.savez_compressed(output/'smplx_fit.npz', **result)
    vertices, joints = [], []
    def tensor(x):
        return torch.as_tensor(x, device=chosen, dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, len(rows), settings.batch_size):
            sl = slice(start, start+settings.batch_size)
            hand = result['pose_hand'][sl].reshape(-1, 2, 45)-model.hand_mean.cpu().numpy()[None]
            _, _, _, body = model(tensor(result['vposer_latent'][sl]), tensor(result['root_orient'][sl]),
                tensor(result['trans'][sl]), tensor(result['betas'][None]), tensor(hand),
                tensor(result['vposer_head_correction'][sl].reshape(-1,2,3)))
            for dest, value in ((vertices,body.vertices), (joints,body.joints[:,:55])):
                world = value.cpu().numpy() @ SMPLX_TO_MUJOCO.T
                world = world @ registration[:3,:3].T+registration[:3,3]
                dest.append(world.astype(np.float32))
    from reconstruction.smplx.anatomy import neutral_upper_body_faces
    head_poses=np.tile(np.eye(4),(len(rows),1,1))
    head_poses[:,:3,3]=np.concatenate(joints)[:,15]
    head_poses[:,:3,:3]=np.einsum('ab,nbc->nac',registration[:3,:3]@SMPLX_TO_MUJOCO,result['head_rotation_fit'])
    np.savez_compressed(output/'body_global.npz', vertices=np.concatenate(vertices),
        joints=np.concatenate(joints), faces=neutral_upper_body_faces(model.body.faces).astype(np.int32),
        upper_body_only=True, gender='neutral',
        head_pose_world=head_poses,
        timestamp_ns=result['timestamp_ns'], source_video_frames=result['source_video_frames'],
        source_sample_rows=rows, observed_marker_valid=obs.valid,
        C3D_to_Motive_global=registration)
    report.update(diagnostics, fit_completed=True, fitted_frames=len(rows), body_global=str((output/'body_global.npz').resolve()),
        limitations=['Upper body is marker-fitted; unobserved legs fixed and fingers neutral.',
          'Shape and skin attachments are fitted estimates; in-sample marker errors are not independent body accuracy.',
          'No body-to-glasses face attachment or optical calibration is inferred.'])
    atomic_json_write(output/'fitting_report.json', report)
    (output/'INCOMPLETE').unlink()
    return report
