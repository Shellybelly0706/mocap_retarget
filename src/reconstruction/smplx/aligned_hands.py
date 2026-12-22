"""Staged hand reconstruction on the authoritative aligned Neon/Motive rows."""
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from common.paths import SMPLX_ASSETS_DIR
from preprocessing.markers.layout_io import atomic_json_write, read_json, sha256_file
from reconstruction.smplx.marker_offsets import with_marker_standoff


MAX_HAND_GAP_FRAMES = 4


def export_aligned_body(result,reference_cache,output,*,device='auto'):
    """Export the actual staged poses through SMPL-X on the unchanged world timeline."""
    import torch,smplx
    from smplx.lbs import batch_rodrigues
    from reconstruction.smplx.models import SMPLX_TO_MUJOCO
    from reconstruction.smplx.torch_fitting import select_device
    from reconstruction.smplx.anatomy import neutral_upper_body_faces
    model_path=SMPLX_ASSETS_DIR/'SMPLX_NEUTRAL.npz'
    chosen=select_device(device);model=smplx.SMPLXLayer(str(model_path),ext='npz',gender='neutral',num_betas=len(result['betas']),use_pca=False,flat_hand_mean=True).to(chosen).eval()
    def tensor(x):return torch.as_tensor(x,device=chosen,dtype=torch.float32)
    with np.load(reference_cache) as source_cache:registration=source_cache['C3D_to_Motive_global'];heads=source_cache['head_pose_world'].copy()
    vertices=[];joints=[];native_vertices=[]
    with torch.no_grad():
        for start in range(0,len(result['trans']),128):
            sl=slice(start,start+128);count=len(result['trans'][sl])
            hand=batch_rodrigues(tensor(result['staged_hand_pose_hand'][sl]).reshape(-1,3)).reshape(count,2,15,3,3)
            body=model(betas=tensor(result['betas'][None]).expand(count,-1),
                global_orient=batch_rodrigues(tensor(result['root_orient'][sl])).reshape(count,1,3,3),
                body_pose=batch_rodrigues(tensor(result['staged_hand_pose_body'][sl]).reshape(-1,3)).reshape(count,21,3,3),
                left_hand_pose=hand[:,0],right_hand_pose=hand[:,1],transl=tensor(result['trans'][sl]))
            native_vertices.append(body.vertices.cpu().numpy())
            for dest,value in ((vertices,body.vertices),(joints,body.joints[:,:55])):
                world=(value.cpu().numpy()@SMPLX_TO_MUJOCO.T)@registration[:3,:3].T+registration[:3,3];dest.append(world.astype(np.float32))
    vertices=np.concatenate(vertices);joints=np.concatenate(joints)
    np.testing.assert_allclose(joints[:,15],heads[:,:3,3],atol=2e-6)
    np.savez_compressed(output,vertices=vertices,joints=joints,
        faces=neutral_upper_body_faces(model.faces).astype(np.int32),gender='neutral',upper_body_only=True,
        head_pose_world=heads,timestamp_ns=result['timestamp_ns'],source_video_frames=result['source_video_frames'],
        source_sample_rows=result['source_sample_rows'],observed_marker_valid=result['marker_valid'],C3D_to_Motive_global=registration)
    return np.concatenate(native_vertices)


def aligned_hand_settings(iterations=160):
    """Staged hand fit used for the verified 1210/3 replay."""
    from reconstruction.smplx.hand_reconstruction import HandFitSettings
    return HandFitSettings(iterations=iterations, polish_iterations=20, batch_size=128, overlap=16)


def reconstruct_aligned_hands(body_directory,c3d,layout,output,*,device='auto',iterations=160):
    from reconstruction.smplx.hand_reconstruction import prepare_hand_inputs,fit_staged_hands
    from preprocessing.markers.gap_filling import GapFillSettings
    body_directory,c3d,layout,output=map(Path,(body_directory,c3d,layout,output))
    if output.exists():raise FileExistsError(output)
    source_report=json.loads((body_directory/'fitting_report.json').read_text())
    session=Path(source_report['alignment']);alignment=json.loads((session/'alignment.json').read_text())
    if sha256_file(c3d)!=source_report['source_sha256']:
        raise ValueError('C3D does not match the globally aligned source body fit')
    if sha256_file(session/'frame_alignment.csv')!=source_report['alignment_sha256']:
        raise ValueError('Global frame alignment changed since the source body fit')
    for source in alignment['sources'].values():
        if sha256_file(Path(source['path']))!=source['sha256']:raise ValueError('Alignment source changed')
    output.mkdir(parents=True);(output/'INCOMPLETE').write_text('Staged hands in progress\n')
    model_path=SMPLX_ASSETS_DIR/'SMPLX_NEUTRAL.npz'
    if sha256_file(model_path)!=source_report['model_sha256']:
        raise ValueError('Neutral SMPL-X model changed since the source body fit')
    layout_configuration = with_marker_standoff(read_json(layout))
    layout_configuration['marker_standoff'].update(source_layout=str(layout.resolve()),
        source_layout_sha256=sha256_file(layout))
    effective_layout = output / 'marker_layout.json'
    atomic_json_write(effective_layout, layout_configuration)
    data=prepare_hand_inputs(body_directory/'smplx_fit.npz',c3d,effective_layout,model_path,
        subject_prefix='Skeleton_Wen',allow_provisional_layout=True,
        gap_settings=GapFillSettings(maximum_gap_frames=MAX_HAND_GAP_FRAMES),align_wrist_markers=True,resolve_wrist_exchange=True)
    settings=aligned_hand_settings(iterations)
    atomic_json_write(output/'staged_hand_report.json',{**data.report,'fit_completed':False,'settings':asdict(settings)})
    result,hand_report=fit_staged_hands(data,model_path,settings,device=device)
    from reconstruction.smplx.arm_refinement import refine_marker_arms
    result,arm_report=refine_marker_arms(result,layout_configuration,model_path,device=device)
    native=export_aligned_body(result,body_directory/'body_global.npz',output/'body_global.npz',device=device)
    # Refresh reported marker predictions from the actual final skin, not the preceding finger-only fit.
    with np.load(model_path) as archive:faces=archive['f']
    ids = data.vertex_ids
    marker_faces=np.array([faces[np.flatnonzero(np.any(faces==vertex,axis=1))[0]] for vertex in ids])
    triangles=native[:,marker_faces]
    normals=np.cross(triangles[:,:,1]-triangles[:,:,0],triangles[:,:,2]-triangles[:,:,0])
    normals/=np.linalg.norm(normals,axis=-1,keepdims=True)
    predicted = native[:, ids] + data.skin_offsets[None, :, None] * normals
    result['staged_hand_model_marker_positions']=predicted
    from reconstruction.smplx.kinematics import shaped_template_and_joints,global_joint_motion
    with np.load(model_path) as archive:
        _,rest_joints=shaped_template_and_joints(result,archive);parents=archive['kintree_table'][0].astype(int)
    pose=np.zeros((len(native),55,3));pose[:,0]=result['root_orient'];pose[:,1:22]=result['staged_hand_pose_body'].reshape(-1,21,3)
    positions,rotations=global_joint_motion(pose,rest_joints,parents,result['trans'])
    result['staged_hand_wrist_positions']=positions[:,[20,21]];result['staged_hand_wrist_rotations']=rotations[:,[20,21]]
    result['staged_hand_model_marker_local']=np.einsum('nmi,nmij->nmj',predicted-positions[:,np.array([20,21])[data.marker_sides]],rotations[:,np.array([20,21])[data.marker_sides]])
    from reconstruction.smplx.torch_data import error_statistics
    hand_report['pre_arm_refinement_observed_marker_error']=hand_report['observed_marker_error']
    hand_report['observed_marker_error']=error_statistics(predicted,data.observed_world,data.observed_valid)
    hand_report['arm_refinement']=arm_report
    np.savez_compressed(output/'smplx_fit.npz',**result)
    hand_report.update(fit_completed=True,source_pipeline='origin/zekun_test_hand_reconstruction d1dcd97cc4feed0aeacccc2f548e29e5aadc0ba8',
        adaptation='Exact aligned rows, explicit wrist-track association estimates, 1 cm standoff and joint arm/wrist refinement; no RGB correction or fitted lag')
    atomic_json_write(output/'staged_hand_report.json',hand_report)
    per_marker={label:error_statistics(result['staged_hand_model_marker_positions'][:,i:i+1],data.observed_world[:,i:i+1],data.observed_valid[:,i:i+1]) for i,label in enumerate(data.marker_labels)}
    marker_standoff = layout_configuration['marker_standoff']
    report={**source_report,'body_global':str((output/'body_global.npz').resolve()),'fit_completed':True,
        'finger_optimization_active':[True,True],'marker_standoff':marker_standoff,
        'finger_mapping':{'layout':str(layout.resolve()),'status':'user-confirmed identities; nominal estimated attachments','sha256':sha256_file(layout)},
        'hand_pose_prior':hand_report['hand_parameterization'],'hand_marker_error':hand_report['observed_marker_error'],
        'source_body_fit_marker_error':source_report['marker_error'],'marker_error':hand_report['observed_marker_error'],'per_marker_error':per_marker,
        'marker_error_scope':'Current residuals are staged-hand markers only; original source body fit is preserved separately.',
        'staged_hand_report':str((output/'staged_hand_report.json').resolve()),'hand_reconstruction':hand_report,
        'limitations':['Source torso/head/shape preserved; arm/wrist anatomy and track associations are estimates.','Sparse dorsal markers do not identify all joint angles independently.','Existing RGB/mocap camera registration error is not corrected by hand fitting.']}
    atomic_json_write(output/'fitting_report.json',report)
    (output/'INCOMPLETE').unlink();return report
