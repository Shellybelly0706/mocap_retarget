"""Joint arm/wrist refinement with fixed torso, head, shape and finger articulation."""
import numpy as np

from reconstruction.smplx.marker_offsets import MARKER_STANDOFF_M

ARM_REFINEMENT_ITERATIONS = 140
ARM_JOINTS=(16,17,18,19,20,21)


def refine_marker_arms(result,layout,model_path,*,device='auto',iterations=ARM_REFINEMENT_ITERATIONS):
    import torch,smplx,time
    from smplx.lbs import batch_rodrigues
    from reconstruction.smplx.torch_fitting import select_device
    from reconstruction.smplx.kinematics import shaped_template_and_joints
    from preprocessing.markers.wrist_association import resolve_right_wrist_exchange
    from reconstruction.smplx.torch_data import error_statistics
    started=time.monotonic();chosen=select_device(device)
    tensor=lambda value:torch.as_tensor(value,device=chosen,dtype=torch.float32)
    model=smplx.SMPLXLayer(str(model_path),ext='npz',gender='neutral',num_betas=len(result['betas']),use_pca=False,flat_hand_mean=True).to(chosen).eval().requires_grad_(False)
    arm=torch.tensor(np.array(ARM_JOINTS)-1,device=chosen)
    names=['LUArmHigh','LElbowOut','LWristOut','RUArmHigh','RElbowOut','RWristIn','RWristOut',
           'CustomMarker8','HandIn','HandOut','CustomMarker3','CustomMarker7']
    original_labels=[str(label).rsplit(':',1)[-1] for label in result['labels']]
    raw,valid,_,association=resolve_right_wrist_exchange(result['markers'],result['marker_valid'],result['labels'])
    cols=[original_labels.index(label) for label in names]
    observed=tensor(np.nan_to_num(raw[:,cols]));available=tensor(valid[:,cols])
    # Keep calibrated body attachments. New custom references use the reviewed seeds.
    seeds={k:v for group in layout['markersets'] for k,v in group['indices'].items()}
    old=list(result['latent_labels']);faces=model.faces
    attachments=[];bary=[]
    for label in names:
        if label in old:
            i=old.index(label);attachments.append(result['marker_faces'][i]);bary.append(result['marker_barycentric'][i])
        else:
            vertex=seeds[label];face=faces[np.flatnonzero(np.any(faces==vertex,axis=1))[0]]
            attachments.append(face);bary.append((face==vertex).astype(float))
    attachments=torch.tensor(np.array(attachments),device=chosen);bary=tensor(np.array(bary))
    base=tensor(result['staged_hand_pose_body']).reshape(-1,21,3)
    hands=batch_rodrigues(tensor(result['staged_hand_pose_hand']).reshape(-1,3)).reshape(-1,2,15,3,3)
    roots=batch_rodrigues(tensor(result['root_orient'])).reshape(-1,1,3,3)
    trans=tensor(result['trans']);betas=tensor(result['betas'][None]);times=tensor(result['source_relative_time_s'])
    weights=tensor([1.,1.,1.,1.,1.,1.,1.,1.,2.,2.,2.,2.])
    with np.load(model_path) as archive:
        rest,rest_joints=shaped_template_and_joints(result,archive)
    axes=[]
    for wrist,elbow,seed in ((20,18,4764),(21,19,7500)):
        forward=rest_joints[wrist]-rest_joints[elbow];forward/=np.linalg.norm(forward)
        tri=rest[faces[np.any(faces==seed,axis=1)]]
        normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]).sum(axis=0)
        normal-=forward*(normal@forward);normal/=np.linalg.norm(normal)
        lateral=np.cross(normal,forward);axes.append(np.stack((forward,normal,lateral)))
    axes=tensor(np.array(axes))
    def evaluate(pose,sl):
        n=len(pose)
        output=model(betas=betas.expand(n,-1),global_orient=roots[sl],
            body_pose=batch_rodrigues(pose.reshape(-1,3)).reshape(n,21,3,3),
            left_hand_pose=hands[sl,0],right_hand_pose=hands[sl,1],transl=trans[sl])
        triangles=output.vertices[:,attachments]
        normal=torch.nn.functional.normalize(torch.cross(triangles[:,:,1]-triangles[:,:,0],triangles[:,:,2]-triangles[:,:,0],dim=-1),dim=-1)
        predicted=(triangles*bary[None,:,:,None]).sum(dim=2) + MARKER_STANDOFF_M * normal
        return output,predicted
    accumulated=torch.zeros_like(base);total=torch.zeros((len(base),1,1),device=chosen);windows=[]
    for start in range(0,len(base),80):
        stop=min(start+112,len(base));sl=slice(start,stop);n=stop-start
        delta=torch.nn.Parameter(torch.zeros((n,6,3),device=chosen));optimizer=torch.optim.Adam([delta],lr=.012)
        with torch.no_grad():
            anchor,_=evaluate(base[sl],sl);anchor_wrist=anchor.joints[:,[20,21]].clone()
            # Wrist world rotations from the fixed source body trajectory.
            local=batch_rodrigues(base[sl].reshape(-1,3)).reshape(n,21,3,3)
            globals_=[roots[sl,0]]
            for joint in range(1,22):globals_.append(globals_[int(model.parents[joint]) ]@local[:,joint-1])
            wrist_rotation=torch.stack([globals_[20],globals_[21]],dim=1)
        for iteration in range(iterations):
            optimizer.zero_grad();pose=base[sl].clone();pose[:,arm]=base[sl][:,arm]+delta
            output,predicted=evaluate(pose,sl)
            error=torch.nn.functional.smooth_l1_loss((predicted-observed[sl])/.015,torch.zeros_like(predicted),reduction='none').sum(dim=-1)
            loss=(error*available[sl]*weights).sum()/(available[sl]*weights).sum().clamp_min(1.)
            local=batch_rodrigues(pose.reshape(-1,3)).reshape(n,21,3,3)
            globals_=[roots[sl,0]]
            for joint in range(1,22):globals_.append(globals_[int(model.parents[joint])]@local[:,joint-1])
            world_wrist=torch.stack([globals_[20],globals_[21]],dim=1)
            # Preserve the already useful global hand motion while allowing a small correction.
            loss=loss+2*((output.joints[:,[20,21]]-anchor_wrist)/.005).square().mean()
            loss=loss+2*((world_wrist-wrist_rotation)/.06).square().mean()
            wrist=pose[:,[19,20]]
            components=torch.einsum('nsi,ski->nsk',wrist,axes)
            excess=torch.relu(components.abs()-tensor(np.deg2rad([15.,30.,80.])))
            loss=loss+4*(excess/np.deg2rad(10.)).square().mean()+.2*(components[:,:,0]/np.deg2rad(30.)).square().mean()
            # A source-pose prior limits unsupported upper-arm changes.
            loss=loss+.03*(delta/.6).square().mean()
            elbow=pose[:,[17,18]]
            loss=loss+torch.relu(elbow[:,:,2].abs()-np.deg2rad(25.)).square().mean()
            dt=times[sl].diff()
            velocity=local.diff(dim=0)/dt[:,None,None,None]
            acceleration=velocity.diff(dim=0)/((dt[1:]+dt[:-1])/2)[:,None,None,None]
            loss=loss+.1*(velocity[:,arm]/8.).square().mean()+.05*(acceleration[:,arm]/100.).square().mean()
            loss.backward();optimizer.step()
        with torch.no_grad():
            pose=base[sl].clone();pose[:,arm]+=delta
            blend=torch.ones(n,device=chosen)
            if start:blend[:32]=torch.linspace(0,1,32,device=chosen)
            if stop<len(base):blend[-32:]=torch.linspace(1,0,32,device=chosen)
            accumulated[sl]+=pose*blend[:,None,None];total[sl]+=blend[:,None,None]
        windows.append({'start':start,'stop':stop,'loss':float(loss.detach())})
        print(f'Arm refinement {stop}/{len(base)} | loss {float(loss.detach()):.3f}',flush=True)
        if stop==len(base):break
    final=accumulated/total
    if not torch.isfinite(final).all():raise RuntimeError('Nonfinite arm refinement; refusing to export')
    # Do not let window blending round non-arm source values.
    final[:,[j for j in range(21) if j not in (15,16,17,18,19,20)]]=base[:,[j for j in range(21) if j not in (15,16,17,18,19,20)]]
    before=[];after=[];shifts=[]
    with torch.no_grad():
        for start in range(0,len(base),112):
            sl=slice(start,start+112);a,p=evaluate(base[sl],sl);b,q=evaluate(final[sl],sl)
            before.append(p.cpu().numpy());after.append(q.cpu().numpy());shifts.append(torch.linalg.norm(b.joints[:,[20,21]]-a.joints[:,[20,21]],dim=-1).cpu().numpy())
    observed_np=raw[:,cols];valid_np=valid[:,cols]
    statistics=lambda values:{'median':float(np.median(values)),'p95':float(np.quantile(values,.95)),'max':float(np.max(values))}
    report={'method':'Joint shoulder/elbow/wrist surface-marker fitting with soft wrist anatomy and fixed global-hand pose anchors',
        'marker_labels':names,'before_marker_error':error_statistics(np.concatenate(before),observed_np,valid_np),
        'after_marker_error':error_statistics(np.concatenate(after),observed_np,valid_np),
        'wrist_position_change_mm':statistics(np.concatenate(shifts)*1000),
        'windows':windows,'iterations':iterations,'elapsed_s':time.monotonic()-started,'wrist_marker_association':association,
        'finger_articulation_changed':False,'root_torso_head_shape_changed':False,'motion_lag_applied_s':0.,
        'scope':'Offline anatomical refinement estimate, not independently measured arm pose'}
    updated=dict(result);updated['staged_hand_pose_body_before_arm_refinement']=result['staged_hand_pose_body']
    body=np.array(result['staged_hand_pose_body'],copy=True).reshape(-1,21,3)
    body[:,np.array(ARM_JOINTS)-1]=final.cpu().numpy()[:,np.array(ARM_JOINTS)-1]
    updated['staged_hand_pose_body']=body.reshape(-1,63)
    return updated,report
