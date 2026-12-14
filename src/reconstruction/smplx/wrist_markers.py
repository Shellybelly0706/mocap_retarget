"""Estimated wrist orientation from explicitly identified palm/wrist markers."""
import numpy as np
from scipy.spatial.transform import Rotation


def two_bone_target(shoulder,elbow,wrist,target):
    """Reach toward a palm-derived wrist target without stretching arm bones."""
    first=np.linalg.norm(elbow-shoulder);second=np.linalg.norm(wrist-elbow)
    direction=target-shoulder;distance=np.linalg.norm(direction)
    if distance<1e-8:return elbow.copy(),wrist.copy()
    direction/=distance;distance=np.clip(distance,abs(first-second)+1e-6,first+second-1e-6)
    along=(first*first-second*second+distance*distance)/(2*distance)
    height=np.sqrt(max(first*first-along*along,0.))
    bend=elbow-shoulder; bend-=direction*(bend@direction)
    if np.linalg.norm(bend)<1e-8:
        bend=np.cross(direction,np.eye(3)[np.argmin(abs(direction))])
    bend/=np.linalg.norm(bend)
    return shoulder+along*direction+height*bend,shoulder+distance*direction


def align_wrist_orientations(body_pose,root,trans,rest_vertices,rest_joints,parents,
                            faces,layout,observations,rows):
    from reconstruction.smplx.kinematics import global_joint_motion,_rotations_aligning_vectors
    pose=np.zeros((len(body_pose),55,3));pose[:,0]=root;pose[:,1:22]=body_pose.reshape(-1,21,3)
    positions,rotations=global_joint_motion(pose,rest_joints,parents,trans)
    semantics=layout['layout_metadata']['semantic_label_map']
    vertices={k:v for group in layout['markersets'] for k,v in group['indices'].items()}
    offsets={k:group['distance_from_skin'] for group in layout['markersets'] for k in group['indices']}
    output=body_pose.reshape(-1,21,3).copy();used=np.zeros((len(pose),2),bool);reports={}
    for side,(prefix,wrist) in enumerate((('L',20),('R',21))):
        wanted=[prefix+s for s in ('HandIn','HandOut','WristIn','WristOut')]
        labels=[next(k for k,v in semantics.items() if v==name) for name in wanted]
        reference=[]
        for label in labels:
            vertex=vertices[label];tri=rest_vertices[faces[np.any(faces==vertex,axis=1)]]
            normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]).sum(axis=0);normal/=np.linalg.norm(normal)
            reference.append(rest_vertices[vertex]+offsets[label]*normal-rest_joints[wrist])
        reference=np.array(reference);cols=[observations.labels.index(k) for k in labels]
        measured=observations.positions[rows][:,cols];valid=observations.valid[rows][:,cols]
        before=[];after=[];angles=[];reach=[];wrist_changes=[]
        weights=np.array([2.,2.,.5,.5])
        for i in range(len(pose)):
            good=valid[i]
            if good.sum()<3:continue
            source=reference[good];target=measured[i,good]
            w=weights[good];a=np.average(source,axis=0,weights=w);b=np.average(target,axis=0,weights=w)
            u,_,vt=np.linalg.svd(((source-a)*w[:,None]).T@(target-b))
            rotation=vt.T@u.T
            if np.linalg.det(rotation)<0:vt[-1]*=-1;rotation=vt.T@u.T
            desired=b-rotation@a
            shoulder,elbow=(16,18) if side==0 else (17,19)
            s,e,p=positions[i,[shoulder,elbow,wrist]]
            new_elbow,new_wrist=two_bone_target(s,e,p,desired)
            def align(first,second):
                first=first/np.linalg.norm(first);second=second/np.linalg.norm(second)
                return _rotations_aligning_vectors(first[None],second[None])[0]
            upper=align(e-s,new_elbow-s)@rotations[i,shoulder]
            lower=align(p-e,new_wrist-new_elbow)@rotations[i,elbow]
            output[i,shoulder-1]=Rotation.from_matrix(rotations[i,int(parents[shoulder])].T@upper).as_rotvec()
            output[i,elbow-1]=Rotation.from_matrix(upper.T@lower).as_rotvec()
            output[i,wrist-1]=Rotation.from_matrix(lower.T@rotation).as_rotvec()
            old=source@rotations[i,wrist].T+positions[i,wrist]
            new=source@rotation.T+new_wrist
            error=np.linalg.norm(new-measured[i,good],axis=-1)
            reach.append(np.linalg.norm(desired-new_wrist));wrist_changes.append(np.linalg.norm(new_wrist-p))
            before.extend(np.linalg.norm(old-measured[i,good],axis=-1));after.extend(error)
            angles.append(np.degrees(Rotation.from_matrix(rotation@rotations[i,wrist].T).magnitude()));used[i,side]=True
        def stats(v):
            return {'median':float(np.median(v)),'p95':float(np.quantile(v,.95))} if len(v) else {}
        reports[prefix]={'raw_labels':labels,'fitted_frames':int(used[:,side].sum()),
            'before_residual_mm':stats(np.array(before)*1000),'after_residual_mm':stats(np.array(after)*1000),
            'orientation_change_deg':stats(angles),'wrist_centre_change_mm':stats(np.array(wrist_changes)*1000),
            'unreachable_target_projection_mm':stats(np.array(reach)*1000)}
    return output.reshape(-1,63),used,{'method':'Weighted palm/wrist rigid fit with 1 cm surface standoff, followed by fixed-length two-bone arm IK',
        'per_hand':reports,'source_body_pose_changed':False,'wrist_centres_adjusted_with_fixed_arm_lengths':True,
        'root_translation_shape_torso_and_head_changed':False,'derived_layer_changes':'Shoulder, elbow and wrist rotations only; original pose_body preserved',
        'scope':'Estimated palm trajectory and arm IK from nominal attachments, not independent pose ground truth',
        'motion_lag_applied_s':0.}
