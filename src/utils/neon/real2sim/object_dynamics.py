"""Causal contact/support prior for four rigid cubes; raw PnP stays separate.

A cube at rest is fixed in the world. Nearby measured hands permit interaction;
short visual tracks update relative motion while mocap hand translation predicts
occlusion. Release enters gravity settling, then a fixed tabletop rest pose.
Contact is inferred proximity, not a measured force or finger articulation.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation

REST,INTERACTION,SETTLING=0,1,2
STATE_NAMES=('REST','INTERACTION','SETTLING')


@dataclass(frozen=True)
class ObjectDynamicsSettings:
    hand_surface_distance_m: float=.11
    release_surface_distance_m: float=.14
    contact_confirm_frames: int=2
    release_confirm_frames: int=3
    tag_position_gain: float=.5
    flow_position_gain: float=.25
    orientation_gain: float=.25
    maximum_step_m: float=.08
    gravity_m_s2: float=9.81
    rest_clearance_m: float=.00003


def _upright(rotation,table_rotation):
    direction=table_rotation.T@rotation[:,0]
    yaw=np.arctan2(direction[1],direction[0])
    return table_rotation@Rotation.from_euler('z',yaw).as_matrix()


def _support_center(rotation,edge,table):
    return float(np.sum(np.abs(table[:3,2]@rotation))*edge/2)


def _blend_rotation(before,after,gain):
    return before@Rotation.from_rotvec(gain*Rotation.from_matrix(before.T@after).as_rotvec()).as_matrix()


def hand_observations(session):
    """Use only explicitly named wrist/back-of-hand marker XYZ, not dummy fingers."""
    points=np.full((len(session.times),2,3,3),np.nan)
    for h,side in enumerate(('L','R')):
        for j,suffix in enumerate(('HandOut','WristIn','WristOut')):
            name=side+suffix
            if name in session.marker_names:points[:,h,j]=session.markers[:,session.marker_names.index(name)]
    return points


def reconstruct_object_dynamics(observed_poses,observation_valid,observation_source,hands,times,table,edges,*,settings=None,image_contact=None,image_motion=None):
    settings=settings or ObjectDynamicsSettings()
    poses=np.asarray(observed_poses,float);valid=np.asarray(observation_valid,bool)
    n,objects=valid.shape
    if poses.shape!=(n,objects,4,4) or np.asarray(hands).shape!=(n,2,3,3):raise ValueError('Object/hand frame dimensions disagree')
    if n<2 or np.any(np.diff(times)<=0):raise ValueError('Object dynamics requires increasing source times')
    if not np.isfinite(poses[0]).all():raise ValueError('Initialize all four object poses before applying support dynamics')
    normal=table[:3,2];origin=table[:3,3];output=np.empty_like(poses)
    states=np.zeros((n,objects),np.uint8);contact=np.full((n,objects),-1,np.int8)
    used=np.zeros((n,objects),bool);raw_distance=np.full((n,objects),np.nan)
    accepted=np.zeros(objects,int);releases=np.zeros(objects,int);near_count=np.zeros(objects,int);far_count=np.zeros(objects,int)
    owners=np.full(objects,-1,int);velocity=np.zeros(objects)
    anchors=[None]*objects;anchor_visual=[None]*objects;previous_hand=np.full((objects,3),np.nan)
    hand_centers=np.full((n,2,3),np.nan)
    for i in range(n):
        for h in range(2):
            good=np.isfinite(hands[i,h]).all(axis=1)
            if good.any():hand_centers[i,h]=np.median(hands[i,h,good],axis=0)
    for j in range(objects):
        output[0,j]=poses[0,j]
        output[0,j,:3,:3]=_upright(poses[0,j,:3,:3],table[:3,:3])
        height=normal@(output[0,j,:3,3]-origin)
        output[0,j,:3,3]+=normal*(edges[j]/2+settings.rest_clearance_m-height)
    for i in range(1,n):
        dt=float(times[i]-times[i-1]);before=output[i-1]
        # One nearest object per hand avoids activating every nearby cube.
        distances=np.full((2,objects),np.inf)
        for h in range(2):
            good=np.isfinite(hands[i,h]).all(axis=1)
            if good.any():
                distances[h]=np.linalg.norm(hands[i,h,good,None]-before[None,:,:3,3],axis=-1).min(axis=0)-np.asarray(edges)*np.sqrt(3)/2
        gate=distances.copy()
        if image_contact is not None:gate[:,np.asarray(image_contact[i])!=1]=np.inf
        if image_motion is not None:
            still=np.isfinite(image_motion[i])&(image_motion[i]<.3)
            gate[:,still]=np.inf
        nearest=np.argmin(gate,axis=1)
        candidates={}
        for h,j in enumerate(nearest):
            threshold=.35 if image_contact is not None else settings.hand_surface_distance_m
            if gate[h,j]<threshold:
                if j not in candidates or distances[h,j]<distances[candidates[j],j]:candidates[int(j)]=h
        for j in range(objects):
            current=before[j].copy();state=int(states[i-1,j]);owner=owners[j]
            if state==REST:
                if j in candidates:
                    near_count[j]+=1
                    if near_count[j]>=settings.contact_confirm_frames:
                        owner=owners[j]=candidates[j];state=INTERACTION;accepted[j]+=1
                        anchors[j]=current.copy()
                        anchor_visual[j]=poses[i,j].copy() if valid[i,j] else None
                        previous_hand[j]=hand_centers[i,owner]
                else:near_count[j]=0
            if state==INTERACTION:
                hand=hand_centers[i,owner]
                known=np.isfinite(hand).all()
                release_distance=distances[owner,j]
                if known and valid[i,j] and anchor_visual[j] is not None:
                    visual_center=poses[i,j,:3,3]+anchors[j][:3,3]-anchor_visual[j][:3,3]
                    good=np.isfinite(hands[i,owner]).all(axis=1)
                    release_distance=float(np.linalg.norm(hands[i,owner,good]-visual_center,axis=1).min()-edges[j]*np.sqrt(3)/2)
                if image_contact is not None and image_contact[i,j]>=0:
                    separated=image_contact[i,j]==0
                else:separated=known and release_distance>settings.release_surface_distance_m
                if separated:far_count[j]+=1
                elif known:far_count[j]=0
                if far_count[j]>=settings.release_confirm_frames:
                    state=SETTLING;releases[j]+=1;velocity[j]=0.;near_count[j]=0;far_count[j]=0
                else:
                    predicted=current[:3,3].copy()
                    if known and np.isfinite(previous_hand[j]).all():
                        step=hand-previous_hand[j]
                        if np.linalg.norm(step)<=settings.maximum_step_m:predicted+=step
                    if known:previous_hand[j]=hand
                    lookback=max(0,i-3)
                    samples=np.isfinite(hands[i,owner]).all(axis=1)&np.isfinite(hands[lookback,owner]).all(axis=1)
                    speed=float(np.linalg.norm(hands[i,owner,samples]-hands[lookback,owner,samples],axis=1).max()/(times[i]-times[lookback])) if samples.any() and i>lookback else 0.
                    moving=speed>=.04 and (image_motion is None or not np.isfinite(image_motion[i,j]) or image_motion[i,j]>=.3)
                    if not moving:predicted=current[:3,3].copy()
                    if valid[i,j] and moving and np.isfinite(poses[i,j]).all():
                        if anchor_visual[j] is None:anchor_visual[j]=poses[i,j].copy();anchors[j]=current.copy()
                        candidate=poses[i,j,:3,3]+anchors[j][:3,3]-anchor_visual[j][:3,3]
                        raw_distance[i,j]=np.linalg.norm(candidate-predicted)
                        if raw_distance[i,j]<settings.maximum_step_m:
                            gain=settings.tag_position_gain if observation_source[i,j]==1 else settings.flow_position_gain
                            predicted=(1-gain)*predicted+gain*candidate;used[i,j]=True
                        target=poses[i,j,:3,:3]@anchor_visual[j][:3,:3].T@anchors[j][:3,:3]
                        if target[:,2]@normal>0:
                            current[:3,:3]=_blend_rotation(current[:3,:3],target,settings.orientation_gain)
                    current[:3,3]=predicted
                    support=_support_center(current[:3,:3],edges[j],table)+settings.rest_clearance_m
                    height=normal@(current[:3,3]-origin)
                    if height<support:current[:3,3]+=normal*(support-height)
            if state==SETTLING:
                upright=_upright(current[:3,:3],table[:3,:3])
                current[:3,:3]=_blend_rotation(current[:3,:3],upright,min(1.,dt/.06))
                velocity[j]-=settings.gravity_m_s2*dt
                current[:3,3]+=normal*velocity[j]*dt
                support=_support_center(current[:3,:3],edges[j],table)+settings.rest_clearance_m
                height=normal@(current[:3,3]-origin)
                if height<=support:
                    current[:3,3]+=normal*(support-height);velocity[j]=0.
                    if current[:3,2]@normal>.999:
                        current[:3,:3]=upright
                        current[:3,3]+=normal*(edges[j]/2+settings.rest_clearance_m-normal@(current[:3,3]-origin))
                        state=REST;owners[j]=-1
            output[i,j]=current;states[i,j]=state;contact[i,j]=owner if state==INTERACTION else -1
    rests=states==REST
    bottom=np.full((n,objects),np.nan)
    stationary_steps=[]
    for j in range(objects):
        heights=(output[:,j,:3,3]-origin)@normal
        extent=np.sum(np.abs(np.einsum('i,nij->nj',normal,output[:,j,:3,:3])),axis=1)*edges[j]/2
        bottom[:,j]=heights-extent
        indices=(states[1:,j]==REST)&(states[:-1,j]==REST)
        stationary_steps.extend(np.linalg.norm(np.diff(output[:,j,:3,3],axis=0)[indices],axis=1).tolist())
    report=dict(method='Causal REST / inferred hand INTERACTION / gravity SETTLING; fixed support at rest',
        settings=settings.__dict__,state_names=STATE_NAMES,
        state_frames={STATE_NAMES[k]:int(np.sum(states==k)) for k in range(3)},
        interactions_per_cube=accepted.tolist(),releases_per_cube=releases.tolist(),
        maximum_rest_step_m=float(max(stationary_steps,default=0)),
        maximum_rest_gap_m=float(np.max(np.abs(bottom[rests]))) if rests.any() else None,
        lowest_oriented_vertex_clearance_m=float(bottom.min()),
        raw_pnp_preserved=True,camera_pose_changed=False,
        limitations=['Contact is inferred from known black-glove image proximity plus explicitly named wrist/back-of-hand markers, not force or detailed finger observations.',
                     'Initial and released unsupported cubes settle on the tabletop; stacking, throws and external forces are not modelled.',
                     'Motion is gated by cube image displacement after removing common image homography from at least two uncontacted cubes when available. Hand-guided positions and gravity settling remain estimates.',
                     'Camera/IMU projection disagreement remains independently visible in real2sim metrics.'])
    return output,states,contact,used,report
