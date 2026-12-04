"""Dataset-specific hand proximity and physics-aware cube replay.

This is a contact-state prior, not measured forces or a general hand detector.
Resting world poses are fixed; manipulated poses are image-driven; released
cubes settle under MuJoCo gravity/contact before sleeping again.
"""
import cv2
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from utils.neon.real2sim.projection import project
from utils.avatars.table_scene import load_table_scene

VERTICES=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float)
STATE_NAMES={1:'resting',2:'hand-guided',3:'gravity settling',4:'held; contact uncertain'}


def hand_evidence(image,detections,camera,cubes,matrix,distortion,edges):
    """Glove/skin proximity after removing the observed cube silhouettes."""
    small=cv2.resize(image,(640,480));scale=np.array([640/image.shape[1],480/image.shape[0]])
    k=np.diag([*scale,1.])@matrix
    h,s,v=cv2.split(cv2.cvtColor(small,cv2.COLOR_BGR2HSV))
    mask=(((v<80)&(s<180))|((h<25)&(s>35)&(s<180)&(v>95))).astype('uint8')
    quads={};visible=np.zeros(4,bool)
    for d in detections:
        j=d['id']
        if j not in range(4):continue
        q=np.array(d['corners'])*scale;quads[j]=q;visible[j]=True
    for j,e in enumerate(edges):
        if j not in quads and np.isfinite(cubes[j]).all() and np.isfinite(camera).all():
            points=np.array([[-.015,-.015,e/2],[.015,-.015,e/2],[.015,.015,e/2],[-.015,.015,e/2]])
            quads[j]=project(points@cubes[j,:3,:3].T+cubes[j,:3,3],camera,k,distortion)
        q=quads.get(j)
        if q is None or not np.isfinite(q).all():continue
        c=q.mean(0);cv2.fillConvexPoly(mask,np.rint(c+(q-c)*(e/.03+.2)).astype('int32'),0)
        if np.isfinite(cubes[j]).all() and np.isfinite(camera).all():
            points=project(VERTICES*(e/2)@cubes[j,:3,:3].T+cubes[j,:3,3],camera,k,distortion)
            if np.isfinite(points).all():
                body=np.zeros_like(mask);cv2.fillConvexPoly(body,cv2.convexHull(np.rint(np.clip(points,-10000,10000)).astype('int32')),1)
                body=cv2.dilate(body,np.ones((9,9),np.uint8));mask[body>0]=0
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask);clean=np.zeros_like(mask)
    for j in range(1,count):
        if stats[j,cv2.CC_STAT_AREA]>100:clean[labels==j]=1
    scores=np.zeros(4)
    for j,q in quads.items():
        if not np.isfinite(q).all() or np.max(abs(q))>10000:continue
        c=q.mean(0);outer=c+(q-c)*((edges[j]+.04)/.03)
        roi=np.zeros_like(mask);cv2.fillConvexPoly(roi,np.rint(outer).astype('int32'),1)
        scores[j]=float((clean&roi).sum()/max(1.,abs(cv2.contourArea(q.astype('float32')))))
    return scores,visible,clean


def resting_pose(pose,table,edge,camera=None):
    local=table[:3,:3].T@pose[:3,:3];yaw=np.arctan2(local[1,0],local[0,0])
    result=pose.copy();result[:3,:3]=table[:3,:3]@Rotation.from_euler('z',yaw).as_matrix()
    normal=table[:3,2]
    # Fixing depth changes lateral position too. Intersect the observed centre
    # ray with the known centre-height plane instead of simply dropping Z.
    if camera is not None and np.isfinite(camera).all():
        ray=pose[:3,3]-camera[:3,3];denom=normal@ray
        distance=(edge/2-normal@(camera[:3,3]-table[:3,3]))/denom if abs(denom)>1e-8 else -1.
        if distance>0:result[:3,3]=camera[:3,3]+distance*ray
    result[:3,3]+=normal*(edge/2-normal@(result[:3,3]-table[:3,3]))
    return result


def simulate_contact_replay(times,targets,scores,visible,observed,table,edges,initial_observations=None,cameras=None):
    initial_observations=targets if initial_observations is None else initial_observations
    initialized=np.zeros(4,bool)
    model,data=load_table_scene();model.opt.timestep=.001
    model.geom_solref[:]=[.004,1.]
    names=['cube_red_5cm','cube_blue_5cm','cube_red_7cm','cube_blue_7cm']
    qadr=[int(model.jnt_qposadr[model.joint(name+'_joint').id]) for name in names]
    dadr=[int(model.jnt_dofadr[model.joint(name+'_joint').id]) for name in names]
    def put(j,pose):
        a=qadr[j];data.qpos[a:a+3]=pose[:3,3];data.qpos[a+3:a+7]=Rotation.from_matrix(pose[:3,:3]).as_quat()[[3,0,1,2]];data.qvel[dadr[j]:dadr[j]+6]=0
    def get(j):
        a=qadr[j];pose=np.eye(4);pose[:3,3]=data.qpos[a:a+3];pose[:3,:3]=Rotation.from_quat(data.qpos[a+3:a+7][[1,2,3,0]]).as_matrix();return pose
    n=len(times);out=np.full_like(targets,np.nan);states=np.ones((n,4),np.uint8)
    fixed=np.array([resting_pose(targets[0,j],table,e,None if cameras is None else cameras[0]) for j,e in enumerate(edges)])
    mode=np.ones(4,np.uint8);near_count=np.zeros(4,int);away_count=np.zeros(4,int);quiet=np.zeros(4,int)
    for j in range(4):put(j,fixed[j])
    normal=table[:3,2];last_observation=np.zeros(4)
    for i in range(n):
        dt=float(times[i]-times[i-1]) if i else 0.
        for j in range(4):
            if observed[i,j] and not initialized[j]:
                # Refine the approximate RGB initial layout once at first actual
                # observation; subsequent resting frames never chase PnP noise.
                if mode[j]==1:
                    fixed[j]=resting_pose(initial_observations[i,j],table,edges[j],None if cameras is None else cameras[i]);put(j,fixed[j])
                initialized[j]=True
            near=scores[i,j]>.4
            near_count[j]=near_count[j]+1 if near else 0
            away_count[j]=away_count[j]+1 if visible[i,j] and not near else 0
            if observed[i,j]:last_observation[j]=times[i]
            if near_count[j]>=2 and (mode[j] in (1,3) or (mode[j]==4 and observed[i,j])):
                mode[j]=2;away_count[j]=0;quiet[j]=0
            elif mode[j] in (2,4) and away_count[j]>=8:
                # Visible hand release is treated as placement, not a throw.
                # Infer the supported XY/yaw from this observation, retain the
                # current height, then let gravity settle it. Do not let noisy
                # PnP tilt topple a known upright resting cube onto its tag.
                current=get(j)
                supported=resting_pose(targets[i,j],table,edges[j],None if cameras is None else cameras[i])
                height=max(0.,normal@(current[:3,3]-supported[:3,3]))
                supported[:3,3]+=normal*height;put(j,supported)
                mode[j]=3;quiet[j]=0
            elif mode[j]==2 and times[i]-last_observation[j]>.3:
                mode[j]=4
            elif mode[j]==4 and observed[i,j] and near:
                mode[j]=2
            if mode[j]==2 and np.isfinite(targets[i,j]).all():
                current=get(j);target=targets[i,j].copy();move=target[:3,3]-current[:3,3]
                fraction=min(1.,max(.002,dt)*1./max(np.linalg.norm(move),1e-12))
                target[:3,3]=current[:3,3]+fraction*move
                rv=Rotation.from_matrix(current[:3,:3].T@target[:3,:3]).as_rotvec()
                rotation_fraction=min(1.,np.radians(240)*max(.002,dt)/max(np.linalg.norm(rv),1e-12))
                target[:3,:3]=current[:3,:3]@Rotation.from_rotvec(rv*rotation_fraction).as_matrix()
                extent=np.abs(normal@target[:3,:3])@np.full(3,edges[j]/2)
                target[:3,3]+=normal*max(0.,extent-normal@(target[:3,3]-table[:3,3]))
                fixed[j]=target
        # Only released cubes are dynamic. Resting/hand-guided targets are held
        # during substeps; a visible hand is the unmodelled external constraint.
        steps=max(1,int(np.ceil(dt/.001)))
        model.opt.timestep=dt/steps if dt>0 else .002
        for _ in range(steps if dt>0 else 0):
            for j in range(4):
                if mode[j]!=3:put(j,fixed[j])
            mujoco.mj_step(model,data)
        for j in range(4):
            if mode[j]!=3:put(j,fixed[j])
            else:
                pose=get(j);gap=normal@(pose[:3,3]-table[:3,3])-np.abs(normal@pose[:3,:3])@np.full(3,edges[j]/2)
                velocity=data.qvel[dadr[j]:dadr[j]+6]
                stable=abs(gap)<.001 and np.linalg.norm(velocity[:3])<.01 and np.linalg.norm(velocity[3:])<.12
                quiet[j]=quiet[j]+1 if stable else 0
                if quiet[j]>=6:
                    mode[j]=1;fixed[j]=pose.copy();fixed[j,:3,3]-=normal*gap;put(j,fixed[j])
            out[i,j]=get(j);states[i,j]=mode[j]
    return out,states

def fit_resting_segments(poses,states,observations,observed,cameras,table,edges,outline_anchors=None):
    """Offline constant-pose fit for each resting interval.

    Prefer frames with a full table-outline camera anchor. A release-frame depth
    error must not define the whole following rest interval. This uses future
    observations within the interval; it is explicitly not an online estimator.
    Gravity supplies vertical settling; the fitted support pose supplies XY/yaw.
    """
    result=poses.copy();fits=[]
    normal=table[:3,2]
    for j,e in enumerate(edges):
        boundaries=np.flatnonzero(np.diff(np.r_[False,states[:,j]==1,False]))
        for start,end in zip(boundaries[::2],boundaries[1::2]):
            rows=np.arange(start,end);rows=rows[observed[rows,j]]
            rows=rows[np.isfinite(observations[rows,j]).all(axis=(1,2))&np.isfinite(cameras[rows]).all(axis=(1,2))]
            anchored=rows if outline_anchors is None else rows[np.asarray(outline_anchors)[rows].astype(bool)]
            use_anchors=outline_anchors is not None and len(anchored)>=3
            if use_anchors:rows=anchored
            if len(rows)<3:continue
            candidates=np.array([resting_pose(observations[i,j],table,e,cameras[i]) for i in rows])
            local=np.einsum('ij,njk->nik',table[:3,:3].T,candidates[:,:3,:3])
            yaw=np.arctan2(local[:,1,0],local[:,0,0]);centre=np.angle(np.mean(np.exp(1j*yaw)))
            angle=centre+np.median(np.angle(np.exp(1j*(yaw-centre))))
            fit=candidates[0].copy();fit[:3,3]=np.median(candidates[:,:3,3],axis=0)
            fit[:3,:3]=table[:3,:3]@Rotation.from_euler('z',angle).as_matrix()
            fit=resting_pose(fit,table,e);result[start:end,j]=fit
            # The incoming settling interval is a placement constraint: ease
            # lateral position/yaw to the fitted support while retaining the
            # gravity trajectory's height. Do not invent an airborne throw.
            release=start
            while release>0 and states[release-1,j]==3:release-=1
            for i in range(release,start):
                fraction=(i-release+1)/(start-release+1)
                base=poses[i,j];gap=max(0.,normal@(base[:3,3]-table[:3,3])-np.abs(normal@base[:3,:3]).sum()*e/2)
                position=(1-fraction)*base[:3,3]+fraction*fit[:3,3]
                rv=Rotation.from_matrix(base[:3,:3].T@fit[:3,:3]).as_rotvec()
                rotation=base[:3,:3]@Rotation.from_rotvec(fraction*rv).as_matrix()
                height=np.abs(normal@rotation).sum()*e/2+gap
                position+=normal*(height-normal@(position-table[:3,3]))
                result[i,j,:3,3]=position;result[i,j,:3,:3]=rotation
            spread=np.linalg.norm(candidates[:,:3,3]-fit[:3,3],axis=1)
            fits.append(dict(id=j,start=int(start),end_exclusive=int(end),observations=len(rows),full_outline_anchors=use_anchors,median_position_residual_m=float(np.median(spread))))
    return result,fits
