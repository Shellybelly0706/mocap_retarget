"""Use measured head-marker motion to bridge unsupported glasses poses."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from common.rigid import rigid_pose


def continuous_head_marker_bridge(glasses,measured,head_points,timestamps):
    """Offline smooth anchored SE(3) correction of measured head-marker motion."""
    glasses=np.asarray(glasses);head_points=np.asarray(head_points)
    common=np.flatnonzero(measured & np.isfinite(head_points).all(axis=(1,2)))
    initial=common[common<30]
    if len(initial)<3:initial=common[:30]
    if len(initial)<3:raise ValueError('Need initial common head/glasses markers')
    local=np.einsum('nji,nmj->nmi',glasses[initial,:3,:3],head_points[initial]-glasses[initial,None,:3,3])
    reference=np.median(local,axis=0)
    prior=np.full_like(glasses,np.nan)
    for i,points in enumerate(head_points):
        if np.isfinite(points).all():prior[i]=rigid_pose(reference,points)[0]
    output=np.full_like(glasses,np.nan);output[measured]=glasses[measured]
    edges=np.diff(np.r_[False,~measured,False].astype(int));gaps=[]
    anchors=np.flatnonzero(measured & np.isfinite(prior).all(axis=(1,2)))
    for start,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
        slot=np.searchsorted(anchors,start)
        before=anchors[slot-1] if slot else None
        after=anchors[slot] if slot<len(anchors) else None
        if before is None and after is None:continue
        left=before if before is not None else after;right=after if after is not None else before
        d0=glasses[left]@np.linalg.inv(prior[left]);d1=glasses[right]@np.linalg.inv(prior[right])
        span=float(timestamps[right]-timestamps[left])
        for i in range(start,end):
            if not np.isfinite(prior[i]).all():continue
            u=0. if span<=0 else float(timestamps[i]-timestamps[left])/span
            u=float(np.clip(u,0,1));s=u*u*(3-2*u)
            correction=np.eye(4)
            correction[:3,:3]=Slerp([0,1],Rotation.from_matrix(np.stack([d0[:3,:3],d1[:3,:3]])))(s).as_matrix()
            correction[:3,3]=(1-s)*d0[:3,3]+s*d1[:3,3]
            output[i]=correction@prior[i]
        gaps.append({'rows':[int(start),int(end-1)],'both_anchors':before is not None and after is not None})
    return output,{'method':'Raw head-marker rigid motion with smoothstep SE(3) anchor corrections; original fully supported glasses remain exact',
        'gaps':gaps,'reference_rows':initial.tolist(),'head_to_glasses_reference':'Fixed initial common-marker lever arms; no SMPL-X feedback or gaze',
        'offline':True,'motion_lag_applied_s':0.,'scope':'Estimated missing motion, anchored to observed endpoints; not recovered marker measurements'}


def marker_supported_gap_poses(original_glasses, mount_points, local_mount_points, marker_motion_prior):
    """Keep full marker poses exact; partial cases use measured head-marker motion.

    No fitted head joint, hardcoded face mount or estimated camera is an input.
    Sources: 3=fully supported original glasses, 2=two-marker estimate,
    1=one-marker estimate, 4=head-marker-motion estimate, 0=missing.
    """
    n=len(original_glasses);out=np.full_like(original_glasses,np.nan);source=np.zeros(n,np.uint8)
    for i in range(n):
        observed=np.isfinite(mount_points[i]).all(axis=1)
        count=int(observed.sum())
        if count==3:
            out[i]=original_glasses[i];source[i]=3;continue
        if not np.isfinite(marker_motion_prior[i]).all():continue
        pose=marker_motion_prior[i].copy()
        if count==2:
            a,b=np.flatnonzero(observed)
            predicted=pose[:3,:3]@(local_mount_points[b]-local_mount_points[a])
            measured=mount_points[i,b]-mount_points[i,a]
            if np.linalg.norm(measured)<.005:continue
            align,_=Rotation.align_vectors(measured[None]/np.linalg.norm(measured),predicted[None]/np.linalg.norm(predicted))
            pose[:3,:3]=align.as_matrix()@pose[:3,:3]
        if count in (1,2):
            pose[:3,3]=np.mean(mount_points[i,observed]-local_mount_points[observed]@pose[:3,:3].T,axis=0)
            source[i]=count
        else:source[i]=4
        out[i]=pose
    return out,source
