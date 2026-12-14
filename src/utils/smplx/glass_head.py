"""One-way glass-to-head supervision, followed by labelled head-based gap fill."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from utils.smplx.models import SMPLX_TO_MUJOCO


@dataclass(frozen=True)
class GlassHeadConstraint:
    rotations: np.ndarray
    positions: np.ndarray
    valid: np.ndarray
    bridge_vertices: np.ndarray
    bridge_weights: np.ndarray
    weights: np.ndarray
    report: dict


def prepare_glass_head(glass_result, reference_body, timestamps, registration):
    from utils.paths import SMPLX_ASSETS_DIR
    with np.load(Path(glass_result)/'poses.npz') as z:
        if not np.array_equal(z['timestamp_ns'],timestamps):raise ValueError('Glasses/body timestamp mismatch')
        glasses=z.get('motive_glasses_original', z['mocap_glasses']).copy()
        measured=z.get('mocap_measured_pose_valid', z['mocap_raw_marker_valid'].all(axis=1))
        measured=measured & np.isfinite(glasses).all(axis=(1,2))
    # Independent raw head-marker motion fills unsupported intervals between
    # exact fully tracked anchor poses. Exported held poses are never used.
    import json
    from utils.optitrack.csv import load_csv_export
    source_report=json.loads((Path(glass_result)/'report.json').read_text())
    motion=load_csv_export(Path(source_report['session'])/'mocap_aligned.csv')
    names,points=motion.point_groups['Marker']
    columns=[next(i for i,n in enumerate(names) if n.rsplit(':',1)[-1]==label) for label in ('HeadTop','HeadFront','HeadSide')]
    glasses,gap_report=continuous_head_marker_bridge(glasses,measured,points[:,columns],timestamps)
    valid=np.isfinite(glasses).all(axis=(1,2))
    with np.load(reference_body) as body:
        if not np.array_equal(body['timestamp_ns'],timestamps):raise ValueError('Reference body timestamp mismatch')
    with np.load(Path(reference_body).parent/'smplx_fit.npz') as fitted:
        betas=fitted['betas']
    with np.load(SMPLX_ASSETS_DIR/'SMPLX_NEUTRAL.npz') as model:
        vertices=model['v_template']+np.einsum('vcn,n->vc',model['shapedirs'][:,:,:len(betas)],betas)
        faces=model['f']
    # Anatomical model landmarks, not recorded eye/gaze measurements. Locate
    # the nasal surface above the model eye line geometrically, rather than
    # carrying forward the previous fit's misplaced head joint.
    xy=vertices[[9448,9929]].mean(axis=0)[:2]+[0,.008]
    triangles=vertices[faces];a=triangles[:,0,:2];u=triangles[:,1,:2]-a;v=triangles[:,2,:2]-a;d=xy-a
    det=u[:,0]*v[:,1]-u[:,1]*v[:,0];safe=np.where(abs(det)>1e-12,det,1.)
    b=(d[:,0]*v[:,1]-d[:,1]*v[:,0])/safe;c=(u[:,0]*d[:,1]-u[:,1]*d[:,0])/safe
    inside=(abs(det)>1e-12)&(b>=-1e-8)&(c>=-1e-8)&(b+c<=1+1e-8)
    depths=(1-b-c)*triangles[:,0,2]+b*triangles[:,1,2]+c*triangles[:,2,2]
    if not inside.any():raise ValueError('Cannot locate neutral-model nasal surface')
    face=int(np.argmax(np.where(inside,depths,-np.inf)))
    bridge_vertices=faces[face];bridge_weights=np.array([1-b[face]-c[face],b[face],c[face]])
    # Existing CAD brow-bar reference; clearance is a nominal visual fit.
    cad_bridge=np.array([0.,.0452,.0136])
    calibration=np.flatnonzero(measured & (np.arange(len(valid))<30))
    if len(calibration)<3:raise ValueError('Need initial fully supported glasses/head samples')
    desired_bridge=glasses[:,:3,3]+glasses[:,:3,:3]@cad_bridge
    fit_from_world=SMPLX_TO_MUJOCO.T@registration[:3,:3].T
    rotations=np.einsum('ab,nbc->nac',fit_from_world,glasses[:,:3,:3])
    positions=(desired_bridge-registration[:3,3])@fit_from_world.T
    rotations[~valid]=np.eye(3);positions[~valid]=0
    report={'source':'Original glasses pose supported by measured mount markers passing geometry validation',
        'supported_frames':int(measured.sum()),'estimated_prior_frames':int((valid&~measured).sum()),'excluded_frames':int((~valid).sum()),
        'head_axes':'SMPL-X +X anatomical left, +Y up, +Z face forward matched to original Neon CAD axes',
        'calibration_rows':calibration.tolist(),
        'position_scope':'Posed SMPL-X nasal-surface barycentric point above the anatomical eye line, plus nominal 14 mm forward clearance, matches the existing CAD brow-bar reference. Visual registration, not a surveyed worn head transform.',
        'cad_bridge_m':cad_bridge.tolist(),'bridge_vertices':bridge_vertices.tolist(),'bridge_weights':bridge_weights.tolist(),
        'rotation_sigma_deg':2.,'position_sigma_m':.0075,
        'eye_constraint':'SMPL-X eyeball centres behind nominal CAD lens plane z=0, with 10 mm target clearance and eye-line centering. Model anatomy only; no gaze data.',
        'missing_glasses_supervision':'No held glass exports. Independent raw head-marker motion bridges tracked anchors; estimated motion prior has 0.25 weight, never ground-truth status.',
        'continuous_head_prior':gap_report,
        'model':'gender-neutral SMPL-X; upper body only','motion_lag_applied_s':0.}
    return GlassHeadConstraint(rotations,positions,valid,bridge_vertices,bridge_weights,np.where(measured,1.,.25),report)


def continuous_head_marker_bridge(glasses,measured,head_points,timestamps):
    """Offline smooth anchored SE(3) correction of measured head-marker motion."""
    from scipy.spatial.transform import Rotation,Slerp
    from utils.neon.marker_pose import rigid_pose
    glasses=np.asarray(glasses);head_points=np.asarray(head_points)
    initial=np.flatnonzero(measured&(np.arange(len(measured))<30)&np.isfinite(head_points).all(axis=(1,2)))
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
        'gaps':gaps,'head_to_glasses_reference':'Fixed initial common-marker lever arms; no SMPL-X feedback or gaze',
        'offline':True,'motion_lag_applied_s':0.,'scope':'Estimated missing motion, anchored to observed endpoints; not recovered marker measurements'}


def marker_supported_gap_poses(original_glasses, mount_points, local_mount_points, marker_motion_prior):
    """Keep full marker poses exact; partial cases use measured head-marker motion.

    No fitted head joint, hardcoded face mount or estimated camera is an input.
    Sources: 3=fully supported original glasses, 2=two-marker estimate,
    1=one-marker estimate, 4=head-marker-motion estimate, 0=missing.
    """
    from scipy.spatial.transform import Rotation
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
