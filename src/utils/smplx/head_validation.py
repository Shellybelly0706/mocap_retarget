"""Check head-marker regions and observed centres against posed head surfaces."""
from pathlib import Path
import json

import numpy as np
import trimesh

from utils.paths import SMPLX_ASSETS_DIR
from utils.optitrack.csv import load_csv_export
from utils.test_scene.pipeline import stats


def validate_head_surface(body_cache,fit_path,session,*,frames=None,glasses=None):
    with np.load(body_cache) as cache:
        vertices=cache['vertices']
        joints=cache['joints']
    with np.load(fit_path) as fit:
        attachment_faces=fit['marker_faces'];bary=fit['marker_barycentric']
        labels=list(fit['latent_labels']);betas=fit['betas']
    with np.load(SMPLX_ASSETS_DIR/'SMPLX_NEUTRAL.npz') as model:
        faces=model['f'];weights=model['weights']
        rest=model['v_template']+np.einsum('vcn,n->vc',model['shapedirs'][:,:,:len(betas)],betas)
    head_faces=faces[np.all(weights[faces,15]>.5,axis=1)]
    motion=load_csv_export(Path(session)/'mocap_aligned.csv');names,points=motion.point_groups['Marker']
    selected=np.arange(len(vertices)) if frames is None else np.array(frames)
    result={}
    for label in ('HeadTop','HeadFront','HeadSide'):
        marker=labels.index(label);column=next(i for i,n in enumerate(names) if n.rsplit(':',1)[-1]==label)
        rest_point=(rest[attachment_faces[marker]]*bary[marker,:,None]).sum(axis=0)
        signed=[];rows=[]
        for i in selected:
            point=points[i,column]
            if not np.isfinite(point).all():continue
            triangles=vertices[i,head_faces].astype(float)
            closest=trimesh.triangles.closest_point(triangles,np.repeat(point[None],len(triangles),axis=0))
            index=int(np.argmin(np.sum((closest-point)**2,axis=1)))
            normal=np.cross(triangles[index,1]-triangles[index,0],triangles[index,2]-triangles[index,0]);normal/=np.linalg.norm(normal)
            value=float(np.linalg.norm(point-closest[index])*np.sign((point-closest[index])@normal))
            signed.append(value);rows.append(int(i))
        signed=np.array(signed)
        result[label]={'canonical_attachment_m':rest_point.tolist(),'signed_nearest_head_surface_m':stats(signed),
            'minimum_signed_distance_m':float(signed.min()) if len(signed) else None,
            'inside_frames':[row for row,value in zip(rows,signed) if value<-.0001],
            'below_1mm_clearance_frames':int(np.sum(signed<.0009))}
    report={'markers':result,'frames_checked':len(selected),
        'scope':'Exact closest points on posed head triangles, sign from outward triangle normal. This checks local head-surface penetration, not independent motion accuracy.',
        'all_observed_centres_outside':all(not r['inside_frames'] for r in result.values()),
        'hairline_height':'Fitted barycentric height on this subject; no fixed universal height'}
    if glasses is not None:
        eye_cad=np.einsum('nji,nkj->nki',glasses[:,:3,:3],joints[:,[23,24]]-glasses[:,None,:3,3])
        report['model_eye_to_glasses']={'nominal_lens_plane_cad_z_m':0.,
            'maximum_eyeball_centre_forward_z_m':float(np.max(eye_cad[:,:,2])),
            'minimum_posterior_clearance_m':float(np.min(-eye_cad[:,:,2])),
            'all_eyeball_centres_behind_glasses':bool(np.all(eye_cad[:,:,2]<0)),
            'violating_rows':np.flatnonzero(np.any(eye_cad[:,:,2]>=0,axis=1)).tolist(),
            'gaze_used':False}
        eye_ids=np.flatnonzero(weights[:,[23,24]].sum(axis=1)>.5)
        eye_surface=np.einsum('nji,nkj->nki',glasses[:,:3,:3],vertices[:,eye_ids]-glasses[:,None,:3,3])
        front=eye_surface[:,:,2].max(axis=1)
        report['model_eye_to_glasses'].update(
            all_eyeball_surfaces_behind_glasses=bool(np.all(front<0)),
            minimum_surface_posterior_clearance_m=float(-front.max()),
            surface_violating_rows=np.flatnonzero(front>=0).tolist())
    return report
