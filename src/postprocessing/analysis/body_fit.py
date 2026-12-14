"""In-sample marker standoff and canonical shape diagnostics, not body accuracy."""
import numpy as np
from common.paths import SMPLX_ASSETS_DIR
from reconstruction.smplx.models import SMPLX_TO_MUJOCO
from common.reporting import stats


def canonical_shape_metrics(fit):
    with np.load(SMPLX_ASSETS_DIR/'SMPLX_NEUTRAL.npz') as model:
        betas=fit['betas'];vertices=model['v_template']+np.einsum('vcn,n->vc',model['shapedirs'][:,:,:len(betas)],betas)
        joints=model['J_regressor']@vertices
        torso=model['weights'][:,[0,3,6,9,12]].sum(axis=1)>.5
        faces=model['f'];triangles=vertices[faces[torso[faces].all(axis=1)]]
    sections={}
    for name,fraction in (('waist',.25),('chest',.65)):
        height=joints[0,1]+fraction*(joints[12,1]-joints[0,1]);points=[]
        for a,b in ((0,1),(1,2),(2,0)):
            start,end=triangles[:,a],triangles[:,b]
            dy=end[:,1]-start[:,1]
            crossing=((start[:,1]-height)*(end[:,1]-height)<=0)&(abs(dy)>1e-10)
            t=(height-start[crossing,1])/dy[crossing]
            points.append(start[crossing]+t[:,None]*(end[crossing]-start[crossing]))
        points=np.concatenate(points)
        sections[name]={'width_mm':float(np.ptp(points[:,0])*1000),'depth_mm':float(np.ptp(points[:,2])*1000)}
    return {'sections':sections,'betas':fit['betas'].tolist(),
        'shoulder_joint_span_mm':float(np.linalg.norm(joints[16]-joints[17])*1000),
        'scope':'Canonical shaped neutral model, not posed world bounds or independent anthropometry. Waist/chest are diagnostic sections at 25/65% pelvis-to-neck height.'}


def marker_standoff_metrics(body_path,fit):
    with np.load(body_path) as cache:
        vertices=cache['vertices'];registration=cache['C3D_to_Motive_global']
    triangles=vertices[:,fit['marker_faces']]
    surface=(triangles*fit['marker_barycentric'][None,:,:,None]).sum(axis=2)
    normal=np.cross(triangles[:,:,1]-triangles[:,:,0],triangles[:,:,2]-triangles[:,:,0])
    normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-12)
    columns=[list(fit['labels']).index('Skeleton_Wen:'+str(label)) for label in fit['latent_labels']]
    observed=(fit['markers'][:,columns]@SMPLX_TO_MUJOCO.T)@registration[:3,:3].T+registration[:3,3]
    signed=((observed-surface)*normal).sum(axis=-1)
    centres=surface+fit['marker_skin_offsets_m'][None,:,None]*normal
    predicted=(fit['predicted_markers']@SMPLX_TO_MUJOCO.T)@registration[:3,:3].T+registration[:3,3]
    per_marker={str(label):{'nominal_offset_mm':float(fit['marker_skin_offsets_m'][i]*1000),
        'observed_normal_distance_mm':stats(signed[:,i][fit['fitted_marker_valid'][:,i]]*1000)}
        for i,label in enumerate(fit['latent_labels'])}
    error=float(np.max(np.linalg.norm(centres-predicted,axis=-1)))
    if error>2e-6:raise AssertionError(f'Exported skin/marker standoff mismatch: {error} m')
    return {'per_marker':per_marker,'exported_surface_plus_offset_max_error_m':error,
        'scope':'Observed normal distance at each fitted triangle; in-sample fit diagnostic, not independent skin-surface measurement.'}
