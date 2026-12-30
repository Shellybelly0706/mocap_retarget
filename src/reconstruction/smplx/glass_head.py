"""One-way SMPL-X head supervision from the vision-calibrated glasses."""
import hashlib
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from reconstruction.smplx.models import SMPLX_TO_MUJOCO


EYE_MIDPOINT_HEIGHT_M = .0372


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
    from common.paths import SMPLX_ASSETS_DIR
    if isinstance(glass_result, (str, Path)):
        with np.load(Path(glass_result) / 'poses.npz') as archive:
            arrays = {key: archive[key] for key in ('timestamp_ns', 'calibrated_glasses', 'wear_head_valid',
                                                     'wear_head_geometry_warning') if key in archive}
    else:
        arrays = glass_result
    if not np.array_equal(arrays['timestamp_ns'], timestamps):
        raise ValueError('Glasses/body timestamp mismatch')
    if 'calibrated_glasses' not in arrays:
        raise ValueError('SMPL-X head fitting requires vision_calibration')
    glasses = arrays['calibrated_glasses']
    if glasses.shape != (len(timestamps), 4, 4):
        raise ValueError('Invalid calibrated glasses trajectory')
    valid = arrays['wear_head_valid'] & np.isfinite(glasses).all(axis=(1, 2))
    confident = valid & ~arrays['wear_head_geometry_warning']
    if not valid.any():
        raise ValueError('No valid calibrated glasses targets')
    weights = np.where(valid, np.where(confident, 1., .25), 0.)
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
    desired_bridge=glasses[:,:3,3]+glasses[:,:3,:3]@cad_bridge
    fit_from_world=SMPLX_TO_MUJOCO.T@registration[:3,:3].T
    rotations=np.einsum('ab,nbc->nac',fit_from_world,glasses[:,:3,:3])
    positions=(desired_bridge-registration[:3,3])@fit_from_world.T
    rotations[~valid]=np.eye(3);positions[~valid]=0
    report={
        'head_axes':'SMPL-X +X anatomical left, +Y up, +Z face forward matched to original Neon CAD axes',
        'position_scope':'Posed SMPL-X nasal-surface barycentric point above the anatomical eye line, plus nominal 14 mm forward clearance, matches the existing CAD brow-bar reference. Visual registration, not a surveyed worn head transform.',
        'cad_bridge_m':cad_bridge.tolist(),'bridge_vertices':bridge_vertices.tolist(),'bridge_weights':bridge_weights.tolist(),
        'rotation_sigma_deg':2.,'position_sigma_m':.0075,
        'eye_constraint':'SMPL-X eyeball centres behind nominal CAD lens plane z=0, with 10 mm target clearance and eye-line centering. Model anatomy only; no gaze data.',
        'model':'gender-neutral SMPL-X; upper body only','motion_lag_applied_s':0.}
    report.update(source='Fixed per-take head-to-glasses registration, nominal CAD camera',
                  trajectory='calibrated_glasses',
                  glasses_sha256=hashlib.sha256(glasses.tobytes()).hexdigest(),
                  supported_frames=int(confident.sum()), estimated_prior_frames=int((valid & ~confident).sum()),
                  excluded_frames=int((~valid).sum()),
                  missing_glasses_supervision='Head-based estimate on valid rows. Changed head geometry has 0.25 weight. Missing head data has zero weight.')
    return GlassHeadConstraint(rotations,positions,valid,bridge_vertices,bridge_weights,weights,report)
