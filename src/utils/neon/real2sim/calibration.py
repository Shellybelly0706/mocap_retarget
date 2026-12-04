"""Initial-only image calibration tied directly to measured head-marker XYZ."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .projection import project,match_quad


@dataclass
class MarkerCameraCalibration:
    correction_world: np.ndarray
    offsets_imu_to_markers: np.ndarray
    marker_names: tuple
    fit_rows: np.ndarray
    initial_pixel_rmse: float
    fitted_pixel_rmse: float
    initial_camera_positions: np.ndarray
    fit_condition: float

    def apply(self,markers,registered_imu):
        rotations=self.correction_world@registered_imu
        # Each observed head point independently predicts the same sensor origin.
        positions=markers-np.einsum('nij,mj->nmi',rotations,self.offsets_imu_to_markers)
        valid=np.isfinite(positions).all(axis=2)
        counts=valid.sum(axis=1)
        result=np.full((len(markers),4,4),np.nan)
        for f in np.flatnonzero(counts):
            result[f]=np.eye(4);result[f,:3,:3]=rotations[f]
            result[f,:3,3]=np.median(positions[f,valid[f]],axis=0)
        return result,valid

    def to_dict(self):
        return dict(method='Initial table-outline/tag reprojection with a fixed raw head-marker constellation',
                    marker_names=self.marker_names,marker_offsets_in_imu_m=self.offsets_imu_to_markers.tolist(),
                    world_registration_correction=self.correction_world.tolist(),
                    world_registration_correction_deg=float(np.degrees(Rotation.from_matrix(self.correction_world).magnitude())),
                    fit_aligned_rows=self.fit_rows.tolist(),fit_condition=self.fit_condition,
                    initial_reprojection_rmse_px=self.initial_pixel_rmse,
                    fitted_reprojection_rmse_px=self.fitted_pixel_rmse,
                    orientation_source='Native Neon quaternion with ONE frozen initial world registration; never per-frame visual/head rotation',
                    position_source='Observed head-marker XYZ minus fixed initially calibrated marker lever arms; no SMPL-X origin',
                    table_tag_used_after_initial_calibration=False)


def fit_marker_camera(markers,marker_names,registered_imu,initial_world_imu,imu_from_camera,
                      corners_world,quads,tag_world_points,tag_pixels,matrix,*,frame_limit=30):
    """Fit constant registration and lever arms in the initial window only.

    The first marker must be an observed stable reference (HeadTop), not a
    generated skeleton joint. The existing registration initializes the fit.
    No later image observation enters this function's residuals.
    """
    n=len(markers);limit=min(n,frame_limit)
    eligible=np.flatnonzero((np.arange(n)<limit)&np.isfinite(initial_world_imu).all(axis=(1,2))&np.isfinite(markers[:,0]).all(axis=1))
    if len(eligible)<3:raise ValueError('Need at least three simultaneous initial raw-head/tag observations')
    offsets=np.full((markers.shape[1],3),np.nan)
    for j in range(markers.shape[1]):
        rows=eligible[np.isfinite(markers[eligible,j]).all(axis=1)]
        if len(rows)>=3:
            offsets[j]=np.median(np.einsum('nji,nj->ni',registered_imu[rows],markers[rows,j]-initial_world_imu[rows,:3,3]),axis=0)
    good=np.isfinite(offsets).all(axis=1)
    if not good[0]:raise ValueError('Initial HeadTop reference is missing')
    usable=np.array([i for i in range(limit) if np.isfinite(markers[i,0]).all() and (quads[i] is not None or tag_pixels[i] is not None)])
    if len(usable)<3:raise ValueError('Too few initial image observations')
    ordered={}
    for i in usable:
        if quads[i] is not None:
            pose=np.eye(4);pose[:3,:3]=registered_imu[i];pose[:3,3]=markers[i,0]-registered_imu[i]@offsets[0]
            ordered[i]=match_quad(quads[i],project(corners_world,pose@imu_from_camera,matrix))
    def residual(parameters,regularize=True):
        delta=Rotation.from_rotvec(parameters[:3]).as_matrix();parts=[]
        for i in usable:
            r=delta@registered_imu[i]
            pose=np.eye(4);pose[:3,:3]=r;pose[:3,3]=markers[i,0]-r@parameters[3:]
            camera=pose@imu_from_camera
            if i in ordered:parts.extend((project(corners_world,camera,matrix)-ordered[i]).ravel())
            if tag_pixels[i] is not None:
                parts.extend((project(tag_world_points,camera,matrix)-tag_pixels[i]).ravel())
        # Weak priors resolve weak initial-motion observability without changing K/D or scale.
        if regularize:
            parts.extend(parameters[:3]/np.deg2rad(10))
            parts.extend((parameters[3:]-offsets[0])/.10)
        return np.nan_to_num(parts,nan=1e4,posinf=1e4,neginf=-1e4)
    initial=np.r_[np.zeros(3),offsets[0]]
    fitted=least_squares(residual,initial,loss='soft_l1',f_scale=2.,max_nfev=300,
                         bounds=(np.r_[np.full(3,-.35),offsets[0]-.20],np.r_[np.full(3,.35),offsets[0]+.20]))
    if not fitted.success:raise ValueError('Initial image fit failed: '+fitted.message)
    delta=Rotation.from_rotvec(fitted.x[:3]).as_matrix()
    # Re-express the measured constellation using the corrected initial world
    # registration. Keeping offsets in the old axes would bias translation.
    offsets[0]=fitted.x[3:]
    for j in np.flatnonzero(good)[1:]:
        rows=eligible[np.isfinite(markers[eligible,j]).all(axis=1)]
        relative=markers[rows,j]-markers[rows,0]
        offsets[j]=offsets[0]+np.median(np.einsum('nji,nj->ni',delta@registered_imu[rows],relative),axis=0)
    singular=np.linalg.svd(fitted.jac,compute_uv=False)
    report=MarkerCameraCalibration(delta,offsets,tuple(marker_names),usable,
        float(np.sqrt(np.mean(residual(initial,False)**2))),
        float(np.sqrt(np.mean(residual(fitted.x,False)**2))),initial_world_imu[:limit,:3,3].copy(),
        float(singular[0]/max(singular[-1],1e-12)))
    return report
