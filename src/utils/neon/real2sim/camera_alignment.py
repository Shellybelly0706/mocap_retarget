"""Fixed camera calibration from multi-view RGB, with temporal-block evaluation.

Native quaternion-relative motion and manufacturer camera/IMU geometry remain
fixed. Fit one world registration and rigid marker-to-sensor lever arm per take.
No per-frame camera correction is applied. Table tag detections are not inputs.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .projection import project


@dataclass
class FixedCameraAlignment:
    world_rotation_correction: np.ndarray
    marker_offsets_imu: np.ndarray
    parameter_delta: np.ndarray
    training_rows: np.ndarray
    evaluation_rows: np.ndarray
    condition_number: float
    at_bound: bool

    def apply(self,markers,initial_imu_rotations,imu_from_camera):
        rotations=self.world_rotation_correction@initial_imu_rotations
        predictions=markers-np.einsum('nij,mj->nmi',rotations,self.marker_offsets_imu)
        sensor=np.full((len(markers),4,4),np.nan)
        observed=np.isfinite(predictions).all(axis=2).any(axis=1)
        sensor[observed]=np.eye(4)
        sensor[observed,:3,:3]=rotations[observed]
        sensor[observed,:3,3]=np.nanmedian(predictions[observed],axis=1)
        return sensor,sensor@imu_from_camera

    def to_dict(self):
        return dict(method='Offline multi-view fixed world registration + marker-to-IMU lever arm; temporal-block held-out test',
            quaternion_source_changed=False,per_frame_visual_rotation_used=False,table_tag_used_after_initial_calibration=False,
            manufacturer_camera_imu_transform_changed=False,
            world_rotation_correction=self.world_rotation_correction.tolist(),
            marker_offsets_in_imu_m=self.marker_offsets_imu.tolist(),parameter_delta=self.parameter_delta.tolist(),
            rotation_correction_deg=float(np.degrees(np.linalg.norm(self.parameter_delta[:3]))),
            lever_arm_correction_m=float(np.linalg.norm(self.parameter_delta[3:])),
            fit_condition_number=self.condition_number,at_parameter_bound=self.at_bound,
            training_rows=self.training_rows.tolist(),evaluation_rows=self.evaluation_rows.tolist(),
            split='Alternating 2-second temporal blocks; whole blocks held out, not adjacent-frame random split',
            scope='A fixed transform candidate for comparison, not independently surveyed ground truth')


def camera_corner_errors(cameras,world_points,observed_quads,rows,matrix):
    return np.array([np.linalg.norm(project(world_points,cameras[i],matrix)-observed_quads[i],axis=1).mean() for i in rows])


def fit_fixed_camera_alignment(markers,initial_imu_rotations,initial_marker_offsets,imu_from_camera,
                               world_points,observed_quads,valid_rows,matrix,times,*,block_seconds=2.):
    markers=np.asarray(markers,float);rotations=np.asarray(initial_imu_rotations,float)
    offsets=np.asarray(initial_marker_offsets,float)
    rows=np.asarray(valid_rows,int)
    blocks=np.floor(np.asarray(times)[rows]/block_seconds).astype(int)
    train=rows[blocks%2==0];test=rows[blocks%2==1]
    if len(train)<8 or len(test)<8:raise ValueError('Need at least eight reliable corners frames in each temporal split')
    if not np.isfinite(offsets[0]).all():raise ValueError('Missing initial HeadTop sensor reference')
    def apply(x):
        shifted=offsets+x[3:]
        model=FixedCameraAlignment(Rotation.from_rotvec(x[:3]).as_matrix(),shifted,x,train,test,0.,False)
        return model.apply(markers,rotations,imu_from_camera)[1]
    def residual(x):
        cameras=apply(x)
        pixels=np.concatenate([(project(world_points,cameras[i],matrix)-observed_quads[i]).ravel() for i in train])
        # Physical priors remain explicit; they do not prove this model is correct.
        return np.r_[np.nan_to_num(pixels,nan=1e4),x[:3]/np.deg2rad(10),x[3:]/.05]
    bounds=np.r_[np.full(3,np.deg2rad(20)),np.full(3,.15)]
    fit=least_squares(residual,np.zeros(6),loss='soft_l1',f_scale=3.,max_nfev=300,bounds=(-bounds,bounds))
    if not fit.success:raise ValueError('Fixed camera fit failed: '+fit.message)
    singular=np.linalg.svd(fit.jac,compute_uv=False)
    return FixedCameraAlignment(Rotation.from_rotvec(fit.x[:3]).as_matrix(),offsets+fit.x[3:],fit.x,
        train,test,float(singular[0]/max(singular[-1],1e-12)),bool(np.any(np.abs(fit.x)>.98*bounds)))
