"""Legacy face anchor with an optional bounded, frozen initial calibration residual."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from utils.neon.head_calibration import calibrate_head_mount
from utils.neon.imu_calibration import inverse_transform
from utils.neon.mount import CAD_BRIDGE_M, mount_transform


@dataclass(frozen=True)
class ResidualMountCalibration:
    legacy: np.ndarray
    calibrated: np.ndarray
    residual: np.ndarray
    anchor_correction_m: np.ndarray
    rotation_correction_deg: float
    max_position_m: float
    max_rotation_deg: float
    fit: object

    @property
    def rejection_reasons(self):
        reasons=[]
        distance=float(np.linalg.norm(self.anchor_correction_m))
        if distance>self.max_position_m:
            reasons.append(f'anchor correction {distance*1000:.1f} mm exceeds {self.max_position_m*1000:.1f} mm')
        if self.rotation_correction_deg>self.max_rotation_deg:
            reasons.append(f'rotation residual {self.rotation_correction_deg:.1f} deg exceeds {self.max_rotation_deg:.1f} deg')
        return reasons

    @property
    def accepted(self):
        return not self.rejection_reasons

    def to_dict(self):
        fit=self.fit.to_dict()
        return {
            'method':'Legacy head-to-glasses transform plus a bounded fixed residual from initial synchronized tag observations',
            'head_frame':'Same rendered SMPL-X head bind frame and source mocap motion as legacy placement',
            'accepted':self.accepted,'rejection_reasons':self.rejection_reasons,
            'T_head_from_glasses_legacy':self.legacy.tolist(),
            'T_head_from_glasses_calibrated':self.calibrated.tolist(),
            'T_residual_left':self.residual.tolist(),
            'composition':'T_calibrated = T_residual_left @ T_legacy',
            'face_anchor_cad_m':CAD_BRIDGE_M.tolist(),
            'face_anchor_correction_head_m':self.anchor_correction_m.tolist(),
            'face_anchor_correction_norm_m':float(np.linalg.norm(self.anchor_correction_m)),
            'rotation_residual_deg':self.rotation_correction_deg,
            'max_position_correction_m':self.max_position_m,
            'max_rotation_correction_deg':self.max_rotation_deg,
            'calibration_source_video_frames':fit['calibration_source_video_frames'],
            'inlier_source_video_frames':fit['inlier_source_video_frames'],
            'calibration_source_timestamps_ns':fit['calibration_source_timestamps_ns'],
            'calibration_paired_frame_limit':fit['calibration_paired_frame_limit'],
            'fit_translation_residual_median_m':fit['translation_residual_median_m'],
            'fit_rotation_residual_median_deg':fit['rotation_residual_median_deg'],
            'live_orientation_source':'Native Neon IMU only; neither mount mode drives orientation from the head',
            'orientation_residual_policy':'Measured relative mount rotation is recorded, never used to override live IMU orientation',
            'position_policy':'Preserve legacy CAD face-anchor pivot; calibrated mode adds the fixed accepted anchor residual',
            'table_tag_used_after_initial_calibration':False,
            'limitations':fit['limitations'],
        }

    def save(self,path,provenance=None):
        data=self.to_dict()
        if provenance is not None:data['provenance']=provenance
        Path(path).write_text(json.dumps(data,indent=2)+'\n')


def legacy_head_from_glasses(avatar):
    bridge=(avatar.avatar.nose_bridge-avatar.avatar.joints[15])*avatar.scale
    position,quaternion=mount_transform(bridge,{})
    result=np.eye(4)
    result[:3,:3]=Rotation.from_quat(quaternion[[1,2,3,0]]).as_matrix()
    result[:3,3]=position
    return result


def calibrate_residual_mount(world_head,world_imu_tag,legacy,cad_from_imu,source_frames,timestamps_ns,
                              *,frame_limit=30,max_position_m=.05,max_rotation_deg=10.):
    if max_position_m<=0 or max_rotation_deg<=0:
        raise ValueError('Residual limits must be positive')
    fit=calibrate_head_mount(world_head,world_imu_tag,source_frames,timestamps_ns,frame_limit=frame_limit)
    calibrated=fit.transform_head_from_imu@inverse_transform(cad_from_imu)
    residual=calibrated@inverse_transform(legacy)
    anchor=lambda transform:transform[:3,3]+transform[:3,:3]@CAD_BRIDGE_M
    correction=anchor(calibrated)-anchor(legacy)
    rotation=float(np.degrees(Rotation.from_matrix(residual[:3,:3]).magnitude()))
    return ResidualMountCalibration(np.asarray(legacy).copy(),calibrated,residual,correction,
                                     rotation,max_position_m,max_rotation_deg,fit)


def fusion_sensor_positions(world_head,imu_rotations_world,head_from_glasses,p_cad_imu,r_cad_imu):
    """Use the legacy face pivot for position; IMU remains the only rotation input.

    p_CAD = p_face_anchor - R_CAD @ CAD_BRIDGE_M, exactly as the legacy player.
    """
    head=np.asarray(world_head);imu=np.asarray(imu_rotations_world)
    if head.shape!=(len(imu),4,4) or imu.shape[1:]!=(3,3):
        raise ValueError('Inconsistent fusion head/IMU dimensions')
    local_anchor=head_from_glasses[:3,3]+head_from_glasses[:3,:3]@CAD_BRIDGE_M
    world_anchor=head[:,:3,3]+head[:,:3,:3]@local_anchor
    world_cad_rotation=imu@np.asarray(r_cad_imu).T
    return world_anchor+world_cad_rotation@(np.asarray(p_cad_imu)-CAD_BRIDGE_M)
