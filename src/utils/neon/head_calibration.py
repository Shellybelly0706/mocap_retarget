"""Measured rigid Motive-head to Neon-IMU calibration from simultaneous poses."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from utils.neon.imu_calibration import _check_rotations, inverse_transform


@dataclass(frozen=True)
class HeadMountCalibration:
    transform_head_from_imu: np.ndarray
    source_video_frames: np.ndarray
    source_timestamps_ns: np.ndarray
    inliers: np.ndarray
    translation_residual_m: np.ndarray
    rotation_residual_deg: np.ndarray
    frame_limit: int

    def apply(self, world_from_head, imu_rotations_world):
        """Use mocap plus the lever arm for position, native IMU for rotation.

        The measured mount rotation is diagnostic: it NEVER drives the glasses.
        """
        head = np.asarray(world_from_head, dtype=float)
        rotation = np.asarray(imu_rotations_world, dtype=float)
        if head.ndim != 3 or head.shape[1:] != (4,4) or rotation.shape != (len(head),3,3):
            raise ValueError('Head/IMU pose dimensions disagree')
        _check_rotations(rotation)
        result = np.full_like(head, np.nan)
        valid = np.isfinite(head).all(axis=(1,2))
        _check_rotations(head[valid,:3,:3])
        result[valid] = np.eye(4)
        result[valid,:3,:3] = rotation[valid]
        result[valid,:3,3] = (head[valid,:3,3] +
            head[valid,:3,:3] @ self.transform_head_from_imu[:3,3])
        return result, valid

    def to_dict(self):
        return {
            'method': 'Robust constant T_head_from_imu = inverse(T_world_from_head) @ T_world_from_imu from simultaneous initial tag/mocap observations',
            'head_frame': 'Motive exported Head bone in its source global coordinate system; not the neutral SMPL-X mesh head origin',
            'T_head_from_imu': self.transform_head_from_imu.tolist(),
            'calibration_source_video_frames': self.source_video_frames.tolist(),
            'calibration_source_timestamps_ns': self.source_timestamps_ns.tolist(),
            'inlier_source_video_frames': self.source_video_frames[self.inliers].tolist(),
            'translation_residual_m': self.translation_residual_m.tolist(),
            'rotation_residual_deg': self.rotation_residual_deg.tolist(),
            'translation_residual_median_m': float(np.median(self.translation_residual_m[self.inliers])),
            'rotation_residual_median_deg': float(np.median(self.rotation_residual_deg[self.inliers])),
            'calibration_paired_frame_limit': self.frame_limit,
            'calibration_window': 'First requested rows of timestamp overlap, where both streams exist; wearer need not be stationary',
            'table_tag_used_after_initial_calibration': False,
            'position_source': 'Motive Head position and rotation applied to the measured fixed head-to-IMU lever arm',
            'orientation_source': 'Native Neon IMU quaternion with fixed world registration and factory CAD/IMU geometry',
            'hardcoded_head_or_nose_offset_used': False,
            'limitations': ['Calibration residuals are consistency checks, not independent accuracy.',
                           'Table marker insets, camera/IMU extrinsics and clock agreement remain assumptions.',
                           'The neutral SMPL-X skin is not a measured participant head surface.'],
        }

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2)+'\n')


def calibrate_head_mount(world_from_head, world_from_imu, source_frames, timestamps_ns,
                         *, frame_limit=30):
    """Fit only the initial synchronized rows; missing/future poses stay unused."""
    head, imu = np.asarray(world_from_head,float), np.asarray(world_from_imu,float)
    frames, stamps = np.asarray(source_frames,np.int64), np.asarray(timestamps_ns,np.int64)
    n = len(frames)
    if (frame_limit < 3 or head.shape != (n,4,4) or imu.shape != head.shape or
            stamps.shape != (n,) or np.any(np.diff(frames)<=0) or np.any(np.diff(stamps)<=0)):
        raise ValueError('Inconsistent initial synchronized head/IMU poses')
    selected = np.flatnonzero((np.arange(n)<frame_limit) &
                              np.isfinite(head).all(axis=(1,2)) & np.isfinite(imu).all(axis=(1,2)))
    if len(selected)<3:
        raise ValueError('Need at least three simultaneous initial mocap head and tag-derived IMU poses')
    candidates = np.stack([inverse_transform(head[i]) @ imu[i] for i in selected])
    _check_rotations(candidates[:,:3,:3])
    inliers = np.ones(len(selected),dtype=bool)
    for _ in range(5):
        t = np.median(candidates[inliers,:3,3],axis=0)
        r = Rotation.from_matrix(candidates[inliers,:3,:3]).mean().as_matrix()
        pe = np.linalg.norm(candidates[:,:3,3]-t,axis=1)
        re = np.degrees(Rotation.from_matrix(candidates[:,:3,:3]@r.T).magnitude())
        def threshold(values, floor):
            med = np.median(values[inliers])
            return max(floor,float(med+3*np.median(np.abs(values[inliers]-med))))
        accepted = (pe<=threshold(pe,.015)) & (re<=threshold(re,1.))
        if accepted.sum()<3:
            raise ValueError('Initial head-to-IMU observations are inconsistent')
        if np.array_equal(accepted,inliers):break
        inliers=accepted
    t=np.median(candidates[inliers,:3,3],axis=0)
    r=Rotation.from_matrix(candidates[inliers,:3,:3]).mean().as_matrix()
    pe=np.linalg.norm(candidates[:,:3,3]-t,axis=1)
    re=np.degrees(Rotation.from_matrix(candidates[:,:3,:3]@r.T).magnitude())
    if np.quantile(pe[inliers],.9)>.025 or np.quantile(re[inliers],.9)>3:
        raise ValueError('Initial measured head-to-IMU transform is not sufficiently rigid')
    transform=np.eye(4);transform[:3,:3]=r;transform[:3,3]=t
    return HeadMountCalibration(transform,frames[selected].copy(),stamps[selected].copy(),
                                inliers,pe,re,frame_limit)
