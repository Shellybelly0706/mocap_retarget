"""Calibrate cube tag scale from initial support and reject table penetration."""
from __future__ import annotations

import numpy as np
from utils.neon.imu_calibration import inverse_transform


def prevent_table_penetration(pose, edge, table_transform, max_correction=.03, *, plane_extends=False):
    """Project small support violations upward; reject large inconsistent poses.

    Returns constrained pose, correction in metres and acceptance. The raw pose
    is never modified. The oriented box's lowest vertex is checked, not merely
    the centre. This is a physical display/reconstruction constraint, not a new
    independent measurement.
    """
    result=np.asarray(pose,dtype=float).copy()
    rotation=table_transform[:3,:3]
    origin=table_transform[:3,3]
    normal=rotation[:,2]
    local=(result[:3,3]-origin)@rotation
    half_extents=np.abs(rotation.T@result[:3,:3])@np.full(3,edge/2)
    overlaps=(local[0]+half_extents[0]>=-.9 and local[0]-half_extents[0]<=0 and
              local[1]+half_extents[1]>=0 and local[1]-half_extents[1]<=.6)
    if not overlaps and not plane_extends:
        return result,0.,True
    minimum=local[2]-half_extents[2]
    correction=max(0.,-float(minimum))
    if correction>max_correction:
        return result,correction,False
    if correction:
        result[:3,3]+=(correction+1e-5)*normal
    return result,correction,True


def reconstruct_cubes(detections, camera_poses, initial_camera_poses, matrix,
                      distortion, table_transform, edges, frame_limit=10):
    """Estimate code boundaries from known resting heights, then solve poses.

    The initial setting must have all four cubes resting on the tabletop. Cube
    edge length and printed tag pattern width are deliberately separate values.
    """
    import cv2
    edges=np.asarray(edges,float)
    normal=table_transform[:3,2]
    origin=table_transform[:3,3]
    unit_points=np.array([[-.5,.5,0],[.5,.5,0],[.5,-.5,0],[-.5,-.5,0]],float)
    n=len(detections)
    unit_poses=np.full((n,4,4,4),np.nan)
    errors=np.full((n,4),np.nan)
    for i,found in enumerate(detections):
        for d in found:
            tag=d['id']
            if tag not in range(4) or d['hamming']!=0 or d['margin']<20:
                continue
            points=np.asarray(d['corners'],float)
            ok,rv,tv=cv2.solvePnP(unit_points,points,matrix,distortion,flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:continue
            rotation=cv2.Rodrigues(rv)[0]
            projected=cv2.projectPoints(unit_points,rv,tv,matrix,distortion)[0].reshape(4,2)
            error=np.sqrt(np.mean(np.sum((projected-points)**2,axis=1)))
            if error>1 or np.any((unit_points@rotation.T+tv.ravel())[:,2]<=0):continue
            pose=np.eye(4);pose[:3,:3]=rotation;pose[:3,3]=tv.ravel()
            unit_poses[i,tag]=pose;errors[i,tag]=error
    boundaries=np.zeros(4)
    calibration=[]
    for tag,edge in enumerate(edges):
        estimates=[];frames=[]
        for i in range(min(frame_limit,n)):
            camera=initial_camera_poses[i]
            pose=unit_poses[i,tag]
            if not np.isfinite(camera).all() or not np.isfinite(pose).all():continue
            direction=camera[:3,:3]@pose[:3,3]
            denominator=normal@direction
            if abs(denominator)<1e-8:continue
            size=(edge+.00003-normal@(camera[:3,3]-origin))/denominator
            if .2*edge<size<.9*edge:
                estimates.append(float(size));frames.append(i)
        if len(estimates)<3:
            raise ValueError(f'Cube {tag}: need >=3 initial resting observations to calibrate tag scale')
        boundaries[tag]=np.median(estimates)
        calibration.append({'tag_id':tag,'cube_edge_m':float(edge),
            'detection_boundary_m':float(boundaries[tag]),
            'estimated_printed_pattern_width_m':float(boundaries[tag]/.6),
            'scale_std_m':float(np.std(estimates)),'source_video_frames':frames})
    raw=np.full((n,4,4,4),np.nan)
    constrained=np.full_like(raw,np.nan)
    valid=np.zeros((n,4),bool)
    corrections=np.full((n,4),np.nan)
    rejected=np.zeros((n,4),bool)
    for i in range(n):
        if not np.isfinite(camera_poses[i]).all():continue
        for tag,edge in enumerate(edges):
            camera_tag=unit_poses[i,tag].copy()
            if not np.isfinite(camera_tag).all():continue
            camera_tag[:3,3]*=boundaries[tag]
            cube_tag=np.eye(4);cube_tag[:3,:3]=np.diag([1.,-1.,-1.])
            cube_tag[:3,3]=[0,0,edge/2+.00003]
            raw[i,tag]=camera_poses[i]@camera_tag@inverse_transform(cube_tag)
            # This recording permits lift/tilt but all cubes must remain above
            # the table plane. Preserve rotation and any positive clearance;
            # record the minimum normal translation needed to remove penetration.
            pose,correction,accepted=prevent_table_penetration(
                raw[i,tag],edge,table_transform,max_correction=np.inf,plane_extends=True)
            corrections[i,tag]=correction
            if accepted:
                constrained[i,tag]=pose;valid[i,tag]=True
            else:
                rejected[i,tag]=True
    report={'motion_mode':'full_6dof_with_unilateral_table_lower_bound','method':'Printed tag boundaries calibrated from known cube heights in the initial resting setting; no cube edge/tag-width conflation',
            'tags':calibration,'initial_resting_setting_assumed':True,
            'physical_constraint':'Lifting and tilting are retained; only the lowest oriented-box vertex is constrained above the table plane. All normal corrections are recorded; values >3 cm are flagged as low confidence, not hidden.',
            'large_correction_frames':{str(i):int(np.sum(valid[:,i]&(corrections[:,i]>.03))) for i in range(4)},
            'max_correction_m':{str(i):float(np.nanmax(corrections[:,i])) for i in range(4)},
            'corrected_frames':{str(i):int(np.sum(valid[:,i]&(corrections[:,i]>0))) for i in range(4)},
            'rejected_penetration_frames':{str(i):int(rejected[:,i].sum()) for i in range(4)}}
    return constrained,raw,valid,errors,corrections,report
