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
                      distortion, table_transform, edges, frame_limit=10,
                      boundary_reference=None, *, max_hamming=0, tag_face_up=True):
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
    options=[[[] for _ in range(4)] for _ in range(n)]
    for i,found in enumerate(detections):
        for d in found:
            tag=d['id']
            if tag not in range(4) or d['hamming']>max_hamming or d['margin']<20:
                continue
            points=np.asarray(d['corners'],float)
            if points.shape!=(4,2) or not np.isfinite(points).all():continue
            ok,rvecs,tvecs,_=cv2.solvePnPGeneric(unit_points,points,matrix,distortion,flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:continue
            candidates=[]
            for rv,tv in zip(rvecs,tvecs):
                rv,tv=cv2.solvePnPRefineLM(unit_points,points,matrix,distortion,rv,tv)
                rotation=cv2.Rodrigues(rv)[0]
                projected=cv2.projectPoints(unit_points,rv,tv,matrix,distortion)[0].reshape(4,2)
                error=float(np.sqrt(np.mean(np.sum((projected-points)**2,axis=1))))
                if not np.isfinite(error) or not np.isfinite(rotation).all() or error>1 or np.any((unit_points@rotation.T+tv.ravel())[:,2]<=0):continue
                # The printed outward normal is -tag Z in this convention.
                if np.dot(rotation[:,2],tv.ravel())<=0:continue
                pose=np.eye(4);pose[:3,:3]=rotation;pose[:3,3]=tv.ravel()
                candidates.append((error,pose))
            candidates.sort(key=lambda c:c[0])
            if not candidates:continue
            options[i][tag]=candidates
            scale_candidates=candidates
            if tag_face_up and np.isfinite(initial_camera_poses[i]).all():
                upward=[c for c in candidates if (-initial_camera_poses[i,:3,:3]@c[1][:3,2])@normal>0]
                if upward:scale_candidates=upward
            errors[i,tag],unit_poses[i,tag]=scale_candidates[0]
    boundaries=np.zeros(4)
    calibration=[]
    for tag,edge in enumerate(edges):
        if boundary_reference is not None:
            reference = boundary_reference[tag]
            boundary = float(reference['detection_boundary_m'])
            if (int(reference['tag_id']) != tag or
                    not np.isclose(reference['cube_edge_m'], edge) or
                    not .2 * edge < boundary < .9 * edge):
                raise ValueError(f'Cube {tag}: incompatible saved tag-scale reference')
            boundaries[tag] = boundary
            calibration.append({**reference, 'scale_source': reference.get('scale_source', 'provided saved cube calibration'),
                                'source_video_frames': []})
            continue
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
    face_rejected=np.zeros((n,4),bool)
    alternative_selected=np.zeros((n,4),bool)
    previous=[None]*4
    for i in range(n):
        if not np.isfinite(camera_poses[i]).all():continue
        for tag,edge in enumerate(edges):
            cube_tag=np.eye(4);cube_tag[:3,:3]=np.diag([1.,-1.,-1.])
            cube_tag[:3,3]=[0,0,edge/2+.00003]
            candidates=[]
            for index,(error,unit_pose) in enumerate(options[i][tag]):
                camera_tag=unit_pose.copy();camera_tag[:3,3]*=boundaries[tag]
                world_cube=camera_poses[i]@camera_tag@inverse_transform(cube_tag)
                if index==0:raw[i,tag]=world_cube
                if tag_face_up and world_cube[:3,2]@normal<=1e-6:continue
                candidates.append((error,world_cube,index))
            if not candidates:
                face_rejected[i,tag]=bool(options[i][tag])
                continue
            # Subpixel-equivalent planar solutions are resolved using the
            # last accepted orientation, not a single-frame lowest-error flip.
            best=min(c[0] for c in candidates)
            plausible=[c for c in candidates if c[0]<=best+.5]
            if previous[tag] is not None:
                from scipy.spatial.transform import Rotation
                chosen=min(plausible,key=lambda c:Rotation.from_matrix(previous[tag][:3,:3].T@c[1][:3,:3]).magnitude())
            elif i<frame_limit and tag_face_up:
                chosen=max(plausible,key=lambda c:c[1][:3,2]@normal)
            else:chosen=min(plausible,key=lambda c:c[0])
            error,world_cube,index=chosen
            alternative_selected[i,tag]=index!=0
            raw[i,tag]=world_cube;errors[i,tag]=error
            # This recording permits lift/tilt but all cubes must remain above
            # the table plane. Preserve rotation and any positive clearance;
            # record the minimum normal translation needed to remove penetration.
            pose,correction,accepted=prevent_table_penetration(
                raw[i,tag],edge,table_transform,max_correction=np.inf,plane_extends=True)
            corrections[i,tag]=correction
            if accepted:
                constrained[i,tag]=pose;valid[i,tag]=True;previous[tag]=pose
            else:
                rejected[i,tag]=True
    report={'tag_face_up_required':bool(tag_face_up),
            'planar_pose_policy':'Refine both IPPE solutions; require the printed face toward the observing camera and, for this tabletop setup, above the table hemisphere. Resolve subpixel ties with causal orientation continuity; never billboard the texture.',
            'face_down_rejected_frames':{str(j):int(face_rejected[:,j].sum()) for j in range(4)},
            'alternative_pose_selected_frames':{str(j):int(alternative_selected[:,j].sum()) for j in range(4)},
            'motion_mode':'full_6dof_with_unilateral_table_lower_bound','method':('Explicit physical tag boundaries; cube edge and print width kept separate' if boundary_reference is not None else 'Printed tag boundaries calibrated from initial resting heights'),
            'tags':calibration,'initial_resting_setting_assumed':boundary_reference is None,
            'physical_constraint':'Lifting and tilting are retained; only the lowest oriented-box vertex is constrained above the table plane. All normal corrections are recorded; values >3 cm are flagged as low confidence, not hidden.',
            'large_correction_frames':{str(i):int(np.sum(valid[:,i]&(corrections[:,i]>.03))) for i in range(4)},
            'max_correction_m':{str(i):float(np.nanmax(corrections[:,i])) if np.isfinite(corrections[:,i]).any() else None for i in range(4)},
            'corrected_frames':{str(i):int(np.sum(valid[:,i]&(corrections[:,i]>0))) for i in range(4)},
            'rejected_penetration_frames':{str(i):int(rejected[:,i].sum()) for i in range(4)}}
    return constrained,raw,valid,errors,corrections,report
