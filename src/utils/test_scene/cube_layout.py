"""Declared initial cube positions; subsequent motion uses the legacy pipeline."""
import json
from pathlib import Path

import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment

from utils.test_scene.pipeline import tag_camera
from utils.neon.cube_reconstruction import reconstruct_cubes
from utils.test_scene.geometry import cube_tag_references
from utils.neon.real2sim.projection import RectifiedView,table_corners


def known_layout_replay(z, observations, calibration, table, layout_path):
    """Use the declared FE/CB start only; never constrain later object motion.

    Independent table-outline/cube-tag geometry establishes IDs and tests candidate
    target occupancy. It is not substituted into the mounted camera rotation.
    Original mocap-based cube observations remain unchanged in the result.
    """
    layout=json.loads(Path(layout_path).read_text())
    names=list(layout['positions_table_m'])
    positions=np.array([layout['positions_table_m'][name] for name in names])
    n=len(z['timestamp_ns']);edges=np.array([.05,.05,.07,.07])
    tag_from_table=np.eye(4);tag_from_table[:3,:3]=np.diag([1.,-1.,-1.]);tag_from_table[:3,3]=[-.025,.025,.00003]
    view=RectifiedView(calibration)
    rgb_camera=np.full_like(z['mocap_camera'],np.nan)
    corners=table_corners(table)
    for i,quad in enumerate(z['table_quad'][:min(150,n)]):
        # A clipped/partial silhouette does not establish a full table anchor.
        if np.isfinite(quad).all() and np.all(quad>[2,2]) and np.all(quad<np.array(view.size)-3):
            ok,rvs,tvs,_=cv2.solvePnPGeneric(corners,quad,view.matrix,None,flags=cv2.SOLVEPNP_IPPE)
            candidates=[]
            if ok:
                for rv,tv in zip(rvs,tvs):
                    rv,tv=cv2.solvePnPRefineLM(corners,quad,view.matrix,None,rv,tv)
                    pose=np.eye(4);pose[:3,:3]=cv2.Rodrigues(rv)[0].T;pose[:3,3]=-pose[:3,:3]@tv.ravel()
                    height=table[:3,2]@(pose[:3,3]-table[:3,3])
                    if not .15<height<2.5:continue
                    delta=pose[:3,:3]@z['mocap_camera'][i,:3,:3].T
                    angle=np.arccos(np.clip((np.trace(delta)-1)/2,-1,1))
                    if angle<np.deg2rad(60):candidates.append((angle,pose))
            if candidates:rgb_camera[i]=min(candidates,key=lambda x:x[0])[1]
        # Match the existing initialization policy: later table tags remain
        # annotations and never update this diagnostic or the primary camera.
        if i<30 and not np.isfinite(rgb_camera[i]).all():
            rgb_camera[i]=tag_camera(observations[i],calibration.matrix,calibration.distortion,table@tag_from_table)
    rgb_cube,_,valid,_,_,_=reconstruct_cubes(observations,rgb_camera,np.full_like(rgb_camera,np.nan),
        calibration.matrix,calibration.distortion,table,edges,boundary_reference=cube_tag_references(),max_hamming=1)
    local=(rgb_cube[:,:,:3,3]-table[:3,3])@table[:3,:3]
    initial=np.nanmedian(local[:min(150,n),:,:2],axis=0)
    start_slots=[names.index(s) for s in ('F','E','C','B')]
    costs=np.linalg.norm(initial[:,None]-positions[None,start_slots,:2],axis=-1)
    if not np.isfinite(costs).all():
        raise ValueError('Need initial tag IDs and an RGB table anchor to identify the declared FE/CB occupancy')
    cube_ids,slot_ids=linear_sum_assignment(costs)
    if np.max(costs[cube_ids,slot_ids])>.05:
        raise ValueError('Decoded initial cube IDs do not agree with the specified FE/CB starting positions')
    assigned={int(c):start_slots[int(s)] for c,s in zip(cube_ids,slot_ids)}
    result=np.full_like(z['mocap_cube'],np.nan);states=np.zeros((n,4),np.uint8)
    slot_history=np.full((n,4),-1,np.int16)
    def pose_at(slot,j,yaw=0.):
        pose=np.eye(4);c,s=np.cos(yaw),np.sin(yaw)
        pose[:3,:3]=table[:3,:3]@np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        point=positions[slot].copy();point[2]=edges[j]/2
        pose[:3,3]=table[:3,:3]@point+table[:3,3]
        return pose
    initial_yaw=[]
    for j in range(4):
        good=np.flatnonzero(valid[:min(150,n),j])
        rotations=table[:3,:3].T@rgb_cube[good,j,:3,:3]
        yaw=np.arctan2(rotations[:,1,0],rotations[:,0,0])
        initial_yaw.append(float(np.arctan2(np.sin(yaw).mean(),np.cos(yaw).mean())))
    initial_poses=np.array([pose_at(assigned[j],j,initial_yaw[j]) for j in range(4)])
    result=seed_legacy_tracks(z['mocap_cube'],z['mocap_cube_valid'],initial_poses)
    states=np.where(z['mocap_cube_valid'],2,3).astype(np.uint8)
    states[0]=1
    slot_history[0]=[assigned[j] for j in range(4)]
    report={'source':'User-specified FE/CB starting centres; tag IDs, not colour, determine occupancy',
        'initial_tag_to_slot':{str(j):names[assigned[j]] for j in range(4)},
        'initial_assignment_error_m':{str(c):float(costs[c,s]) for c,s in zip(cube_ids,slot_ids)},
        'state_codes':{'1':'initial-position prior','2':'legacy observed update','3':'legacy world hold without a new observation'},
        'rgb_pose_use':'Full RGB table-outline/cube-tag geometry verifies occupancy only; initial table tags allowed in first 30 rows, never later. Never updates mounted camera or native IMU.',
        'pose_scope':'Grid is used only to seed initial poses. All subsequent updates and world holds follow the legacy test pipeline; no later grid snapping or target occupancy constraints.',
        'policy':'initial_only',
        'state_counts':{str(code):int(np.sum(states==code)) for code in range(1,4)}}
    return {'cube_initial_pose':initial_poses,'mocap_cube_layout':result,'cube_layout_state':states,'cube_layout_slot':slot_history,
            'layout_diagnostic_camera':rgb_camera,'layout_diagnostic_cube':rgb_cube},report


def seed_legacy_tracks(measurements, valid, initial):
    """The legacy tag/RGB update-and-world-hold rule, seeded at frame zero."""
    result=np.array(measurements,copy=True)
    previous=np.array(initial,copy=True)
    if result.ndim!=4 or previous.shape!=result.shape[1:]:
        raise ValueError('Initial poses must match the cube trajectory shape')
    for i in range(len(result)):
        if i:
            for j in range(result.shape[1]):
                if valid[i,j] and np.isfinite(measurements[i,j]).all():
                    previous[j]=measurements[i,j]
        result[i]=previous
    return result
