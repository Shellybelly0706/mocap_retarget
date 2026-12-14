"""Cube-only image-motion tracking; the supplied mocap camera is immutable.

The placement experiment normally moves one cube at a time. Two agreeing
reference cubes define a local image homography; a target's sustained departure
is object-motion evidence. Missing/ambiguous evidence is held and labelled.
This homography is never converted into a camera pose or a world correction.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
import cv2
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class CubeTrackingSettings:
    reference_frames: int = 8
    reference_search_frames: int = 4
    image_ransac_px: float = .6
    motion_px: float = 2.
    motion_tag_fraction: float = .30
    quiet_px: float = 1.
    quiet_tag_fraction: float = .12
    moving_confirmation_frames: int = 4
    quiet_confirmation_frames: int = 6
    pose_time_constant_s: float = .06
    maximum_speed_m_s: float = 1.
    maximum_turn_deg_s: float = 240.
    maximum_support_correction_m: float = .03
    support_fit_error_px: float = 2.5
    maximum_supported_gap_m: float = .04


STATE_NAMES = {1:'initial/resting world pose', 2:'image-confirmed moving estimate',
               3:'image-stationary supported estimate', 4:'held; image/pose evidence missing',
               5:'held; motion awaiting confirmation', 6:'estimated placement transition',
               7:'image-stationary airborne estimate'}


def relative_motion(quads, settings=None):
    """Leave the target out of a robust fit to the other visible cube tags.

    Pixel coordinates must share a rectified canvas. Requiring at least two
    agreeing reference tags avoids treating one independently moving reference
    or a dark image patch as a scene-wide motion measurement.
    """
    cfg = settings or CubeTrackingSettings()
    quads = np.asarray(quads, float)
    if quads.ndim != 4 or quads.shape[1:] != (4,4,2):
        raise ValueError('Expected four tag quadrilaterals per source frame')
    n = len(quads)
    score = np.full((n,4), np.nan)
    fraction = np.full_like(score, np.nan)
    reference_count = np.zeros((n,4), np.uint8)
    reference_row = np.full((n,4), -1, np.int64)
    for i in range(cfg.reference_frames,n):
        for j in range(4):
            if not np.isfinite(quads[i,j]).all():
                continue
            for ref in range(i-cfg.reference_frames,
                             min(i, i-cfg.reference_frames+cfg.reference_search_frames)):
                good = np.isfinite(quads[ref]).all((1,2)) & np.isfinite(quads[i]).all((1,2))
                others = np.flatnonzero(good & (np.arange(4)!=j))
                if len(others)<2 or not good[j]:
                    continue
                a,b = quads[ref,others].reshape(-1,2), quads[i,others].reshape(-1,2)
                # Point RANSAC alone can choose a tied consensus containing
                # part of a moving tag. Compare complete-tag hypotheses and
                # score complete-tag hypotheses by their robust clipped residual.
                candidates=[]
                for pair in combinations(range(len(others)),2):
                    indices=np.concatenate([np.arange(k*4,(k+1)*4) for k in pair])
                    transform,_=cv2.findHomography(a[indices],b[indices],0)
                    if transform is None or not np.isfinite(transform).all():
                        continue
                    predicted=cv2.perspectiveTransform(a[None],transform)[0]
                    errors=np.linalg.norm(predicted-b,axis=-1).reshape(-1,4)
                    supported=np.max(errors,axis=1)<=cfg.image_ransac_px
                    if supported.sum()<2:
                        continue
                    cost=float(np.minimum(errors,cfg.image_ransac_px).sum())
                    candidates.append((-int(supported.sum()),cost,transform,supported))
                if not candidates:
                    continue
                _,_,transform,supported=min(candidates,key=lambda value:(value[1],value[0]))
                prediction = cv2.perspectiveTransform(quads[ref,j][None],transform)[0]
                error = np.median(np.linalg.norm(quads[i,j]-prediction,axis=-1))
                side = np.mean(np.linalg.norm(quads[i,j]-np.roll(quads[i,j],1,axis=0),axis=-1))
                score[i,j],fraction[i,j] = error,error/max(side,1.)
                reference_count[i,j],reference_row[i,j] = supported.sum(),ref
                break
    return dict(motion_px=score, motion_tag_fraction=fraction,
                reference_count=reference_count, reference_row=reference_row)


def _step_pose(current, target, dt, cfg):
    result = current.copy()
    alpha = -np.expm1(-dt/cfg.pose_time_constant_s)
    move = alpha*(target[:3,3]-current[:3,3])
    move *= min(1.,cfg.maximum_speed_m_s*dt/max(np.linalg.norm(move),1e-12))
    result[:3,3] += move
    turn = alpha*Rotation.from_matrix(current[:3,:3].T@target[:3,:3]).as_rotvec()
    turn *= min(1.,np.radians(cfg.maximum_turn_deg_s)*dt/max(np.linalg.norm(turn),1e-12))
    result[:3,:3] = current[:3,:3]@Rotation.from_rotvec(turn).as_matrix()
    return result


def supported_fit(rows, tag, quads, cameras, matrix, edges, table, seed, max_error):
    """Test an upright placement model against image corners with fixed cameras.

    This is an explicit support estimate. Reject it if the image evidence does
    not fit; quiet image motion alone never forces an airborne cube down.
    """
    from scipy.optimize import least_squares
    from utils.neon.real2sim.projection import project
    rows = np.asarray(rows, int)
    rows = rows[np.isfinite(quads[rows,tag]).all((1,2)) & np.isfinite(cameras[rows]).all((1,2))]
    if len(rows)<3:
        return None, float('nan')
    local = table[:3,:3].T@seed[:3,:3]
    position = (seed[:3,3]-table[:3,3])@table[:3,:3]
    x0 = np.r_[position[:2], np.arctan2(local[1,0],local[0,0])]
    edge = edges[tag]
    corners = np.array([[-.015,-.015,edge/2+.00003],[.015,-.015,edge/2+.00003],
                        [.015,.015,edge/2+.00003],[-.015,.015,edge/2+.00003]])
    def pose(x):
        value = np.eye(4)
        value[:3,:3] = table[:3,:3]@Rotation.from_euler('z',x[2]).as_matrix()
        value[:3,3] = table[:3,:3]@np.r_[x[:2],edge/2]+table[:3,3]
        return value
    def residual(x):
        value = pose(x)
        points = corners@value[:3,:3].T+value[:3,3]
        return np.concatenate([(project(points,cameras[i],matrix)-quads[i,tag]).ravel() for i in rows])
    fit = least_squares(residual,x0,loss='soft_l1',f_scale=1.,max_nfev=60)
    error = float(np.median(np.linalg.norm(residual(fit.x).reshape(-1,2),axis=-1)))
    result = pose(fit.x)
    # The table is finite. An observation outside it is not a tabletop placement.
    within = -.9+edge/2<=fit.x[0]<=-edge/2 and edge/2<=fit.x[1]<=.6-edge/2
    if not fit.success or not np.isfinite(error) or error>max_error or not within:
        return None,error
    return result,error


def reconstruct_tracks(times, measurements, valid, quads, cameras, matrix, table,
                       edges, initial_poses, settings=None):
    """Keep raw inputs intact; estimate object motion without a hand/contact mask."""
    from utils.neon.cube_reconstruction import prevent_table_penetration
    cfg = settings or CubeTrackingSettings()
    times = np.asarray(times,float)
    measurements,valid = np.asarray(measurements,float),np.asarray(valid,bool)
    if measurements.shape!=(len(times),4,4,4) or valid.shape!=(len(times),4) or np.any(np.diff(times)<=0):
        raise ValueError('Expected source-time cube poses and validity masks')
    initial = np.asarray(initial_poses,float)
    if initial.shape!=(4,4,4) or not np.isfinite(initial).all():
        raise ValueError('Four finite initial world poses are required')
    evidence = relative_motion(quads,cfg)
    out = np.full_like(measurements,np.nan)
    states = np.ones((len(times),4),np.uint8)
    moving = np.zeros(4,bool)
    high_count,quiet_count = np.zeros(4,int),np.zeros(4,int)
    current = initial.copy()
    placement = [None]*4
    placement_supported = np.zeros(4,bool)
    support_errors = np.full((len(times),4),np.nan)
    events = []
    for i in range(len(times)):
        dt = float(times[i]-times[i-1]) if i else 1/30
        for j,edge in enumerate(edges):
            score,frac = evidence['motion_px'][i,j],evidence['motion_tag_fraction'][i,j]
            known = np.isfinite(score)
            high = known and score>cfg.motion_px and frac>cfg.motion_tag_fraction
            quiet = known and (score<cfg.quiet_px or frac<cfg.quiet_tag_fraction)
            high_count[j] = high_count[j]+1 if high else 0
            quiet_count[j] = quiet_count[j]+1 if quiet else 0
            if not moving[j] and high_count[j]>=cfg.moving_confirmation_frames:
                moving[j]=True;placement[j]=None;quiet_count[j]=0
                events.append(dict(cube=j,row=i,event='image motion confirmed'))
            if moving[j] and quiet_count[j]>=cfg.quiet_confirmation_frames and quiet_count[j]%3==0:
                # Recent image-stationary samples test a support hypothesis.
                rows=np.arange(max(0,i-cfg.quiet_confirmation_frames+1),i+1)
                good = rows[valid[rows,j] & np.isfinite(measurements[rows,j]).all((1,2))]
                fitted,error = None,float('nan')
                if len(good)>=3:
                    samples = measurements[good,j]
                    normal = table[:3,2]
                    gap = (samples[:,:3,3]-table[:3,3])@normal-np.abs(normal@samples[:,:3,:3]).sum(1)*edge/2
                    if np.median(gap)<=cfg.maximum_supported_gap_m:
                        fitted,error=supported_fit(rows,j,quads,cameras,matrix,edges,table,current[j],cfg.support_fit_error_px)
                        placement_supported[j] = fitted is not None
                    else:
                        # An object can be held still in the air. Image quietness
                        # does not prove release or authorize a gravity drop.
                        fitted=np.eye(4)
                        fitted[:3,:3]=Rotation.from_matrix(samples[:,:3,:3]).mean().as_matrix()
                        fitted[:3,3]=np.median(samples[:,:3,3],axis=0)
                        placement_supported[j]=False
                support_errors[i,j]=error
                if fitted is not None:
                    placement[j]=fitted
                    moving[j]=False
                    event = 'image-stationary supported placement' if placement_supported[j] else 'image-stationary airborne estimate'
                    events.append(dict(cube=j,row=i,event=event,fit_error_px=error if np.isfinite(error) else None))
            state = 1
            if moving[j]:
                if known and valid[i,j] and np.isfinite(measurements[i,j]).all():
                    pose,_,accepted=prevent_table_penetration(measurements[i,j],edge,table,
                        max_correction=cfg.maximum_support_correction_m,plane_extends=False)
                    if accepted:
                        current[j]=_step_pose(current[j],pose,dt,cfg);state=2
                    else:
                        state=4
                else:
                    state=4
            elif placement[j] is not None:
                current[j]=_step_pose(current[j],placement[j],dt,cfg)
                delta=np.linalg.norm(current[j,:3,3]-placement[j][:3,3])
                turn=Rotation.from_matrix(current[j,:3,:3].T@placement[j][:3,:3]).magnitude()
                if delta<.0005 and turn<np.radians(.5):
                    current[j]=placement[j].copy();state=3 if placement_supported[j] else 7
                else:
                    state=6
            elif high:
                state=5
            elif not known:
                state=4
            # A missing or unconfirmed measurement never transports a cube with
            # the camera; its accepted WORLD target remains unchanged.
            out[i,j]=current[j];states[i,j]=state
    return out,states,{**evidence,'support_fit_error_px':support_errors},events
