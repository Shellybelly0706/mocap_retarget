"""Causal SE(3) replay smoothing with world-space holds and outlier confirmation.

Derived display estimates only. Source poses, timestamps and native quaternions
remain untouched. Cube world targets stop updating when observations are lost; display easing
finishes toward that fixed target.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class FilterSettings:
    tau_s: float
    max_speed_m_s: float
    max_angular_speed_deg_s: float
    jump_m: float
    jump_deg: float
    deadband_m: float = 0.
    deadband_deg: float = 0.


CUBE_FILTER = FilterSettings(.14, .6, 180., .06, 25., .002, 1.)
CAMERA_FILTER = FilterSettings(.08, 1.2, 240., .08, 15.)


def rotation_delta(a, b):
    return Rotation.from_matrix(a.T @ b).as_rotvec()


def smooth_track(times, poses, observed, settings, *, preserve_rotation=False,
                 table=None, edge=None):
    """Low-pass translation and shortest-path rotation, with no extrapolation.

    A large measurement jump needs two consistent observations within 0.25s.
    Reacquisition uses one frame's dt, so an occlusion cannot create a large step.
    An optional oriented-box support correction preserves lifts and tilts.
    """
    times=np.asarray(times,float);poses=np.asarray(poses,float)
    observed=np.asarray(observed,bool)
    if len(times)!=len(poses) or observed.shape!=(len(times),) or np.any(np.diff(times)<=0):
        raise ValueError('Expected strictly increasing timestamps and one validity per pose')
    output=np.full_like(poses,np.nan);states=np.zeros(len(times),np.uint8)
    # states: 0 missing; 1 observed; 2 held; 3 outlier awaiting confirmation
    previous=None;last_measurement=None;pending=None;pending_time=-np.inf
    nominal=float(np.median(np.diff(times))) if len(times)>1 else 1/30
    for i,pose in enumerate(poses):
        finite=np.isfinite(pose).all()
        if previous is None:
            if finite:
                previous=pose.copy();last_measurement=pose.copy();states[i]=1 if observed[i] else 2
            else:continue
        else:
            if not (finite and observed[i]):
                states[i]=2
                if times[i]-pending_time>.25:pending=None
            else:
                movement=np.linalg.norm(pose[:3,3]-last_measurement[:3,3])
                turn=np.linalg.norm(rotation_delta(last_measurement[:3,:3],pose[:3,:3]))
                jump=movement>settings.jump_m or (not preserve_rotation and turn>np.radians(settings.jump_deg))
                confirmed=pending is not None and times[i]-pending_time<=.25 and np.linalg.norm(pose[:3,3]-pending[:3,3])<settings.jump_m and (preserve_rotation or np.linalg.norm(rotation_delta(pending[:3,:3],pose[:3,:3]))<np.radians(settings.jump_deg))
                if jump and not confirmed:
                    pending=pose.copy();pending_time=times[i];states[i]=3
                else:
                    pending=None;last_measurement=pose.copy();states[i]=1
            # The target stays fixed in WORLD coordinates across a gap. Finish
            # easing to that accepted target; do not freeze halfway to it merely
            # because the next frame fails to decode. Never use missing placeholders.
            target=last_measurement
            dt=min(float(times[i]-times[i-1]),max(nominal,.05))
            alpha=-np.expm1(-dt/settings.tau_s)
            delta=target[:3,3]-previous[:3,3];distance=np.linalg.norm(delta)
            if distance>settings.deadband_m:
                step=alpha*delta
                step*=min(1.,settings.max_speed_m_s*dt/max(np.linalg.norm(step),1e-12))
                previous[:3,3]+=step
            if not preserve_rotation:
                rv=rotation_delta(previous[:3,:3],target[:3,:3]);angle=np.linalg.norm(rv)
                if angle>np.radians(settings.deadband_deg):
                    step=alpha*rv
                    step*=min(1.,np.radians(settings.max_angular_speed_deg_s)*dt/max(np.linalg.norm(step),1e-12))
                    previous[:3,:3]=previous[:3,:3]@Rotation.from_rotvec(step).as_matrix()
        if preserve_rotation and finite:
            previous[:3,:3]=pose[:3,:3]
        if table is not None:
            normal=table[:3,2];height=normal@(previous[:3,3]-table[:3,3])
            extent=np.abs(normal@previous[:3,:3])@np.full(3,edge/2)
            previous[:3,3]+=normal*max(0.,extent-height)
        output[i]=previous
    return output,states


def observation_mask(z, detections, image_size, *, visual):
    key='visual_cube_valid' if visual else 'cube_valid'
    raw_key='visual_cube_raw' if visual else 'world_cube_raw'
    observed=np.asarray(z[key],bool).copy() if key in z else np.isfinite(z[raw_key]).all(axis=(-1,-2))
    width,height=image_size
    for i,found in enumerate(detections):
        quality=np.zeros(4,bool)
        for detection in found:
            tag=detection['id']
            if tag not in range(4):continue
            corners=np.asarray(detection['corners'],float)
            if corners.shape!=(4,2) or not np.isfinite(corners).all():continue
            sides=np.linalg.norm(corners-np.roll(corners,1,axis=0),axis=1)
            quality[tag]=(detection['hamming']==0 and detection['margin']>=40 and sides.min()>=6 and
                          np.all(corners[:,0]>=4) and np.all(corners[:,0]<=width-5) and
                          np.all(corners[:,1]>=4) and np.all(corners[:,1]<=height-5))
        observed[i]&=quality
    correction='visual_cube_support_correction_m' if visual else 'cube_support_correction_m'
    if correction in z:
        # For image-validated fusion, a support discrepancy is camera/depth
        # uncertainty, not evidence that a visible cube disappeared. Keep the
        # correction in diagnostics instead of freezing a stale world pose.
        if not (visual and 'cube_rgb_sources' in z):
            observed &= np.isfinite(z[correction]) & (z[correction]<=.03)
    return observed


def smooth_replay(z, detections, image_size, table, edges):
    """Precompute immutable filtered arrays: seeking never changes the result."""
    times=(z['timestamp_ns']-z['timestamp_ns'][0])/1e9
    result={};states={};observations={}
    for visual in (False,True):
        camera='visual_camera' if visual else 'world_camera';cubes='visual_cube' if visual else 'world_cube'
        result[camera],states[camera]=smooth_track(times,z[camera],np.isfinite(z[camera]).all(axis=(1,2)),CAMERA_FILTER,preserve_rotation=not visual)
        observed=observation_mask(z,detections,image_size,visual=visual);observations[cubes]=observed
        result[cubes]=np.full_like(z[cubes],np.nan);states[cubes]=np.zeros(observed.shape,np.uint8)
        measurements=np.array(z[cubes],copy=True);settings=CUBE_FILTER
        if visual and 'cube_rgb_sources' in z:
            # Apply the camera's display correction to CURRENT observations only.
            # Otherwise independently filtered camera/object world trajectories
            # create artificial relative image motion. Missing cubes never receive
            # this correction: their accepted world-space targets stay frozen.
            for i in np.flatnonzero(np.isfinite(z[camera]).all(axis=(1,2))):
                delta=result[camera][i]@np.linalg.inv(z[camera][i])
                for j in np.flatnonzero(observed[i]):measurements[i,j]=delta@measurements[i,j]
            settings=FilterSettings(.06,1.,240.,.12,35.,.001,.5)
        for j,edge in enumerate(edges):
            result[cubes][:,j],states[cubes][:,j]=smooth_track(times,measurements[:,j],observed[:,j],settings,table=table,edge=edge)
    return result,states,observations
