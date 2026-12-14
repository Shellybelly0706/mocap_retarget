"""Observation-level tag checks shared by reconstruction and replay."""
import numpy as np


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
