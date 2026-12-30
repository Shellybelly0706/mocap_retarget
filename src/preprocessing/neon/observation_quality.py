"""Observation-level tag checks for image-evidence cube tracking."""
import numpy as np


def observation_mask(valid, detections, image_size):
    observed = np.asarray(valid, dtype=bool).copy()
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
    return observed
