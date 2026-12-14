"""Calibrated planar-tag camera pose candidates."""
import cv2
import numpy as np

from common.rigid import inverse_transform


def tag_camera(detections,k,d,world_tag):
    """Both planar candidates, refined in distorted pixels; reject below-plane poses."""
    h=.015;xyz=np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]])
    proposals=[]
    for tag in detections:
        if tag['id']!=4 or tag['hamming']!=0 or tag['margin']<20:continue
        xy=np.array(tag['corners']);ok,rvs,tvs,_=cv2.solvePnPGeneric(xyz,xy,k,d,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:continue
        for rv,tv in zip(rvs,tvs):
            rv,tv=cv2.solvePnPRefineLM(xyz,xy,k,d,rv,tv)
            ct=np.eye(4);ct[:3,:3]=cv2.Rodrigues(rv)[0];ct[:3,3]=tv.ravel()
            if np.any((xyz@ct[:3,:3].T+ct[:3,3])[:,2]<=0):continue
            wc=world_tag@inverse_transform(ct)
            if (wc[:3,3]-world_tag[:3,3])@(-world_tag[:3,2])<.15:continue
            err=np.linalg.norm(cv2.projectPoints(xyz,rv,tv,k,d)[0].reshape(-1,2)-xy,axis=1).mean()
            if err<1.:proposals.append((err,wc))
    return min(proposals,key=lambda x:x[0])[1] if proposals else np.full((4,4),np.nan)
