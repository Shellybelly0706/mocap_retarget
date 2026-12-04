"""Image evidence for black-glove proximity, independent of world camera pose."""
import numpy as np


def image_hand_contact(image,cube_detections,scale=.4):
    """Return -1 unknown / 0 separated / 1 nearby glove for each known cube.

    This is a setup-specific black-glove cue, gated with mocap in the dynamics
    model. It is not a general hand detector or proof of physical contact.
    """
    import cv2
    small=cv2.resize(image,None,fx=scale,fy=scale)
    hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
    hue,saturation,value=cv2.split(hsv)
    coloured=(((hue<12)|(hue>165)|((hue>95)&(hue<135)))&(saturation>100)&(value>45))
    dark=((value<90)&~coloured).astype(np.uint8)
    quads={int(d['id']):np.asarray(d['corners'],float)*scale for d in cube_detections if d['id'] in range(4)}
    spans=[max(np.ptp(q,axis=0)) for q in quads.values()]
    for quad in quads.values():
        center=quad.mean(axis=0)
        radius=int(np.ceil(max(np.ptp(quad,axis=0))*1.5))
        cv2.circle(dark,tuple(np.rint(center).astype(int)),radius,0,-1)
    count,labels,stats,_=cv2.connectedComponentsWithStats(dark)
    threshold=max(100.,.5*np.median(np.square(spans))) if spans else 100.
    mask=np.zeros(dark.shape,np.uint8)
    for j in range(1,count):
        if stats[j,cv2.CC_STAT_AREA]>=threshold:mask[labels==j]=1
    distance=cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
    result=np.full(4,-1,np.int8)
    for tag,quad in quads.items():
        center=quad.mean(axis=0);x,y=np.rint(center).astype(int)
        if not (0<=x<small.shape[1] and 0<=y<small.shape[0]):continue
        span=max(np.ptp(quad,axis=0))
        result[tag]=int(distance[y,x]<=span*1.65+2)
    return result
