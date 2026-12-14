"""Locate the tabletop outline from the recorded image."""
from dataclasses import dataclass
import numpy as np


@dataclass
class TableObservation:
    mask: np.ndarray
    quad: np.ndarray | None
    confidence: float


def observe_table(image,seed=None):
    """White tabletop against green floor; return missing rather than a wall.

    Seed is the centroid of observed cube tags (or previous image observation),
    never the simulated projection. This dataset-specific colour segmentation
    is kept separate from camera fitting and exposes its confidence.
    """
    import cv2
    h,w=image.shape[:2];hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    binary=((hsv[:,:,1]<50)&(hsv[:,:,2]>150)).astype(np.uint8)
    # Remove thin bright legs/cables before filling small surface gaps.
    binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    choices=[]
    for contour in contours:
        area=cv2.contourArea(contour)
        if area<h*w*.015 or area>h*w*.65:continue
        hull=cv2.convexHull(contour)
        if seed is not None and cv2.pointPolygonTest(hull,tuple(map(float,seed)),False)<0:continue
        m=cv2.moments(hull)
        if m['m00']==0 or m['m01']/m['m00']<h*.30:continue
        choices.append((area,hull))
    empty=np.zeros((h,w),bool)
    if not choices:return TableObservation(empty,None,0.)
    _,hull=max(choices,key=lambda p:p[0]);mask=np.zeros((h,w),np.uint8)
    cv2.fillConvexPoly(mask,hull,1)
    # The physical front tag and side cut-outs can remove a corner from the
    # white region. Recover the rectangle by intersecting its long edge lines,
    # rather than treating a short bevel as an extra table edge.
    polygon=cv2.approxPolyDP(hull,cv2.arcLength(hull,True)*.006,True).reshape(-1,2).astype(float)
    while len(polygon)>4:
        lengths=np.linalg.norm(np.roll(polygon,-1,axis=0)-polygon,axis=1)
        j=int(np.argmin(lengths))
        if lengths[j]>.30*np.max(lengths):break
        a=polygon[(j-1)%len(polygon)];b=polygon[j]
        c=polygon[(j+1)%len(polygon)];d=polygon[(j+2)%len(polygon)]
        lines=np.column_stack([b-a,-(d-c)])
        if abs(np.linalg.det(lines))<1e-6:break
        intersection=a+np.linalg.solve(lines,c-a)[0]*(b-a)
        # Rotate so that the replaced short edge is first.
        polygon=np.roll(polygon,-j,axis=0)
        polygon=np.vstack([intersection,polygon[2:]])
    quad=None;confidence=0.
    if len(polygon)==4:
        area=cv2.contourArea(polygon.astype(np.float32));hull_area=cv2.contourArea(hull)
        confidence=min(area,hull_area)/max(area,hull_area)
        if (confidence>.90 and np.all(polygon[:,0]>3) and np.all(polygon[:,0]<w-4)
                and np.all(polygon[:,1]>3) and np.all(polygon[:,1]<h-4)):
            quad=polygon
    return TableObservation(mask.astype(bool),quad,float(confidence))
