"""Detect cube image motion relative to other uncontacted cubes, not camera pose."""
import numpy as np


class ImageObjectMotion:
    def __init__(self,scale=.4):
        self.scale=scale;self.previous={};self.previous_contact=np.zeros(4,np.int8)

    def update(self,detections,contact):
        import cv2
        current={int(d['id']):np.asarray(d['corners'],float)*self.scale for d in detections if d['id'] in range(4)}
        stable=[j for j in current if j in self.previous and contact[j]!=1 and self.previous_contact[j]!=1]
        motion=np.full(4,np.nan)
        if len(stable)>=2:
            before=np.concatenate([self.previous[j] for j in stable]);after=np.concatenate([current[j] for j in stable])
            transform,inliers=cv2.findHomography(before,after,cv2.RANSAC,1.)
            if transform is not None and inliers is not None and int(inliers.sum())>=6:
                for j,quad in current.items():
                    if j in self.previous:
                        predicted=cv2.perspectiveTransform(self.previous[j].reshape(-1,1,2),transform).reshape(-1,2)
                        motion[j]=float(np.median(np.linalg.norm(predicted-quad,axis=1)))
        self.previous=current;self.previous_contact=np.asarray(contact).copy()
        return motion
