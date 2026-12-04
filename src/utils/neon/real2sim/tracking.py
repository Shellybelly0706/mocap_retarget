"""Four persistent cube identities with short, checked image tracks through gaps."""
import numpy as np


class CubeImageTracker:
    def __init__(self,max_gap_frames=15,scale=.4):
        self.max_gap_frames=max_gap_frames;self.scale=scale
        self.previous=None;self.points={};self.age={}

    def update(self,bgr,detections):
        import cv2
        gray=cv2.cvtColor(cv2.resize(bgr,None,fx=self.scale,fy=self.scale),cv2.COLOR_BGR2GRAY)
        candidates={}
        for d in detections:
            if d['id'] in range(4) and d['hamming']<=1 and d['margin']>=35:
                key=(d['hamming'],-d['margin'])
                if d['id'] not in candidates or key<candidates[d['id']][0]:candidates[d['id']]=(key,d)
        output=[];sources=np.zeros(4,np.uint8)
        next_points={};next_age={}
        for tag in range(4):
            if tag in candidates:
                d=dict(candidates[tag][1]);p=np.asarray(d['corners'],np.float32)*self.scale
                output.append(d);sources[tag]=1;next_points[tag]=p;next_age[tag]=0
            elif self.previous is not None and tag in self.points and self.age[tag]<self.max_gap_frames:
                before=self.points[tag].reshape(-1,1,2)
                after,status,error=cv2.calcOpticalFlowPyrLK(self.previous,gray,before,None,winSize=(15,15),maxLevel=3)
                if after is None:continue
                back,status_back,_=cv2.calcOpticalFlowPyrLK(gray,self.previous,after,None,winSize=(15,15),maxLevel=3)
                if back is None:continue
                p=after.reshape(4,2);fb=np.linalg.norm(back-before,axis=2).ravel()
                a=abs(cv2.contourArea(before));b=abs(cv2.contourArea(after))
                valid=(status.all() and status_back.all() and fb.max()<1.0 and error.max()<25
                       and a>3 and .6<b/a<1.6 and cv2.isContourConvex(p.astype(np.float32))
                       and np.all(p>=1) and np.all(p[:,0]<gray.shape[1]-1) and np.all(p[:,1]<gray.shape[0]-1))
                if valid:
                    output.append(dict(id=tag,hamming=0,margin=100.,corners=(p/self.scale).tolist(),observation='optical_flow',age=self.age[tag]+1))
                    sources[tag]=2;next_points[tag]=p;next_age[tag]=self.age[tag]+1
        self.previous=gray;self.points=next_points;self.age=next_age
        return output,sources
