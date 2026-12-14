"""Fuse decoded cube tags with short-range RGB patch tracking; IDs stay anchored.

A tracked patch is an image observation, not a fresh AprilTag decode. Failure
leaves a gap. No table tag is used for camera updates.
"""
from pathlib import Path
import cv2
import numpy as np


def patch(gray, corners, size=96):
    q=np.asarray(corners,np.float32);centre=q.mean(axis=0)
    outer=centre+(q-centre)*(10/6)
    dest=np.array([[0,size-1],[size-1,size-1],[size-1,0],[0,0]],np.float32)
    h=cv2.getPerspectiveTransform(outer,dest)
    return cv2.warpPerspective(gray,h,(size,size))


def correlation(a,b):
    a=a.astype(float);b=b.astype(float);a-=a.mean();b-=b.mean()
    return float(np.sum(a*b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-8))


def seed_points(gray,q):
    mask=np.zeros(gray.shape,np.uint8);c=q.mean(axis=0)
    cv2.fillConvexPoly(mask,np.rint(c+(q-c)*1.5).astype('int32'),255)
    return cv2.goodFeaturesToTrack(gray,maxCorners=50,qualityLevel=.015,minDistance=3,mask=mask,blockSize=3)


def fuse_tag_observations(video, frames, detections):
    cap=cv2.VideoCapture(str(video));frames=np.asarray(frames,int)
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[0]));last=int(frames[0])-1
    tracks={};previous=None;observations=[];sources=np.zeros((len(frames),4),np.uint8)
    scores=np.full((len(frames),4),np.nan)
    for i,frame in enumerate(frames):
        while last<frame:
            ok,image=cap.read();last+=1
            if not ok:raise ValueError(f'Cannot read source video frame {frame}')
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);height,width=gray.shape
        decoded={d['id']:d for d in detections[i] if d['id'] in range(4) and d['hamming']==0 and d['margin']>=35 and d.get('decoded',True) and d.get('observation_source')!='rgb_track'}
        found=[dict(d) for d in detections[i] if d['id']==4]
        for tag in range(4):
            detection=decoded.get(tag);old=tracks.get(tag);q=None;template=None;score=0.;source=0
            if detection is not None:
                q=np.asarray(detection['corners'],np.float32)
                template=patch(gray,q);source=1;score=1.
            elif old is not None and previous is not None and old['points'] is not None and len(old['points'])>=6:
                points=old['points']
                flowed,status,_=cv2.calcOpticalFlowPyrLK(previous,gray,points,None,winSize=(21,21),maxLevel=3)
                back,backstatus,_=cv2.calcOpticalFlowPyrLK(gray,previous,flowed,None,winSize=(21,21),maxLevel=3)
                keep=(status.ravel()!=0)&(backstatus.ravel()!=0)&(np.linalg.norm(back-points,axis=2).ravel()<1.)
                if keep.sum()>=6:
                    a=points[keep].reshape(-1,2);b=flowed[keep].reshape(-1,2)
                    homography,inliers=cv2.findHomography(a,b,cv2.RANSAC,1.5)
                    if homography is not None and inliers is not None and inliers.sum()>=6:
                        inds=inliers.ravel().astype(bool)
                        coverage=abs(cv2.contourArea(cv2.convexHull(a[inds])))
                        q=cv2.perspectiveTransform(old['corners'][None],homography)[0]
                        area=abs(cv2.contourArea(q));oldarea=abs(cv2.contourArea(old['corners']))
                        score=correlation(patch(gray,q),old['template'])
                        motion=np.linalg.norm(q-old['corners'],axis=1).max()
                        if not (.5<area/max(oldarea,1)<2. and coverage>.25*oldarea and score>.72 and motion<100 and cv2.isContourConvex(q)):
                            q=None
                        else:source=2;template=old['template']
            if q is not None and (np.any(q[:,0]<3) or np.any(q[:,0]>width-4) or np.any(q[:,1]<3) or np.any(q[:,1]>height-4) or np.linalg.norm(q-np.roll(q,1,axis=0),axis=1).min()<6):
                q=None
            if q is None:
                tracks.pop(tag,None);continue
            tracks[tag]=dict(corners=q,template=template,points=seed_points(gray,q))
            if source==1:entry={**detection,'observation_source':'tag_decode','rgb_correlation':score}
            else:
                # Adapter fields let the existing PnP solver consume tracked corners.
                # The explicit source/decoded flag prevents treating it as a decode.
                entry=dict(id=tag,hamming=0,margin=40.,corners=q.tolist(),observation_source='rgb_track',decoded=False,rgb_correlation=score)
            found.append(entry);sources[i,tag]=source;scores[i,tag]=score
        observations.append(found);previous=gray
        if i%200==0:print('RGB tag fusion',i,len(frames),flush=True)
    cap.release()
    return observations,sources,scores
