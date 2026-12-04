"""Conservative table-plane optical tracking between absolute tag observations."""
from __future__ import annotations

import numpy as np


def track_table_plane(video, direct_poses, camera_matrix, distortion, table_transform, detections):
    """Return camera poses with sources: 0 missing, 1 initial tag, 2 plane flow, 3 plane re-localization.

    Features on raised cubes are excluded. Mapped features are intersections with
    the known table plane; each PnP update requires spatially spread RANSAC
    inliers and a small source-frame motion. Absolute tag observations reanchor.
    No frame or timestamp is interpolated.
    """
    import cv2
    from scipy.spatial.transform import Rotation
    poses=np.asarray(direct_poses).copy()
    n=len(poses)
    sources=np.zeros(n,dtype=np.uint8)
    inlier_counts=np.zeros(n,dtype=np.int32)
    reprojection=np.full(n,np.nan)
    R=table_transform[:3,:3];origin=table_transform[:3,3];normal=R[:,2]
    local_quad=np.array([[-.9,0,0],[0,0,0],[0,.6,0],[-.9,.6,0]],float)
    world_quad=local_quad@R.T+origin
    capture=cv2.VideoCapture(str(video))
    previous_gray=None;previous_pose=None;points=None;world_points=None;previous_frame=-1
    orb=cv2.ORB_create(nfeatures=1200,edgeThreshold=8,fastThreshold=7)
    matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
    keyframes=[]
    raw_distortion=np.asarray(distortion).copy()
    rectify_maps=None
    distortion=np.zeros_like(raw_distortion)

    def world_to_camera(pose):
        rotation=pose[:3,:3].T
        return cv2.Rodrigues(rotation)[0],(-rotation@pose[:3,3]).reshape(3,1)

    for i in range(n):
        ok,image=capture.read()
        if not ok:raise ValueError(f'Table tracking video ended at {i}')
        if rectify_maps is None:
            rectify_maps=cv2.initUndistortRectifyMap(camera_matrix,raw_distortion,None,
                camera_matrix,(image.shape[1],image.shape[0]),cv2.CV_32FC1)
        image=cv2.remap(image,rectify_maps[0],rectify_maps[1],cv2.INTER_LINEAR)
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        pose=poses[i] if np.isfinite(poses[i]).all() else None
        if pose is not None:
            sources[i]=1
        elif previous_gray is not None and i-previous_frame<=15 and points is not None and len(points)>=12:
            flowed,status,_=cv2.calcOpticalFlowPyrLK(previous_gray,gray,points,None,
                winSize=(25,25),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
            back,status_back,_=cv2.calcOpticalFlowPyrLK(gray,previous_gray,flowed,None,
                winSize=(25,25),maxLevel=3)
            keep=(status.ravel()!=0)&(status_back.ravel()!=0)&(np.linalg.norm(back-points,axis=2).ravel()<1.0)
            image_points=flowed[keep].reshape(-1,2)
            coordinates=world_points[keep]
            if len(coordinates)>=12:
                rv,tv=world_to_camera(previous_pose)
                ok,rv,tv,inliers=cv2.solvePnPRansac(coordinates,image_points,camera_matrix,distortion,
                    rvec=rv,tvec=tv,useExtrinsicGuess=True,iterationsCount=100,
                    reprojectionError=2,confidence=.999,flags=cv2.SOLVEPNP_ITERATIVE)
                if ok and inliers is not None and len(inliers)>=12:
                    inds=inliers.ravel()
                    rv,tv=cv2.solvePnPRefineLM(coordinates[inds],image_points[inds],camera_matrix,distortion,rv,tv)
                    candidate=np.eye(4);candidate[:3,:3]=cv2.Rodrigues(rv)[0].T
                    candidate[:3,3]=-candidate[:3,:3]@tv.ravel()
                    projected=cv2.projectPoints(coordinates[inds],rv,tv,camera_matrix,distortion)[0].reshape(-1,2)
                    errors=np.linalg.norm(projected-image_points[inds],axis=1)
                    area=cv2.contourArea(cv2.convexHull(image_points[inds].astype(np.float32)))
                    move=np.linalg.norm(candidate[:3,3]-previous_pose[:3,3])
                    turn=Rotation.from_matrix(previous_pose[:3,:3].T@candidate[:3,:3]).magnitude()
                    height=normal@(candidate[:3,3]-origin)
                    if (area>1500 and np.median(errors)<1 and np.quantile(errors,.95)<2.5 and
                            move<min(.4,.12*(i-previous_frame)) and turn<np.deg2rad(min(45,15*(i-previous_frame))) and .2<height<2):
                        pose=candidate;poses[i]=pose;sources[i]=2
                        inlier_counts[i]=len(inds);reprojection[i]=np.median(errors)
        if pose is None and keyframes:
            # Re-localize against saved stationary plane texture, not tag IDs.
            keypoints,descriptors=orb.detectAndCompute(gray,None)
            if descriptors is not None:
                proposals=[]
                for key in keyframes:
                    pairs=matcher.knnMatch(descriptors,key['descriptors'],k=2)
                    good=[pair[0] for pair in pairs if len(pair)==2 and pair[0].distance<.72*pair[1].distance and pair[0].distance<55]
                    if len(good)>=12:proposals.append((len(good),key,good))
                for _,key,good in sorted(proposals,key=lambda x:x[0],reverse=True)[:3]:
                    xy=np.array([keypoints[m.queryIdx].pt for m in good],float)
                    xyz=np.array([key['world'][m.trainIdx] for m in good],float)
                    rv,tv=world_to_camera(key['pose'])
                    ok,rv,tv,inliers=cv2.solvePnPRansac(xyz,xy,camera_matrix,distortion,
                        rvec=rv,tvec=tv,useExtrinsicGuess=True,iterationsCount=200,
                        reprojectionError=2,confidence=.999,flags=cv2.SOLVEPNP_ITERATIVE)
                    if not ok or inliers is None or len(inliers)<12 or len(inliers)<.5*len(good):continue
                    inds=inliers.ravel()
                    rv,tv=cv2.solvePnPRefineLM(xyz[inds],xy[inds],camera_matrix,distortion,rv,tv)
                    candidate=np.eye(4);candidate[:3,:3]=cv2.Rodrigues(rv)[0].T
                    candidate[:3,3]=-candidate[:3,:3]@tv.ravel()
                    projected=cv2.projectPoints(xyz[inds],rv,tv,camera_matrix,distortion)[0].reshape(-1,2)
                    errors=np.linalg.norm(projected-xy[inds],axis=1)
                    area=cv2.contourArea(cv2.convexHull(xy[inds].astype(np.float32)))
                    height=normal@(candidate[:3,3]-origin)
                    if area>1500 and np.median(errors)<1 and np.quantile(errors,.95)<2.5 and .2<height<2 and np.linalg.norm(candidate[:3,3]-origin)<3:
                        pose=candidate;poses[i]=pose;sources[i]=3
                        inlier_counts[i]=len(inds);reprojection[i]=np.median(errors)
                        break
        if pose is None:
            # Keep the last observed keyframe briefly so one blurred frame does
            # not destroy tracking. Failed source frames remain missing.
            if i-previous_frame>15:
                previous_gray=None;previous_pose=None;points=None;world_points=None
            continue
        # Re-seed only inside the tabletop silhouette and outside cube masks.
        rv,tv=world_to_camera(pose)
        projected=cv2.projectPoints(world_quad,rv,tv,camera_matrix,distortion)[0].reshape(-1,2)
        mask=np.zeros(gray.shape,np.uint8)
        cv2.fillConvexPoly(mask,np.round(projected).astype(np.int32),255)
        for d in detections[i]:
            if d['id'] not in (0,1,2,3):continue
            corners=cv2.undistortPoints(np.asarray(d['corners'],dtype=float).reshape(-1,1,2),
                camera_matrix,raw_distortion,P=camera_matrix).reshape(-1,2);centre=corners.mean(axis=0)
            exclusion=centre+2.2*(corners-centre)
            cv2.fillConvexPoly(mask,np.round(exclusion).astype(np.int32),0)
        if i%15==0 or not keyframes:
            keys,descriptors=orb.detectAndCompute(gray,mask)
            if descriptors is not None and len(keys)>=12:
                pixels=np.array([k.pt for k in keys],float).reshape(-1,1,2)
                rays=np.column_stack([cv2.undistortPoints(pixels,camera_matrix,distortion).reshape(-1,2),np.ones(len(keys))])@pose[:3,:3].T
                scale=((origin-pose[:3,3])@normal)/(rays@normal)
                mapped=pose[:3,3]+scale[:,None]*rays
                local=(mapped-origin)@R
                keep=(scale>0)&(local[:,0]>=-.9)&(local[:,0]<=0)&(local[:,1]>=0)&(local[:,1]<=.6)
                if keep.sum()>=12:
                    keyframes.append({'descriptors':descriptors[keep].copy(),'world':mapped[keep].copy(),'pose':pose.copy()})
        features=cv2.goodFeaturesToTrack(gray,maxCorners=300,qualityLevel=.006,minDistance=7,mask=mask,blockSize=5)
        previous_gray=gray;previous_pose=pose;previous_frame=i
        if features is None:
            points=None;world_points=None;continue
        rays_c=np.column_stack([cv2.undistortPoints(features,camera_matrix,distortion).reshape(-1,2),np.ones(len(features))])
        rays_w=rays_c@pose[:3,:3].T
        denominator=rays_w@normal
        scale=((origin-pose[:3,3])@normal)/denominator
        mapped=pose[:3,3]+scale[:,None]*rays_w
        local=(mapped-origin)@R
        keep=(scale>0)&(local[:,0]>=-.9)&(local[:,0]<=0)&(local[:,1]>=0)&(local[:,1]<=.6)
        points=features[keep].astype(np.float32);world_points=mapped[keep]
    capture.release()
    return poses,sources,inlier_counts,reprojection
