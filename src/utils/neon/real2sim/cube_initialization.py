"""Initialize the known four resting cubes from RGB when tags are unreadable.

This is an explicitly marked image estimate, not a decoded tag observation.
It uses the known initial tabletop contact, cube sizes and unique colour/size
inventory. It never applies a contact constraint during subsequent lifting.
"""
import numpy as np
from scipy.optimize import minimize
from .observations import cube_colour_mask
from .projection import project


def _side_mask(center,yaw,edge,world_table,camera,matrix,size):
    import cv2
    c,s=np.cos(yaw),np.sin(yaw)
    rotation=world_table[:3,:3]@np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    local=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])*edge/2
    vertices=local@rotation.T+center
    mask=np.zeros((size[1],size[0]),np.uint8)
    for face,normal in [([0,1,5,4],[0,-1,0]),([1,2,6,5],[1,0,0]),([2,3,7,6],[0,1,0]),([3,0,4,7],[-1,0,0])]:
        if np.dot(rotation@normal,camera[:3,3]-vertices[face].mean(axis=0))<=0:continue
        points=project(vertices[face],camera,matrix)
        if np.isfinite(points).all():cv2.fillConvexPoly(mask,np.rint(points).astype(np.int32),1)
    return mask.astype(bool),rotation


def initialize_cubes(image,table_mask,camera,matrix,world_table,existing):
    """Use frame zero only. No future pose or later tag enters initialization."""
    import cv2
    size=(image.shape[1],image.shape[0]);poses=np.asarray(existing).copy();reports=[]
    normal=world_table[:3,2];origin=world_table[:3,3]
    for colour,ids in [('red',[0,2]),('blue',[1,3])]:
        mask=cube_colour_mask(image,colour)&table_mask
        count,labels,stats,centroids=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        components=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=8]
        components=sorted(components,key=lambda i:stats[i,cv2.CC_STAT_AREA],reverse=True)[:2]
        if len(components)!=2:continue
        # Big cube has the larger coloured side area in the initial resting view.
        for tag,component in zip(ids[::-1],components):
            if np.isfinite(poses[tag]).all():continue
            target=labels==component;centroid=centroids[component]
            edge=.05 if tag<2 else .07
            ray=camera[:3,:3]@np.linalg.solve(matrix,np.r_[centroid,1.])
            denominator=normal@ray
            if abs(denominator)<1e-8:continue
            distance=(edge/2-normal@(camera[:3,3]-origin))/denominator
            if distance<=0:continue
            initial=camera[:3,3]+distance*ray
            local=world_table[:3,:3].T@(initial-origin)
            if not (-.95<local[0]<.05 and -.05<local[1]<.65):continue
            def objective(parameters):
                center=origin+world_table[:3,:3]@np.array([parameters[0],parameters[1],edge/2+.00003])
                predicted,_=_side_mask(center,parameters[2],edge,world_table,camera,matrix,size)
                union=np.count_nonzero(predicted|target)
                return 1-np.count_nonzero(predicted&target)/max(union,1)
            bounds=[(max(-.9,local[0]-.10),min(0.,local[0]+.10)),(max(0.,local[1]-.10),min(.6,local[1]+.10)),(-np.pi/4,np.pi/4)]
            choices=[]
            for yaw in [-.5,0,.5]:
                fitted=minimize(objective,[local[0],local[1],yaw],method='Powell',bounds=bounds,
                                options={'maxiter':35,'xtol':.0005,'ftol':.001})
                choices.append(fitted)
            fitted=min(choices,key=lambda fit:fit.fun);iou=1-fitted.fun
            if iou<.30:continue
            center=origin+world_table[:3,:3]@np.array([*fitted.x[:2],edge/2+.00003])
            _,rotation=_side_mask(center,fitted.x[2],edge,world_table,camera,matrix,size)
            poses[tag]=np.eye(4);poses[tag,:3,:3]=rotation;poses[tag,:3,3]=center
            reports.append(dict(tag_id=tag,source='initial RGB coloured side silhouette + known resting height',
                                colour_silhouette_iou=float(iou),yaw_is_ambiguous_modulo_90_degrees=True,
                                initial_tabletop_contact_assumed=True))
    return poses,reports
