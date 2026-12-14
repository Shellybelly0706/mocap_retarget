"""Draw fitted SMPL-X upper-body joints in their recorded global frame."""
from functools import lru_cache
import numpy as np
from reconstruction.smplx.anatomy import LOWER_BODY_JOINTS

FINGER_NAMES=('thumb','index','middle','ring','little')
FINGER_COLOURS=((220,100,255),(70,235,100),(255,220,60),(50,180,255),(255,130,180)) # BGR


def hand_landmarks(mesh,frame):
    """Two sets of 21 actual fitted landmarks, including skin fingertip vertices."""
    from smplx.vertex_ids import vertex_ids
    ids=vertex_ids['smplx'];result=[]
    for side,wrist,start in (('l',20,25),('r',21,40)):
        points=[mesh.joints[frame,wrist]]
        for finger,offset in (('thumb',12),('index',0),('middle',3),('ring',9),('pinky',6)):
            points.extend(mesh.joints[frame,start+offset:start+offset+3])
            points.append(mesh.vertices[frame,ids[side+finger]])
        result.append(points)
    return np.asarray(result)


def project_view(points,scene,width,height):
    import mujoco
    camera=mujoco.mjv_averageCamera(scene.camera[0],scene.camera[1])
    delta=np.asarray(points)-camera.pos;forward=np.asarray(camera.forward);up=np.asarray(camera.up)
    right=np.cross(forward,up);depth=delta@forward;valid=depth>.001
    safe=np.where(valid,depth,1.)
    plane_height=camera.frustum_top-camera.frustum_bottom;plane_width=plane_height*width/height
    u=((delta@right)*camera.frustum_near/safe-camera.frustum_center)/plane_width*width+width/2
    v=(camera.frustum_top-(delta@up)*camera.frustum_near/safe)/plane_height*height
    pixels=np.stack((u-.5,v-.5),axis=-1);pixels[~valid]=np.nan
    return pixels


def draw_hand_skeleton(image,mesh,frame,scene,*,legend=True,opacity=.45):
    """Translucent, depth-independent hand overlay; never changes fitted poses."""
    import cv2
    if mesh is None or mesh.joints is None:return image
    background=image;image=image.copy()
    height,width=image.shape[:2];points=hand_landmarks(mesh,frame)
    uv=project_view(points.reshape(-1,3),scene,width,height).reshape(2,21,2)
    for side in range(2):
        for finger,colour in enumerate(FINGER_COLOURS):
            chain=[0,*range(1+finger*4,5+finger*4)]
            for a,b in zip(chain,chain[1:]):
                if not np.isfinite(uv[side,[a,b]]).all():continue
                pa,pb=[tuple(np.rint(np.clip(p,-100000,100000)).astype(int)) for p in uv[side,[a,b]]]
                cv2.line(image,pa,pb,(15,15,15),6,cv2.LINE_AA);cv2.line(image,pa,pb,colour,3,cv2.LINE_AA)
            for j in chain[1:]:
                if not np.isfinite(uv[side,j]).all():continue
                p=tuple(np.rint(np.clip(uv[side,j],-100000,100000)).astype(int))
                cv2.circle(image,p,4,(15,15,15),-1,cv2.LINE_AA);cv2.circle(image,p,2,colour,-1,cv2.LINE_AA)
    if legend:
        x=10
        for name,colour in zip(FINGER_NAMES,FINGER_COLOURS):
            cv2.putText(image,name,(x,height-12),cv2.FONT_HERSHEY_SIMPLEX,.40,(15,15,15),3,cv2.LINE_AA)
            cv2.putText(image,name,(x,height-12),cv2.FONT_HERSHEY_SIMPLEX,.40,colour,1,cv2.LINE_AA);x+=60
    return cv2.addWeighted(image,opacity,background,1-opacity,0)


@lru_cache(maxsize=1)
def upper_body_bones():
    from common.paths import SMPLX_ASSETS_DIR
    with np.load(SMPLX_ASSETS_DIR/'SMPLX_NEUTRAL.npz') as model:
        parents=model['kintree_table'][0].astype(np.int64)
    keep=set(range(55))-set(LOWER_BODY_JOINTS)
    return tuple((int(parents[child]),child) for child in sorted(keep)
                 if child>0 and int(parents[child]) in keep)


def add_upper_body_skeleton(scene,joints):
    """Observer-only bones and joints; no re-solving or camera-relative offsets."""
    import mujoco
    joints=np.asarray(joints)
    bones=upper_body_bones();indices=sorted({j for pair in bones for j in pair})
    required=len(bones)+len(indices)
    if scene.ngeom+required>scene.maxgeom:raise ValueError('Not enough observer geometry capacity for SMPL-X skeleton')
    for parent,child in bones:
        if not np.isfinite(joints[[parent,child]]).all():continue
        geom=scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array([.05,.9,1.,1.]))
        geom.category=mujoco.mjtCatBit.mjCAT_DECOR
        mujoco.mjv_connector(geom,mujoco.mjtGeom.mjGEOM_CAPSULE,.002 if child>=22 else .005,joints[parent],joints[child])
        scene.ngeom+=1
    for joint in indices:
        if not np.isfinite(joints[joint]).all():continue
        geom=scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_SPHERE,np.full(3,.0035 if joint>=22 else .009),joints[joint],np.eye(3).ravel(),np.array([1.,.75,.1,1.]))
        geom.category=mujoco.mjtCatBit.mjCAT_DECOR
        scene.ngeom+=1
