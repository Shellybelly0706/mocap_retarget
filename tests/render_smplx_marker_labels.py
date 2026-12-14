#!/usr/bin/env python3
"""Label measured hand markers on close-up 3D SMPL-X renders for manual review."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def project(points,scene,width,height):
    import mujoco
    camera=mujoco.mjv_averageCamera(scene.camera[0],scene.camera[1])
    delta=points-camera.pos;forward=np.asarray(camera.forward);up=np.asarray(camera.up)
    right=np.cross(forward,up);depth=delta@forward
    near_x=(delta@right)*camera.frustum_near/depth
    near_y=(delta@up)*camera.frustum_near/depth
    plane_height=camera.frustum_top-camera.frustum_bottom
    plane_width=plane_height*width/height
    return np.stack(((near_x-camera.frustum_center)/plane_width*width+width/2,
        (camera.frustum_top-near_y)/plane_height*height),axis=-1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--result',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--frame',type=int,default=10);p.add_argument('--top-down',action='store_true',help='Look normally onto the dorsal hand surface, with fingers pointing up');a=p.parse_args()
    import cv2,mujoco
    from postprocessing.player.scene import Scene
    s=Scene(a.result,'mocap');s.set_frame(a.frame)
    names=list(s.z['raw_marker_names']);points=s.z['raw_markers'][a.frame]
    candidates=[i for i,n in enumerate(names) if n.startswith('Skeleton_Wen:') and ('CustomMarker' in n or n.rsplit(':',1)[-1] in ('HandIn','HandOut','RHandOut','LWristOut','RWristIn','RWristOut'))]
    wrists=s.renderer.body_mesh.joints[a.frame,[21,20]]
    clusters=np.linalg.norm(points[candidates,None]-wrists[None],axis=-1).argmin(axis=1)
    width,height=1000,850;pad=260;header=75
    s.model.vis.global_.offwidth=width;s.model.vis.global_.offheight=height
    r=mujoco.Renderer(s.model,height=height,width=width)
    a.output.mkdir(parents=True,exist_ok=True)
    palette=[(255,195,70),(70,210,255),(150,245,145),(245,130,220),(130,170,255),(250,165,100),(210,245,90),(190,150,255),(120,230,200),(235,180,180)]
    metadata={'aligned_frame':a.frame,'source_video_frame':int(s.z['source_video_frames'][a.frame]),'marker_labels':{},'scope':'Raw marker centres with original names; skin and coloured skeleton show the cached SMPL-X estimate. No marker relocation or image registration.'}
    try:
        for hand,side in enumerate(('right','left')):
            selected=[candidates[i] for i in np.flatnonzero(clusters==hand) if np.isfinite(points[candidates[i]]).all()]
            metadata['marker_labels'][side]=[names[i] for i in selected]
            centre=(points[selected].min(axis=0)+points[selected].max(axis=0))/2
            angles=(0,) if a.top_down else (0,270 if side=='right' else 90)
            for view,azimuth in enumerate(angles,1):
                s.camera.lookat[:]=centre;s.camera.distance=.42;s.camera.azimuth=azimuth;s.camera.elevation=-12
                s.model.geom_rgba[:,3]=0;s.model.skin_rgba[:]=[.78,.72,.66,1.]
                r.update_scene(s.data,camera=s.camera,scene_option=s.options)
                if a.top_down:
                    mesh=s.renderer.body_mesh;vertices=mesh.vertices[a.frame]
                    vertex=7500 if side=='right' else 4764
                    faces=mesh.faces[np.any(mesh.faces==vertex,axis=1)]
                    triangles=vertices[faces]
                    normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]).sum(axis=0)
                    normal/=np.linalg.norm(normal)
                    wrist,middle=(21,43) if side=='right' else (20,28)
                    up=mesh.joints[a.frame,middle]-mesh.joints[a.frame,wrist]
                    up-=normal*(up@normal);up/=np.linalg.norm(up)
                    # Preserve the measured world positions and the fitted skin;
                    # only rotate the observer camera into a dorsal view.
                    for camera in r.scene.camera:
                        camera.pos[:]=centre+.42*normal
                        camera.forward[:]=-normal;camera.up[:]=up
                        camera.frustum_center=0.
                colours={i:palette[k%len(palette)] for k,i in enumerate(selected)}
                for i in selected:
                    geom=r.scene.geoms[r.scene.ngeom];rgb=np.array(colours[i][::-1])/255
                    mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_SPHERE,np.full(3,.0035),points[i],np.eye(3).ravel(),np.r_[rgb,1.]);r.scene.ngeom+=1
                pixels=project(points[selected],r.scene,width,height)
                im=cv2.cvtColor(r.render(),cv2.COLOR_RGB2BGR)
                from postprocessing.rendering.skeleton import draw_hand_skeleton
                im=draw_hand_skeleton(im,s.renderer.body_mesh,a.frame,r.scene)
                canvas=np.full((height+header+55,width+2*pad,3),(30,28,25),np.uint8)
                canvas[header:header+height,pad:pad+width]=im
                title=f'{side.upper()} HAND'+(' | TOP DOWN' if a.top_down else '')+f' | marker names | frame {a.frame}'
                cv2.putText(canvas,title,(25,42),cv2.FONT_HERSHEY_SIMPLEX,.85,(245,245,245),2,cv2.LINE_AA)
                cv2.putText(canvas,'SMPL-X fitted skin and skeleton; dots are raw measured marker centres',(25,68),cv2.FONT_HERSHEY_SIMPLEX,.54,(190,190,190),1,cv2.LINE_AA)
                mid=float(np.median(pixels[:,0]))
                for left in (True,False):
                    group=[k for k in range(len(selected)) if (pixels[k,0]<=mid)==left]
                    group.sort(key=lambda k:pixels[k,1]);label_ys=np.linspace(header+95,header+height-70,len(group))
                    for k,yy in zip(group,label_ys):
                        i=selected[k];label=names[i].rsplit(':',1)[-1];colour=colours[i]
                        uv=np.rint(pixels[k]+[pad,header]).astype(int)
                        tx=15 if left else pad+width+18;end=(pad-12 if left else pad+width+10,int(yy)-6)
                        cv2.line(canvas,tuple(uv),end,colour,2,cv2.LINE_AA)
                        cv2.circle(canvas,tuple(uv),7,(255,255,255),-1,cv2.LINE_AA);cv2.circle(canvas,tuple(uv),5,colour,-1,cv2.LINE_AA)
                        cv2.putText(canvas,label,(tx,int(yy)),cv2.FONT_HERSHEY_SIMPLEX,.64,colour,2,cv2.LINE_AA)
                cv2.putText(canvas,'Original raw labels unchanged. Skeleton and skin are fitted estimates.',(25,height+header+32),cv2.FONT_HERSHEY_SIMPLEX,.6,(235,235,235),1,cv2.LINE_AA)
                filename=f'{side}_hand_labels_top_down.png' if a.top_down else f'{side}_hand_labels_view{view}.png'
                cv2.imwrite(str(a.output/filename),canvas)
    finally:r.close();s.renderer.close()
    (a.output/'marker_names.json').write_text(json.dumps(metadata,indent=2)+'\n');print(a.output)

if __name__=='__main__':main()
