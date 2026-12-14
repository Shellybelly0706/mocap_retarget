#!/usr/bin/env python3
"""Compare wrist/forearm revisions on identical source frames and observer views."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('before','after','output'):p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--frames',type=int,nargs='+',default=[300,312,320,351,400,600,728]);a=p.parse_args()
    import cv2,mujoco
    from postprocessing.player.scene import Scene
    from postprocessing.rendering.skeleton import draw_hand_skeleton
    a.output.mkdir(parents=True,exist_ok=False)
    scenes=[Scene(path,'mocap') for path in (a.before,a.after)]
    renderers=[mujoco.Renderer(scene.model,height=480,width=640) for scene in scenes]
    video=cv2.VideoCapture(scenes[0].report['video']);provenance=[]
    try:
        for frame in a.frames:
            centre=scenes[0].renderer.body_mesh.joints[frame,[18,19,20,21]].mean(axis=0).astype(float)
            rows=[]
            for azimuth in (135,315):
                panels=[]
                for label,scene,renderer in zip(('before','after'),scenes,renderers):
                    scene.set_frame(frame);scene.camera.lookat[:]=centre
                    scene.camera.distance=1.15;scene.camera.elevation=-12;scene.camera.azimuth=azimuth
                    renderer.update_scene(scene.data,camera=scene.camera,scene_option=scene.options)
                    names=list(scene.z['raw_marker_names'])
                    wanted=['LUArmHigh','LElbowOut','LWristOut','CustomMarker8','RUArmHigh','RElbowOut','RWristIn','RWristOut','CustomMarker7']
                    points=scene.z['raw_markers'][frame,[names.index('Skeleton_Wen:'+n) for n in wanted]]
                    for point in points:
                        if not np.isfinite(point).all():continue
                        geom=renderer.scene.geoms[renderer.scene.ngeom]
                        mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_SPHERE,np.full(3,.004),point,np.eye(3).ravel(),np.array([1.,.8,.1,1.]));renderer.scene.ngeom+=1
                    image=draw_hand_skeleton(cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR),scene.renderer.body_mesh,frame,renderer.scene)
                    cv2.putText(image,f'{label} | frame {frame}',(12,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
                    panels.append(image)
                rows.append(np.hstack(panels))
            cv2.imwrite(str(a.output/f'frame_{frame:04d}_arms.jpg'),np.vstack(rows))
            native=int(scenes[0].z['source_video_frames'][frame]);video.set(cv2.CAP_PROP_POS_FRAMES,native);ok,image=video.read()
            if not ok:raise RuntimeError('Cannot decode exact source RGB frame')
            cv2.imwrite(str(a.output/f'frame_{frame:04d}_neon.jpg'),image)
            provenance.append({'aligned_frame':frame,'source_video_frame':native,'timestamp_ns':int(scenes[0].z['timestamp_ns'][frame])})
        for key in scenes[0].z.files:
            before,after=scenes[0].z[key],scenes[1].z[key]
            np.testing.assert_array_equal(before,after,err_msg=key)
        (a.output/'provenance.json').write_text(json.dumps({'frames':provenance,'all_scene_pose_arrays_identical':True,
            'scope':'Same-frame observer comparison; raw marker centres remain in original positions. RGB viewpoints differ. No fitted lag or camera correction.'},indent=2)+'\n')
    finally:
        video.release()
        for renderer in renderers:renderer.close()
        for scene in scenes:scene.renderer.close()
    print(a.output)


if __name__=='__main__':main()
