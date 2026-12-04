"""Independent Neon CAD playback in the fixed baseline table scene."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from utils.avatars.table_scene import TABLE_SCENE_DIR, add_table_frame, inspection_camera
from utils.neon.imu import imu_pose_in_cad
from utils.neon.reconstruction_overlay import add_cube_frames, annotate_tag_detections
from utils.paths import ASSETS_DIR


def _expanded_xml(path):
    """Resolve includes and asset files without depending on the launch cwd."""
    path = Path(path).resolve()
    root = ET.parse(path).getroot()
    for element in root.iter():
        if element.tag in {"mesh", "texture"} and "file" in element.attrib:
            element.set("file", str((path.parent / element.attrib["file"]).resolve()))
    def expand(parent):
        for child in list(parent):
            if child.tag == "include":
                included = _expanded_xml(path.parent / child.attrib['file'])
                index = list(parent).index(child)
                parent.remove(child)
                for item in list(included):
                    parent.insert(index, item)
                    index += 1
            else:
                expand(child)
    expand(root)
    return root


class NeonReconstructionScene:
    def __init__(self, result: Path, *, cube_gap_mode: str = "hold"):
        import mujoco
        if cube_gap_mode not in {"hold", "hide"}:
            raise ValueError("Cube gap mode must be hold or hide")
        self.cube_gap_mode = cube_gap_mode
        self.result = Path(result).resolve()
        self.report = json.loads((self.result/'calibration.json').read_text())
        with np.load(self.result/'imu_reconstruction.npz',allow_pickle=False) as data:
            self.positions = data['imu_position_global_m'].copy()
            self.rotations = data['imu_rotation_global'].copy()
            self.valid = data['position_valid'].copy()
            self.stamps = data['video_timestamp_ns'].copy()
            self.source_frames = data['video_source_frame'].copy()
            self.initial_position = data['initial_imu_position_global_m'].copy()
            self.visual_imu = data['visual_imu_global'].copy()
            self.residual = data['orientation_residual_degrees'].copy()
            self.cube_poses = data['cube_pose_global'].copy()
            self.cube_valid = data['cube_position_valid'].copy()
            self.cube_errors = data['cube_reprojection_error_px'].copy()
            self.cube_corrections = data['cube_penetration_correction_m'].copy()
            self.camera_sources = data['camera_pose_source'].copy()
        n = len(self.stamps)
        self.detections = json.loads((self.result / 'tag_detections.json').read_text())
        if len(self.detections) != n:
            raise ValueError('Tag detections and original video frame count disagree')
        if (self.positions.shape != (n,3) or self.rotations.shape != (n,3,3) or
                not np.array_equal(self.source_frames,np.arange(n)) or np.any(np.diff(self.stamps)<=0)):
            raise ValueError('Reconstruction frame IDs, times or poses are inconsistent')
        if not np.isfinite(self.rotations).all() or not np.isfinite(self.positions[self.valid]).all():
            raise ValueError('Reconstruction contains invalid observed poses')
        if np.any(np.isfinite(self.positions[~self.valid])):
            raise ValueError('Missing tag positions must remain NaN')
        if self.cube_valid.shape != (n, 4) or self.cube_poses.shape != (n, 4, 4, 4):
            raise ValueError("Cube reconstruction frame dimensions are inconsistent")
        if not np.isfinite(self.cube_poses[self.cube_valid]).all():
            raise ValueError("Observed cube poses must be finite")
        # Precompute from source order so seeks/backward steps cannot leak a
        # future observation into a missing frame. Saved poses/masks stay raw.
        observed_sources=np.where(self.cube_valid,np.arange(n)[:,None],-1)
        self.cube_display_sources=(np.maximum.accumulate(observed_sources,axis=0)
                                   if cube_gap_mode == "hold" else observed_sources)
        self.times = (self.stamps-self.stamps[0])/1e9
        xml = _expanded_xml(TABLE_SCENE_DIR/'scene.xml')
        neon = _expanded_xml(ASSETS_DIR/'neon/neon.xml')
        for child in neon.find('asset'):
            xml.find('asset').append(copy.deepcopy(child))
        xml.append(copy.deepcopy(neon.find('custom')))
        glasses = copy.deepcopy(neon.find('worldbody/body'))
        glasses.set('mocap','true')
        glasses.set('pos','0 0 0')
        glasses.set('quat','1 0 0 0')
        xml.find('worldbody').append(glasses)
        self.cube_names=['cube_red_5cm','cube_blue_5cm','cube_red_7cm','cube_blue_7cm']
        for name in self.cube_names:
            body=xml.find(f".//body[@name='{name}']")
            for joint in list(body.findall('freejoint')):
                body.remove(joint)
            body.set('mocap','true')
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model,self.data)
        marker=self.model.site('table_apriltag_4_reference').id
        expected=np.asarray(self.report['T_global_from_tag'])
        if (not np.allclose(self.data.site_xpos[marker],expected[:3,3],atol=1e-9) or
                not np.allclose(self.data.site_xmat[marker].reshape(3,3),expected[:3,:3],atol=1e-9)):
            raise ValueError('Saved reconstruction and current table/tag reference disagree; reconstruct with the current reference')
        # Settle the four illustrative cubes; do not integrate reconstructed IMU motion.
        mujoco.mj_step(self.model,self.data,nstep=1000)
        self.mocap_id = int(self.model.body('neon_glasses').mocapid[0])
        self.glasses_geoms = [i for i in range(self.model.ngeom) if self.model.geom(i).name.startswith('neon_')]
        # Slightly lift CAD display brightness against the dark scene background.
        for geom in self.glasses_geoms:
            if self.model.geom(geom).name.startswith('neon_frame_'):
                self.model.geom_rgba[geom,:3]=[.32,.35,.40]
        self.glasses_rgba = self.model.geom_rgba[self.glasses_geoms].copy()
        self.orientation_mode='imu'
        geometry=json.loads((ASSETS_DIR/'neon/geometry.json').read_text())['camera_reference']
        self.p_g_i,self.r_g_i=imu_pose_in_cad(geometry['position_cad_m'],geometry['rotation_cad_from_opencv'])
        self.cube_mocap=[int(self.model.body(name).mocapid[0]) for name in self.cube_names]
        self.cube_geoms=[np.flatnonzero(self.model.geom_bodyid==self.model.body(name).id) for name in self.cube_names]
        self.cube_rgba=[self.model.geom_rgba[ids].copy() for ids in self.cube_geoms]
        self.set_frame(0)
        self.camera=inspection_camera(self.model,self.data)
        table_top=self.data.geom_xpos[self.model.geom('table_top').id]
        self.camera.lookat[:]=(table_top+self.initial_position)/2
        table_rotation=self.data.site_xmat[self.model.site('table_frame').id].reshape(3,3)
        heading=np.degrees(np.arctan2(table_rotation[1,0],table_rotation[0,0]))
        self.camera.azimuth=heading+90
        self.camera.distance=2.1
        self.camera.elevation=-25

    def set_frame(self, frame):
        import mujoco
        if not 0 <= frame < len(self.times):
            raise IndexError(frame)
        self.frame=frame
        self.position_observed=bool(self.valid[frame])
        p=self.positions[frame] if self.position_observed else self.initial_position
        rotation = self.visual_imu[frame,:3,:3] if self.orientation_mode=='vision' and self.position_observed else self.rotations[frame]
        r_g=rotation@self.r_g_i.T
        self.data.mocap_pos[self.mocap_id]=p-r_g@self.p_g_i
        self.data.mocap_quat[self.mocap_id]=Rotation.from_matrix(r_g).as_quat()[[3,0,1,2]]
        self.model.geom_rgba[self.glasses_geoms]=self.glasses_rgba
        # Unknown positions are never displayed as a reconstructed glasses pose.
        if not self.position_observed:
            self.model.geom_rgba[self.glasses_geoms,3]=0
        for tag,mocap in enumerate(self.cube_mocap):
            ids=self.cube_geoms[tag]
            self.model.geom_rgba[ids]=self.cube_rgba[tag]
            source=int(self.cube_display_sources[frame,tag])
            if source >= 0:
                pose=self.cube_poses[source,tag]
                self.data.mocap_pos[mocap]=pose[:3,3]
                self.data.mocap_quat[mocap]=Rotation.from_matrix(pose[:3,:3]).as_quat()[[3,0,1,2]]
            else:
                self.model.geom_rgba[ids,3]=0
        mujoco.mj_forward(self.model,self.data)
        if self.position_observed:
            np.testing.assert_allclose(self.data.body('neon_imu').xpos,self.positions[frame],atol=1e-10)
            np.testing.assert_allclose(self.data.body('neon_imu').xmat.reshape(3,3),rotation,atol=1e-10)

    def add_overlay(self, scene):
        import mujoco
        add_table_frame(scene,self.model,self.data)
        add_cube_frames(scene, self.cube_poses, self.cube_display_sources[self.frame],
                        self.cube_valid[self.frame])
        def connector(kind,a,b,color,width):
            if scene.ngeom >= scene.maxgeom:return
            g=scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g,kind,np.zeros(3),np.zeros(3),np.eye(3).reshape(-1),np.asarray(color,dtype=np.float32))
            mujoco.mjv_connector(g,kind,width,np.asarray(a),np.asarray(b))
            scene.ngeom+=1
        # Join only consecutive observed positions; never bridge a visibility gap.
        for i in range(1,self.frame+1):
            if self.valid[i] and self.valid[i-1]:
                connector(mujoco.mjtGeom.mjGEOM_LINE,self.positions[i-1],self.positions[i],[0,0.8,0.9,.7],2)
        p=self.positions[self.frame] if self.position_observed else self.initial_position
        for i,color in enumerate(([1,.1,.1,1],[.1,1,.1,1],[.1,.3,1,1])):
            connector(mujoco.mjtGeom.mjGEOM_ARROW,p,p+.12*self.rotations[self.frame,:,i],color,.004)

    def annotate_video(self, image, size):
        """Use saved source detections for both live replay and paired previews."""
        import cv2
        height, width = image.shape[:2]
        return annotate_tag_detections(
            cv2.resize(image, size), self.detections[int(self.source_frames[self.frame])],
            (width, height), frame=self.frame, times=self.times,
            sources=self.cube_display_sources[self.frame], observed=self.cube_valid[self.frame],
            errors=self.cube_errors[self.frame])

    def status(self):
        return (f'Frame {self.frame}/{len(self.times)-1} | {self.times[self.frame]:.3f}s | '
                + (f'{["missing","initial tag","table-plane flow","table-plane re-localization"][self.camera_sources[self.frame]]} position + {self.orientation_mode} orientation | cubes observed {self.cube_valid[self.frame].sum()}/4, held {np.sum((self.cube_display_sources[self.frame]>=0)&~self.cube_valid[self.frame])} | cube support corrections >3cm: {np.sum(self.cube_corrections[self.frame]>.03)} | IMU delta {self.residual[self.frame]:.1f} deg' if self.position_observed else
                   'Position unavailable; orientation axes at initial anchor (CAD hidden)'))

    def render(self, output):
        import cv2,mujoco
        from PIL import Image
        with mujoco.Renderer(self.model,height=900,width=1200) as renderer:
            renderer.update_scene(self.data,camera=self.camera)
            self.add_overlay(renderer.scene)
            left=renderer.render().copy()
        video=cv2.VideoCapture(self.report['video_file'])
        video.set(cv2.CAP_PROP_POS_FRAMES,int(self.source_frames[self.frame]))
        ok,right=video.read();video.release()
        if not ok:raise ValueError('Cannot read original source frame')
        right=cv2.cvtColor(self.annotate_video(right,(1200,900)),cv2.COLOR_BGR2RGB)
        combined=np.concatenate([left,right],axis=1)
        cv2.rectangle(combined,(0,0),(1200,65),(20,20,20),-1)
        header=(f'Frame {self.frame}/{len(self.times)-1} | {self.times[self.frame]:.3f}s | '
                f'{self.orientation_mode} orientation | observed {self.cube_valid[self.frame].sum()}/4 | '
                f'held {np.sum((self.cube_display_sources[self.frame]>=0)&~self.cube_valid[self.frame])}')
        cv2.putText(combined,header,(15,27),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
        cv2.putText(combined,'Cube-centre axes: X red | Y green | Z blue (toward top tag)',
                    (15,52),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
        output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(combined).save(output)
        return output

    def run(self):
        import cv2,mujoco.viewer
        state={'playing':True,'frame':self.frame,'changed':True,'refresh':True}
        def key(key):
            if key in (32,):state['playing']=not state['playing']
            elif key==262:state['frame']=min(len(self.times)-1,state['frame']+1);state['playing']=False
            elif key==263:state['frame']=max(0,state['frame']-1);state['playing']=False
            elif key==268:state['frame']=0
            elif key in (ord('V'),ord('v')):
                self.orientation_mode='vision' if self.orientation_mode=='imu' else 'imu'
                state['frame']=self.frame
            state['refresh']=True
            state['changed']=True
        capture=cv2.VideoCapture(self.report['video_file'])
        print('Space: play/pause | Left/Right: step | Home: restart | V: IMU/visual orientation comparison | Esc: close | mouse: orbit/pan/zoom')
        print('Cube-centre axes: X red | Y green | Z blue (toward top tag); HELD labels indicate frozen poses')
        with mujoco.viewer.launch_passive(self.model,self.data,key_callback=key) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:]=self.camera.lookat
                viewer.cam.distance=self.camera.distance
                viewer.cam.azimuth=self.camera.azimuth
                viewer.cam.elevation=self.camera.elevation
            previous=time.monotonic();clock=float(self.times[self.frame]);shown=-1
            while viewer.is_running():
                now=time.monotonic()
                if state['changed']:
                    clock=float(self.times[state['frame']]);state['changed']=False
                elif state['playing']:
                    clock=min(float(self.times[-1]),clock+now-previous)
                    state['frame']=min(len(self.times)-1,int(np.searchsorted(self.times,clock,side='right')-1))
                    if clock>=self.times[-1]:state['playing']=False
                previous=now
                frame=state['frame']
                if shown>=0 and cv2.getWindowProperty('Neon source video',cv2.WND_PROP_VISIBLE)<1:
                    break
                if frame!=shown or state['refresh']:
                    state['refresh']=False
                    with viewer.lock():self.set_frame(frame)
                    capture.set(cv2.CAP_PROP_POS_FRAMES,int(self.source_frames[frame]))
                    ok,image=capture.read()
                    if not ok:raise ValueError('Cannot read source video frame')
                    image=self.annotate_video(image,(960,720))
                    cv2.imshow('Neon source video',image)
                    shown=frame
                with viewer.lock():
                    viewer.user_scn.ngeom=0
                    self.add_overlay(viewer.user_scn)
                viewer.sync()
                pressed=cv2.waitKey(1)&0xff
                if pressed==27:break
                if pressed==32:key(32)
                elif pressed==ord('v'):key(ord('v'))
                elif pressed==ord('a'):key(263)
                elif pressed==ord('d'):key(262)
                elif pressed==ord('r'):key(268)
                time.sleep(1/120)
        capture.release();cv2.destroyAllWindows()
