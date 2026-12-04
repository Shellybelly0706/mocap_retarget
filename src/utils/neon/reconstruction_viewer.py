"""Independent Neon CAD playback in the fixed baseline table scene."""
from __future__ import annotations

import copy
import json
from pathlib import Path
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
    @property
    def orientation_mode(self):
        return 'imu'

    def __init__(self, result: Path, *, cube_gap_mode: str = "hold",
                 session: Path | None = None, smplx_model: Path | None = None,
                 upper_body_only: bool = True, glasses_mount: str = 'legacy',
                 max_mount_correction_m: float = .05, max_mount_correction_deg: float = 10.):
        import mujoco
        if cube_gap_mode not in {"hold", "hide"}:
            raise ValueError("Cube gap mode must be hold or hide")
        self.cube_gap_mode = cube_gap_mode
        self.label = 'Table test scene | Neon + cubes'
        self.show_table_frame = True
        self.show_cube_frames = True
        self.show_imu_frame = True
        self.show_trajectory = True
        self.show_detections = True
        self.avatar = None
        self.head_semantics = None
        self.session = None
        self.skeleton_xray = False
        self.glasses_mount = 'independent'
        self.residual_mount = None
        self.mount_calibration_error = ''
        self.result = Path(result).resolve()
        if (self.result/'INCOMPLETE').exists():
            raise ValueError('Reconstruction result is incomplete')
        self.report = json.loads((self.result/'calibration.json').read_text())
        geometry=json.loads((ASSETS_DIR/'neon/geometry.json').read_text())['camera_reference']
        self.p_g_i,self.r_g_i=imu_pose_in_cad(geometry['position_cad_m'],geometry['rotation_cad_from_opencv'])
        with np.load(self.result/'imu_reconstruction.npz',allow_pickle=False) as data:
            self.positions = data['imu_position_global_m'].copy()
            self.rotations = data['imu_rotation_global'].copy()
            self.valid = data['position_valid'].copy()
            self.stamps = data['video_timestamp_ns'].copy()
            self.source_frames = data['video_source_frame'].copy()
            self.initial_position = data['initial_imu_position_global_m'].copy()
            self.visual_imu = data['visual_imu_global'].copy()
            self.initial_tag_camera = data['direct_tag_camera_global'].copy()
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
        native_stamps = self.stamps.copy()
        self.cube_pose_history = self.cube_poses.copy()
        observed_sources = np.where(self.cube_valid, np.arange(n)[:,None], -1)
        held_sources = np.maximum.accumulate(observed_sources, axis=0)
        selected = np.arange(n)
        if session is not None:
            from utils.recording.session import load_session
            from utils.recording.test_scene_avatar import TestSceneAvatar, match_session_frames
            self.session = load_session(session)
            selected = match_session_frames(self.session, self.report, self.stamps)
            for name in ('positions', 'rotations', 'valid', 'stamps', 'source_frames',
                         'visual_imu', 'initial_tag_camera', 'residual', 'cube_poses', 'cube_valid', 'cube_errors',
                         'cube_corrections', 'camera_sources'):
                setattr(self, name, getattr(self, name)[selected].copy())
            n = len(selected)
            if smplx_model is None:
                smplx_model = ASSETS_DIR / 'avatar/smplx/SMPLX_NEUTRAL.npz'
            self.smplx_model_path=Path(smplx_model).resolve()
            from utils.smplx.models import SMPLX_TO_MUJOCO
            from utils.recording.head_marker_semantics import associate_head_markers
            # The glasses are worn on the face. The fixed factory/CAD mapping
            # defines head-front from Neon; Motive's HeadFront label never does.
            imu_from_head=self.r_g_i.T@SMPLX_TO_MUJOCO.T
            head_orientation=self.rotations@imu_from_head
            self.head_semantics=associate_head_markers(self.session.marker_names,
                                                       self.session.markers,self.rotations)
            self.avatar = TestSceneAvatar(self.session, smplx_model,
                                          upper_body_only=upper_body_only,
                                          head_rotations_world=head_orientation,
                                          head_semantics=self.head_semantics)
            self.label = ('Table | SMPL-X + measured head/Neon mount | Neon IMU rotation'
                          if self.report.get('position_source') == 'mocap_head_calibrated' else
                          'Table | SMPL-X visual retargeting + calibrated Neon | neutral dummy fingers')
            self.skeleton_xray = True
            self.skeleton_positions = self.avatar.positions
            self.skeleton_parents = self.avatar.avatar.parents
            self.skeleton_visible_joints = self.avatar.visible
        # Precompute from source order so seeks/backward steps cannot leak a
        # future observation into a missing frame. Saved poses/masks stay raw.
        self.cube_observed_sources = observed_sources[selected]
        self.cube_held_sources = held_sources[selected]
        self.set_cube_gap_mode(cube_gap_mode)
        self.times = (self.stamps-self.stamps[0])/1e9
        self.cube_history_times = (native_stamps-self.stamps[0])/1e9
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
        if self.avatar is not None:
            self.avatar.add_to_xml(xml)
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
        self.data = mujoco.MjData(self.model)
        self.options = mujoco.MjvOption()
        self.options.flags[mujoco.mjtVisFlag.mjVIS_SKIN] = 1
        self.options.skingroup[4] = 1
        self.options.geomgroup[2] = 1
        self.options.geomgroup[3] = int(self.avatar is not None)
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
                self.model.geom_rgba[geom,:3]=([.65,.68,.72] if self.avatar is not None
                                               else [.32,.35,.40])
        self.glasses_rgba = self.model.geom_rgba[self.glasses_geoms].copy()
        self.cube_mocap=[int(self.model.body(name).mocapid[0]) for name in self.cube_names]
        self.cube_geoms=[np.flatnonzero(self.model.geom_bodyid==self.model.body(name).id) for name in self.cube_names]
        self.cube_rgba=[self.model.geom_rgba[ids].copy() for ids in self.cube_geoms]
        if self.avatar is not None:
            self.avatar.bind(self.model, self.data)
            self._prepare_fusion_mount(max_mount_correction_m,max_mount_correction_deg)
            self.set_glasses_mount(glasses_mount)
        self.set_frame(0)
        self.camera=inspection_camera(self.model,self.data)
        table_top=self.data.geom_xpos[self.model.geom('table_top').id]
        self.camera.lookat[:]=(table_top+self.initial_position)/2
        table_rotation=self.data.site_xmat[self.model.site('table_frame').id].reshape(3,3)
        heading=np.degrees(np.arctan2(table_rotation[1,0],table_rotation[0,0]))
        self.camera.azimuth=heading+90
        self.camera.distance=2.1
        self.camera.elevation=-25

    def _prepare_fusion_mount(self,max_position,max_rotation):
        from utils.neon.residual_mount import legacy_head_from_glasses,calibrate_residual_mount
        from utils.neon.imu import camera_to_imu
        from utils.neon.imu_calibration import inverse_transform
        self.legacy_mount=legacy_head_from_glasses(self.avatar)
        self.fusion_head=np.tile(np.eye(4),(len(self.times),1,1))
        self.fusion_head[:,:3,3]=self.avatar.positions[:,15]
        self.fusion_head[:,:3,:3]=self.avatar.rotations[:,15]
        self.imu_from_camera=np.eye(4)
        self.imu_from_camera[:3,:3],self.imu_from_camera[:3,3]=camera_to_imu()
        cad_from_imu=np.eye(4)
        cad_from_imu[:3,:3],cad_from_imu[:3,3]=self.r_g_i,self.p_g_i
        initial_imu=np.full((len(self.times),4,4),np.nan)
        limit=int(self.report.get('calibration_paired_frame_limit',30))
        initial_imu[:limit]=self.initial_tag_camera[:limit]@inverse_transform(self.imu_from_camera)
        try:
            self.residual_mount=calibrate_residual_mount(
                self.fusion_head,initial_imu,self.legacy_mount,cad_from_imu,
                self.source_frames,self.stamps,frame_limit=limit,
                max_position_m=max_position,max_rotation_deg=max_rotation)
            if not self.residual_mount.accepted:
                self.mount_calibration_error='; '.join(self.residual_mount.rejection_reasons)
        except ValueError as error:
            self.mount_calibration_error=str(error)
        self._fusion_cache={}

    def set_glasses_mount(self,mode):
        """Only placement changes. Both options retain native IMU world rotation."""
        from utils.neon.residual_mount import fusion_sensor_positions
        if self.avatar is None:raise ValueError('Head/glasses fusion requires a paired mocap session')
        if mode not in {'legacy','calibrated'}:raise ValueError('Mount must be legacy or calibrated')
        if mode=='calibrated' and (self.residual_mount is None or not self.residual_mount.accepted):
            raise ValueError('Minor residual calibration rejected: '+self.mount_calibration_error)
        if mode not in self._fusion_cache:
            from utils.neon.camera import load_recording_camera_calibration
            from utils.neon.cube_reconstruction import reconstruct_cubes
            from utils.paths import BACKGROUND_ASSETS_DIR
            mount=self.legacy_mount if mode=='legacy' else self.residual_mount.calibrated
            positions=fusion_sensor_positions(self.fusion_head,self.rotations,mount,self.p_g_i,self.r_g_i)
            imu=np.tile(np.eye(4),(len(positions),1,1))
            imu[:,:3,3]=positions;imu[:,:3,:3]=self.rotations
            camera=imu@self.imu_from_camera
            factory=load_recording_camera_calibration(Path(self.report['recording']))
            table=np.asarray(json.loads((BACKGROUND_ASSETS_DIR/'test_scene/table_reference.json').read_text())['T_global_from_table'])
            cubes,_,valid,errors,corrections,_=reconstruct_cubes(
                [self.detections[int(i)] for i in self.source_frames],camera,
                np.full_like(camera,np.nan),factory.matrix,factory.distortion,table,
                self.report['cube_nominal_edge_lengths_m'],
                boundary_reference=self.report['cube_calibration']['tags'])
            history=np.full((len(self.cube_history_times),4,4,4),np.nan)
            history[self.source_frames]=cubes
            observed=np.where(valid,self.source_frames[:,None],-1)
            self._fusion_cache[mode]=(positions,cubes,valid,errors,corrections,history,observed)
        (self.positions,self.cube_poses,self.cube_valid,self.cube_errors,
         self.cube_corrections,self.cube_pose_history,self.cube_observed_sources)=self._fusion_cache[mode]
        self.cube_held_sources=np.maximum.accumulate(self.cube_observed_sources,axis=0)
        self.set_cube_gap_mode(self.cube_gap_mode)
        self.valid=np.isfinite(self.positions).all(axis=1)
        self.glasses_mount=mode
        self.label=f'Table | SMPL-X + Neon IMU | {mode} head/glasses mount'

    def save_residual_mount_calibration(self,path):
        if self.residual_mount is None:
            raise ValueError('Residual calibration unavailable: '+self.mount_calibration_error)
        import hashlib
        paths=[self.result/'imu_reconstruction.npz',self.session.directory/'frame_alignment.csv',
               self.session.directory/'mocap_aligned.csv',self.smplx_model_path]
        self.residual_mount.save(path,provenance=[{'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths])

    def save_head_marker_semantics(self,path):
        if self.head_semantics is None:raise ValueError('Head marker semantics require a paired session')
        import hashlib
        paths=[self.session.directory/'mocap_aligned.csv',self.session.directory/'frame_alignment.csv',
               self.result/'imu_calibration.json']
        self.head_semantics.save(path,self.source_frames,self.stamps,
            provenance=[{'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths])

    def set_cube_gap_mode(self, mode):
        if mode not in {'hold', 'hide'}:
            raise ValueError('Cube gap mode must be hold or hide')
        self.cube_gap_mode = mode
        self.cube_display_sources = (self.cube_held_sources if mode == 'hold'
                                     else self.cube_observed_sources)

    def set_frame(self, frame):
        import mujoco
        if not 0 <= frame < len(self.times):
            raise IndexError(frame)
        self.frame=frame
        self.position_observed=bool(self.valid[frame])
        p=self.positions[frame] if self.position_observed else self.initial_position
        # The calibrated Neon quaternion is the only replay rotation source.
        # Visual orientation remains a saved diagnostic, never a fallback.
        rotation = self.rotations[frame]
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
                pose=self.cube_pose_history[source,tag]
                self.data.mocap_pos[mocap]=pose[:3,3]
                self.data.mocap_quat[mocap]=Rotation.from_matrix(pose[:3,:3]).as_quat()[[3,0,1,2]]
            else:
                self.model.geom_rgba[ids,3]=0
        if self.avatar is not None:
            self.avatar.set_frame(frame)
        mujoco.mj_forward(self.model,self.data)
        if self.position_observed:
            np.testing.assert_allclose(self.data.body('neon_imu').xpos,self.positions[frame],atol=1e-10)
            np.testing.assert_allclose(self.data.body('neon_imu').xmat.reshape(3,3),rotation,atol=1e-10)

    def add_overlay(self, scene):
        import mujoco
        if self.avatar is not None and self.options.geomgroup[3]:
            self.avatar.raw_markers.add_head_labels(scene,self.frame)
        if self.show_table_frame:
            add_table_frame(scene,self.model,self.data)
        if self.show_cube_frames:
            add_cube_frames(scene, self.cube_pose_history, self.cube_display_sources[self.frame],
                            self.cube_valid[self.frame],
                            motion_states=self.cube_motion_states[self.frame] if hasattr(self,"cube_motion_states") else None)
        def connector(kind,a,b,color,width):
            if scene.ngeom >= scene.maxgeom:return
            g=scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g,kind,np.zeros(3),np.zeros(3),np.eye(3).reshape(-1),np.asarray(color,dtype=np.float32))
            mujoco.mjv_connector(g,kind,width,np.asarray(a),np.asarray(b))
            scene.ngeom+=1
        # Join only consecutive observed positions; never bridge a visibility gap.
        for i in range(1,self.frame+1) if self.show_trajectory else ():
            if self.valid[i] and self.valid[i-1]:
                connector(mujoco.mjtGeom.mjGEOM_LINE,self.positions[i-1],self.positions[i],[0,0.8,0.9,.7],2)
        p=self.positions[self.frame] if self.position_observed else self.initial_position
        for i,color in enumerate(([1,.1,.1,1],[.1,1,.1,1],[.1,.3,1,1])) if self.show_imu_frame else ():
            connector(mujoco.mjtGeom.mjGEOM_ARROW,p,p+.12*self.rotations[self.frame,:,i],color,.004)

    def annotate_video(self, image, size, *, hud_outside=False):
        """Use saved source detections for both live replay and paired previews."""
        import cv2
        height, width = image.shape[:2]
        if not self.show_detections:
            return cv2.resize(image, size)
        return annotate_tag_detections(
            cv2.resize(image, size), self.detections[int(self.source_frames[self.frame])],
            (width, height), frame=self.frame, times=self.times,
            sources=self.cube_display_sources[self.frame], observed=self.cube_valid[self.frame],
            errors=self.cube_errors[self.frame], source_times=self.cube_history_times,
            hud_outside=hud_outside, motion_states=getattr(self,"cube_motion_states",None)[self.frame] if hasattr(self,"cube_motion_states") else None)

    def status(self):
        sources = f'Neon {self.source_frames[self.frame]}'
        if self.session is not None:
            sources += f", Motive {self.session.mapping[self.frame]['mocap_source_frame']}"
        position_source = (f'{self.glasses_mount} head/glasses fusion' if self.avatar is not None else
                           self.report['camera_pose_sources'].get(str(self.camera_sources[self.frame]),'unknown'))
        reference = 'Motive-head' if self.report.get('position_source') == 'mocap_head_calibrated' else 'vision'
        return (f'Frame {self.frame}/{len(self.times)-1} | {self.times[self.frame]:.3f}s | {sources} | '
                + (f'{position_source} position + Neon IMU orientation | cubes observed {self.cube_valid[self.frame].sum()}/4, held {np.sum((self.cube_display_sources[self.frame]>=0)&~self.cube_valid[self.frame])} | cube support corrections >3cm: {np.sum(self.cube_corrections[self.frame]>.03)} | IMU/{reference} difference {self.residual[self.frame]:.1f} deg' if self.position_observed else
                   'Position unavailable; orientation axes at initial anchor (CAD hidden)'))

    def render(self, output):
        import cv2,mujoco
        from PIL import Image
        from utils.recording.rendering import render_mujoco
        with mujoco.Renderer(self.model,height=900,width=1200) as renderer:
            left=render_mujoco(self, renderer)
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
        cv2.putText(combined,'Cyan: sensor POSITION source | RGB: X / Y / Z | orientation: Neon IMU only',
                    (15,52),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
        if self.avatar is not None:
            cv2.rectangle(combined,(0,65),(1200,95),(20,20,20),-1)
            caption = (f'{self.glasses_mount.capitalize()} head/glasses mount | mocap position + native IMU rotation | no later tag updates'
                       if self.avatar is not None else
                       'SMPL-X: visual retargeting | dummy fingers follow wrists | visual tracker position')
            cv2.putText(combined,caption,
                        (15,86),cv2.FONT_HERSHEY_SIMPLEX,.53,(255,255,255),1,cv2.LINE_AA)
        output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(combined).save(output)
        return output

    def run(self):
        from utils.neon.reconstruction_player import NeonReconstructionPlayer
        NeonReconstructionPlayer(self).run()
