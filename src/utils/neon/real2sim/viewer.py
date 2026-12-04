"""Replay saved real2sim poses in the existing MuJoCo / RGB / Player settings UI."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from utils.neon.reconstruction_viewer import NeonReconstructionScene


class Real2SimScene(NeonReconstructionScene):
    mount_modes=('hardcoded','calibrated','real2sim')
    def __init__(self,directory,*,glasses_mount='calibrated',cube_gap_mode='hold',smplx_model=None,upper_body_only=True):
        self.real2sim_directory=Path(directory).resolve()
        if (self.real2sim_directory/'INCOMPLETE').exists():raise ValueError('Real2sim run is incomplete')
        self.real2sim_report=json.loads((self.real2sim_directory/'report.json').read_text())
        self._real2sim_loaded=False
        report=self.real2sim_report
        import hashlib
        for source in report['sources']:
            path=Path(source['path'])
            if path.name in {'imu_reconstruction.npz','tag_detections.json','frame_alignment.csv','mocap_aligned.csv','calibration.bin','imu ps1.raw','table_reference.json'}:
                if hashlib.sha256(path.read_bytes()).hexdigest()!=source['sha256']:
                    raise ValueError(f'Changed source for real2sim replay: {path}')
        super().__init__(Path(report['result']),session=Path(report['session']),glasses_mount='legacy',
                         cube_gap_mode=cube_gap_mode,smplx_model=smplx_model,upper_body_only=upper_body_only)
        with np.load(self.real2sim_directory/'real2sim_poses.npz',allow_pickle=False) as data:
            self.real2sim_arrays={key:data[key].copy() for key in data.files}
        self.model.geom_rgba[self.model.geom('table_top').id]=[.82,.82,.80,1.]
        arrays=self.real2sim_arrays
        if not np.array_equal(arrays['source_video_frames'],self.source_frames) or not np.array_equal(arrays['timestamp_ns'],self.stamps):
            raise ValueError('Real2sim result does not match the authoritative source frame/timestamp mapping')
        self._legacy_rotations=self.rotations.copy()
        expected=arrays['world_registration_correction']@self._legacy_rotations
        if not np.allclose(arrays['world_imu'][:,:3,:3],expected,atol=1e-10):
            raise ValueError('Real2sim orientation is not native IMU plus a fixed registration')
        self._real2sim_history=np.full_like(self.cube_pose_history,np.nan)
        self._real2sim_history[self.source_frames]=arrays['world_cube']
        self.camera_alignment_report=None;self.camera_alignment_arrays=None
        alignment=self.real2sim_directory/'camera_alignment'
        if (alignment/'report.json').exists() and not (alignment/'INCOMPLETE').exists():
            self.camera_alignment_report=json.loads((alignment/'report.json').read_text())
            if hashlib.sha256((self.real2sim_directory/'real2sim_poses.npz').read_bytes()).hexdigest()!=self.camera_alignment_report['parent_pose_sha256']:
                raise ValueError('Camera alignment was fitted to a different parent reconstruction')
            with np.load(alignment/'camera_alignment.npz',allow_pickle=False) as data:
                self.camera_alignment_arrays={key:data[key].copy() for key in data.files}
            aligned=self.camera_alignment_arrays
            if not np.array_equal(aligned['source_video_frames'],self.source_frames) or not np.array_equal(aligned['timestamp_ns'],self.stamps):
                raise ValueError('Offline camera calibration changed source pairing')
            if not np.allclose(aligned['world_imu'][:,:3,:3],aligned['world_rotation_correction']@arrays['world_imu'][:,:3,:3],atol=1e-10):
                raise ValueError('Offline real2sim rotation is not native quaternion motion with a fixed registration')
        self._real2sim_loaded=True
        self.set_glasses_mount(glasses_mount)

    def set_glasses_mount(self,mode):
        if not getattr(self,'_real2sim_loaded',False):return super().set_glasses_mount('legacy' if mode=='hardcoded' else mode)
        if mode=='legacy':mode='hardcoded'  # Existing commands remain compatible.
        if mode=='hardcoded':
            self.rotations=self._legacy_rotations.copy()
            if hasattr(self,'cube_motion_states'):del self.cube_motion_states
            super().set_glasses_mount('legacy')
        elif mode in {'calibrated','real2sim'}:
            poses=self.real2sim_arrays if mode=='calibrated' else self.camera_alignment_arrays
            if poses is None:raise ValueError('Real2sim camera transform missing; run tests/evaluate_camera_alignment.py for this take')
            self.rotations=poses['world_imu'][:,:3,:3].copy()
            self.positions=poses['world_imu'][:,:3,3].copy()
        else:raise ValueError('Camera option must be hardcoded, calibrated or real2sim')
        arrays=self.real2sim_arrays
        # All three camera options inspect the same reconstructed world objects.
        # Re-solving cubes separately would conceal a camera-transform error.
        self.valid=np.isfinite(self.positions).all(axis=1)
        self.cube_poses=arrays['world_cube'].copy();self.cube_valid=arrays['cube_valid'].copy()
        if 'cube_motion_state' in arrays:self.cube_motion_states=arrays['cube_motion_state'].copy()
        self.cube_corrections=arrays['cube_table_correction_m'].copy();self.cube_errors=np.full(self.cube_valid.shape,np.nan)
        self.cube_pose_history=self._real2sim_history.copy()
        self.cube_observed_sources=np.where(self.cube_valid,self.source_frames[:,None],-1)
        self.cube_held_sources=np.maximum.accumulate(self.cube_observed_sources,axis=0)
        self.set_cube_gap_mode(self.cube_gap_mode)
        self.glasses_mount=mode
        self.label=f'Table | Camera {mode} | fixed transform + native Neon quaternions'
        self.set_frame(getattr(self,'frame',0))

    def set_cube_gap_mode(self,mode):
        super().set_cube_gap_mode(mode)
        if mode=='hold' and hasattr(self,'cube_motion_states'):
            # Physics estimates advance during interaction/settling even when
            # a tag is occluded. Measurement validity remains unchanged.
            self.cube_display_sources=np.broadcast_to(self.source_frames[:,None],self.cube_valid.shape).copy()

    def set_frame(self,frame):
        super().set_frame(frame)
        if not getattr(self,'_real2sim_loaded',False):return
        # Update the displayed head branch for the selected fixed IMU registration.
        # Original marker XYZ and body retargeting positions are untouched.
        import mujoco
        delta=self.rotations[frame]@self._legacy_rotations[frame].T
        origin=self.avatar.positions[frame,15]
        for joint in range(55):
            ancestor=joint
            while ancestor>0 and ancestor!=15:ancestor=int(self.avatar.avatar.parents[ancestor])
            if ancestor!=15:continue
            body=int(self.model.body(f'paired_smplx_joint_{joint:02d}').mocapid[0])
            self.data.mocap_pos[body]=origin+delta@(self.avatar.positions[frame,joint]-origin)
            self.data.mocap_quat[body]=Rotation.from_matrix(delta@self.avatar.rotations[frame,joint]).as_quat()[[3,0,1,2]]
        mujoco.mj_forward(self.model,self.data)

    def status(self):
        if not getattr(self,'_real2sim_loaded',False):return super().status()
        row=self.frame
        if self.glasses_mount in {'hardcoded','calibrated','real2sim'}:
            source=self.real2sim_arrays['cube_observation_source'][row]
            detected=int(np.sum(self.cube_valid[row]&(source==1)))
            tracked=int(np.sum(self.cube_valid[row]&(source==2)))
            held=int(np.sum(~self.cube_valid[row]&(self.cube_held_sources[row]>=0)))
            rgb=int(np.sum(self.cube_valid[row]&(source==3)))
            cubes=f'4 known cubes | tag {detected}, tracked {tracked}, initial RGB {rgb}, missing {held}'
            if hasattr(self,'cube_motion_states'):
                states=self.cube_motion_states[row]
                cubes+=f' | rest {(states==0).sum()} interaction {(states==1).sum()} settling {(states==2).sum()}'
        else:cubes=f'Legacy cubes: valid {self.cube_valid[row].sum()}/4'
        return f'Frame {row}/{len(self.times)-1} | {self.times[row]:.3f}s | Neon {self.source_frames[row]} | real2sim {self.glasses_mount} | {cubes} | native IMU rotation only'

    def annotate_video(self,image,size,*,hud_outside=False):
        if not getattr(self,'_real2sim_loaded',False):
            return super().annotate_video(image,size,hud_outside=hud_outside)
        import cv2
        from utils.neon.reconstruction_overlay import annotate_tag_detections
        if not self.show_detections:return cv2.resize(image,size)
        height,width=image.shape[:2]
        return annotate_tag_detections(cv2.resize(image,size),self.detections[int(self.source_frames[self.frame])],
            (width,height),frame=self.frame,times=self.times,sources=self.cube_display_sources[self.frame],
            observed=self.cube_valid[self.frame],errors=self.cube_errors[self.frame],
            source_times=self.cube_history_times,pose_sources=self.real2sim_arrays['cube_observation_source'][self.frame],hud_outside=hud_outside,
            motion_states=getattr(self,'cube_motion_states',None)[self.frame] if hasattr(self,'cube_motion_states') else None)

    def save_residual_mount_calibration(self,path):
        calibration=self.camera_alignment_report if self.glasses_mount=='real2sim' else self.real2sim_report['calibration']
        Path(path).write_text(json.dumps(calibration,indent=2)+'\n')

    def run(self):
        from utils.neon.reconstruction_player import NeonReconstructionPlayer
        class Real2SimPlayer(NeonReconstructionPlayer):
            def mount_summary(player):
                mode=player.scene.glasses_mount
                if mode=='hardcoded':return 'Hardcoded: original face-anchor placement and initial native-IMU world registration.'
                if mode=='real2sim':
                    report=player.scene.camera_alignment_report
                    score=report['evaluation']['real2sim']['held_out']['median']
                    return (f"Real2sim: offline fixed transform; held-out corner error {score:.1f} px. "
                            f"Recommended default: {report['recommended_default']}. Quaternion samples unchanged.")
                fit=player.scene.real2sim_report['calibration']
                return (f"Calibrated: first-window table/tag fit {fit['fitted_reprojection_rmse_px']:.2f} px; fixed raw-marker lever arms and world registration. "
                        'Native quaternions and manufacturer camera/IMU geometry remain fixed.')
            def build_footer(player):
                from tkinter import ttk
                ttk.Label(player.root,textvariable=player.mount_notice,wraplength=1250).pack(anchor='w',padx=15)
                ttk.Label(player.root,text='REST / INTERACTION / SETTLING are model states; TAG / TRACKED are image evidence. Camera projection errors remain visible in the report.').pack(anchor='w',padx=15)
        Real2SimPlayer(self).run()
