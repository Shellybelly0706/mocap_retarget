"""Neutral SMPL-X body playback in the fixed table world, with dummy fingers."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from utils.avatars.pose import quaternions_aligning_z
from utils.neon.model import values
from utils.smplx.anatomy import LOWER_BODY_JOINTS, upper_body_faces
from utils.smplx.neutral import load_neutral_model, retarget_neutral
from utils.recording.raw_markers import RawMarkerLayer


def match_session_frames(session, report, native_stamps):
    """Use authoritative source IDs; never infer synchronization from duration."""
    from pathlib import Path
    source = session.report['sources']['neon_video']['path']
    if Path(source).resolve() != Path(report['video_file']).resolve():
        raise ValueError('Aligned mocap session and Neon reconstruction use different recordings')
    frames = np.asarray([int(row['neon_source_frame']) for row in session.mapping], dtype=int)
    stamps = np.asarray([int(row['timestamp_ns']) for row in session.mapping], dtype=np.int64)
    if (np.any(frames < 0) or np.any(frames >= len(native_stamps)) or
            np.any(np.diff(frames) <= 0) or not np.array_equal(native_stamps[frames], stamps)):
        raise ValueError('Aligned mapping does not match native Neon IDs and timestamps')
    return frames


class TestSceneAvatar:
    """Reusable visual retargeting; no marker fit or head/glasses attachment."""
    def __init__(self, session, model_path, *, upper_body_only=True,head_rotations_world=None,
                 head_semantics=None):
        self.session = session
        self.head_semantics=head_semantics
        self.raw_markers=RawMarkerLayer(session.marker_names,session.markers,head_semantics=head_semantics)
        self.avatar = avatar = load_neutral_model(model_path)
        names = {name: index for index, name in enumerate(session.marker_names)}
        if 'HeadTop' not in names or (head_rotations_world is None and 'HeadFront' not in names):
            raise ValueError('Avatar scale needs HeadTop; marker-driven head orientation also needs HeadFront')
        top = (head_semantics.positions[:,0] if head_semantics is not None
               else session.markers[:,names['HeadTop']])
        front = (head_semantics.positions[:,1] if head_semantics is not None else
                 session.markers[:,names['HeadFront']] if 'HeadFront' in names
                 else np.full_like(top,np.nan))
        complete = np.flatnonzero(np.isfinite(top).all(axis=1) &
                                  (np.ones(len(top),dtype=bool) if head_rotations_world is not None
                                   else np.isfinite(front).all(axis=1)))
        if not len(complete):
            raise ValueError('No complete head-marker reference for avatar retargeting')
        reference = int(complete[np.argmin(np.abs(session.times[complete] - .5))])
        self.reference = reference
        self.positions, self.rotations, self.scale = retarget_neutral(
            avatar, session.bones, top, front, reference, hand_mode='neutral',
            head_rotations_world=head_rotations_world)
        if not np.isfinite(self.positions).all() or not np.isfinite(self.rotations).all():
            raise ValueError('Avatar retargeting contains invalid source-driven poses')
        self.quats = Rotation.from_matrix(self.rotations.reshape(-1, 3, 3)).as_quat()[
            :, [3, 0, 1, 2]].reshape(-1, 55, 4)
        self.visible = np.ones(55, dtype=bool)
        if upper_body_only:
            self.visible[list(LOWER_BODY_JOINTS)] = False
        self.faces = (upper_body_faces(avatar.vertices, avatar.faces, avatar.joints)
                      if upper_body_only else avatar.faces)
        self.tracks = []
        self.segments = []

    def add_to_xml(self, xml):
        world, asset = xml.find('worldbody'), xml.find('asset')
        self.raw_markers.add_to_xml(xml)
        avatar = self.avatar
        for joint in range(55):
            name = f'paired_smplx_joint_{joint:02d}'
            body = ET.SubElement(world, 'body', name=name, mocap='true')
            self.tracks.append((name, self.positions[:, joint], self.quats[:, joint]))
            if self.visible[joint]:
                ET.SubElement(body, 'geom', name=name+'_point', type='sphere',
                              size='.004' if joint >= 25 else '.009',
                              rgba='.02 .15 1 1', group='2', contype='0', conaffinity='0')
            parent = int(avatar.parents[joint])
            if parent < 0 or not self.visible[joint] or not self.visible[parent]:
                continue
            vector = self.positions[:, joint] - self.positions[:, parent]
            lengths = np.linalg.norm(vector, axis=1)
            if np.any(lengths < 1e-9):
                continue
            segment = f'paired_smplx_link_{joint:02d}'
            link = ET.SubElement(world, 'body', name=segment, mocap='true')
            ET.SubElement(link, 'geom', name=segment, type='capsule',
                          size=f'{.003 if joint >= 25 else .005} {lengths[0]/2}',
                          rgba='.02 .15 1 1', group='2', contype='0', conaffinity='0')
            q = quaternions_aligning_z(vector)
            self.tracks.append((segment, (self.positions[:, joint] + self.positions[:, parent])/2, q))
            self.segments.append((segment, lengths/2))
        skin = ET.SubElement(asset, 'skin', name='paired_smplx_skin',
                             vertex=values(avatar.vertices*self.scale),
                             face=' '.join(map(str, self.faces.ravel())),
                             rgba='.72 .63 .56 .4', group='4')
        for joint in range(55):
            selected = np.flatnonzero(avatar.weights[:, joint] > 1e-8)
            ET.SubElement(skin, 'bone', body=f'paired_smplx_joint_{joint:02d}',
                          bindpos=values(avatar.joints[joint]*self.scale), bindquat='1 0 0 0',
                          vertid=' '.join(map(str, selected)),
                          vertweight=values(avatar.weights[selected, joint]))

    def bind(self, model, data):
        self.model, self.data = model, data
        self.track_ids = [(int(model.body(name).mocapid[0]), p, q) for name, p, q in self.tracks]
        self.segment_ids = [(model.geom(name).id, lengths) for name, lengths in self.segments]
        self.raw_markers.bind(model,data)

    def set_frame(self, frame):
        for body, positions, quats in self.track_ids:
            self.data.mocap_pos[body] = positions[frame]
            self.data.mocap_quat[body] = quats[frame]
        for geom, length in self.segment_ids:
            self.model.geom_size[geom, 1] = length[frame]
        self.raw_markers.set_frame(frame)
