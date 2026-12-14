"""Display an already fitted body mesh on its exact globally aligned timeline."""
import xml.etree.ElementTree as ET
import numpy as np


class WorldBodyMesh:
    def __init__(self, path):
        with np.load(path) as cache:
            self.vertices = cache['vertices']
            self.joints = cache['joints'] if 'joints' in cache else None
            self.faces = cache['faces']
            self.timestamps = cache['timestamp_ns']
            self.source_frames = cache['source_video_frames']
        if self.vertices.ndim != 3 or not np.isfinite(self.vertices).all():
            raise ValueError('Body cache must contain finite globally registered vertices')
        if self.joints is not None and (self.joints.shape[:1]!=self.vertices.shape[:1] or
                self.joints.shape[1:]!=(55,3) or not np.isfinite(self.joints).all()):
            raise ValueError('Skeleton must contain 55 finite SMPL-X joints on the mesh timeline')
        from reconstruction.smplx.anatomy import neutral_upper_body_faces
        self.faces = neutral_upper_body_faces(self.faces)
        self.upper_body_only = True

    def add_to_xml(self, root):
        ET.SubElement(root.find('worldbody'), 'body', name='fitted_body_world')
        skin = ET.SubElement(root.find('asset'), 'skin', name='fitted_body_skin', group='4',
            rgba='.72 .63 .56 .65', vertex=' '.join(map(str,self.vertices[0].ravel())),
            face=' '.join(map(str,self.faces.ravel())))
        count = self.vertices.shape[1]
        ET.SubElement(skin, 'bone', body='fitted_body_world', bindpos='0 0 0',
            bindquat='1 0 0 0', vertid=' '.join(map(str,range(count))),
            vertweight=' '.join(['1']*count))

    def set_frame(self, model, frame):
        # A fixed identity bone leaves the already skinned global vertices intact.
        # MuJoCo updates the skin positions/normals from this buffer per scene.
        import mujoco
        skin = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SKIN,'fitted_body_skin')
        start = model.skin_vertadr[skin]
        model.skin_vert[start:start+self.vertices.shape[1]] = self.vertices[frame]
