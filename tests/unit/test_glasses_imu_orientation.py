"""Glasses world orientation must follow Neon even when its head parent rotates."""
import sys
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from utils.recording.scene import RecordingScene
from utils.neon.reconstruction_viewer import NeonReconstructionScene
from utils.neon.imu import imu_pose_in_cad
from utils.neon.mount import attach_neon
from utils.paths import ASSETS_DIR
import json


class GlassesImuOrientationTests(unittest.TestCase):
    def test_head_parent_rotation_cancels_and_imu_rotation_reaches_rendered_sensor(self):
        root=ET.Element('mujoco')
        ET.SubElement(root,'compiler',inertiafromgeom='false')
        head=ET.SubElement(ET.SubElement(root,'worldbody'),'body',name='head',mocap='true')
        anchor=np.array([0.,-.08,.09])
        attach_neon(root,head,anchor,{})
        model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
        data=mujoco.MjData(model)
        scene=RecordingScene.__new__(RecordingScene)
        scene.head_rotations=Rotation.from_euler('xyz',[[10,20,30],[-60,15,170],[30,-55,-10]],degrees=True).as_matrix()
        sensor=Rotation.from_euler('xyz',[[3,-20,42],[3,-20,42],[-12,8,90]],degrees=True).as_matrix()
        scene.imu_world_rotations=sensor
        scene.bridge_from_head=anchor
        scene.mount={'translation_m':[.001,-.002,.003]}
        reference=json.loads((ASSETS_DIR/'neon/geometry.json').read_text())['camera_reference']
        _,scene.rotation_cad_from_imu=imu_pose_in_cad(reference['position_cad_m'],reference['rotation_cad_from_opencv'])
        body=model.body('neon_glasses').id
        for frame in range(3):
            data.mocap_pos[0]=[1,2,1.5]
            data.mocap_quat[0]=Rotation.from_matrix(scene.head_rotations[frame]).as_quat()[[3,0,1,2]]
            position,quaternion=scene._mount_pose(frame)
            model.body_pos[body]=position
            model.body_quat[body]=quaternion
            mujoco.mj_forward(model,data)
            np.testing.assert_allclose(data.body('neon_imu').xmat.reshape(3,3),sensor[frame],atol=1e-10)
        # A caller cannot turn the old head-orientation branch back on.
        with self.assertRaises(AttributeError):scene.use_imu=False

    def test_head_and_visual_source_requests_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'Neon IMU orientation is required'):
            RecordingScene(None,use_imu=False)
        scene=NeonReconstructionScene.__new__(NeonReconstructionScene)
        self.assertEqual(scene.orientation_mode,'imu')
        with self.assertRaises(AttributeError):scene.orientation_mode='vision'

    def test_manual_rotation_overrides_are_rejected_but_translation_is_allowed(self):
        RecordingScene._validate_mount({'translation_m':[.02,0,0],'rotation_deg_xyz':[0,0,0]})
        for angles in ([1,0,0],[0,float('nan'),0],[0,0]):
            with self.assertRaisesRegex(ValueError,'Manual glasses rotation is disabled'):
                RecordingScene._validate_mount({'rotation_deg_xyz':angles})


if __name__=='__main__':unittest.main()
