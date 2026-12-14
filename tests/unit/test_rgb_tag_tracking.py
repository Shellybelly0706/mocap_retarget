"""RGB can bridge missed decodes, but must stop tracking an occluded tag."""
import sys,tempfile,unittest
from pathlib import Path
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from preprocessing.neon.rgb_tag_tracking import fuse_tag_observations
from preprocessing.neon.apriltag import AprilTag52Detector
from common.paths import REPOSITORY_ROOT

class RGBTrackingTests(unittest.TestCase):
    def test_known_id_tracks_motion_without_decode_and_stops_on_occlusion(self):
        texture=cv2.imread(str(REPOSITORY_ROOT/'assets/background/test_scene/apriltags/tag52_13_00002.png'))
        texture=cv2.resize(texture,(100,100),interpolation=cv2.INTER_NEAREST)
        with tempfile.TemporaryDirectory() as directory:
            video=Path(directory)/'synthetic.avi'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),30,(400,300))
            images=[]
            for i in range(12):
                image=np.full((300,400,3),170,np.uint8)
                if i<8:image[100:200,100+i*2:200+i*2]=texture
                images.append(image);writer.write(image)
            writer.release()
            with AprilTag52Detector() as detector:initial=detector.detect(cv2.cvtColor(images[0],cv2.COLOR_BGR2GRAY))
            fused,sources,scores=fuse_tag_observations(video,np.arange(12),[initial]+[[] for _ in range(11)])
            self.assertEqual(sources[0,2],1)
            self.assertTrue(np.all(sources[1:8,2]==2))
            self.assertTrue(np.all(sources[8:,2]==0))
            self.assertTrue(np.all(sources[:,[0,1,3]]==0))
            q0=np.array(next(d for d in fused[0] if d['id']==2)['corners'])
            q7=np.array(next(d for d in fused[7] if d['id']==2)['corners'])
            np.testing.assert_allclose(q7-q0,np.tile([14,0],(4,1)),atol=1.)
            tracked=next(d for d in fused[7] if d['id']==2)
            self.assertFalse(tracked['decoded']);self.assertEqual(tracked['observation_source'],'rgb_track')

    def test_existing_rgb_track_is_not_relabelled_as_a_fresh_decode(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'input.avi'
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),30,(100,100))
            writer.write(np.zeros((100,100,3),np.uint8));writer.release()
            item=dict(id=0,hamming=0,margin=40.,corners=[[20,20],[40,20],[40,40],[20,40]],
                      decoded=False,observation_source='rgb_track')
            fused,sources,_=fuse_tag_observations(path,np.array([0]),[[item]])
            self.assertEqual(fused,[[]]);self.assertTrue(np.all(sources==0))

if __name__=='__main__':unittest.main()
