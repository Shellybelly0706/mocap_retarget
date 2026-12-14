import os,sys,unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from common.camera.calibration import load_scene_camera_calibration
from common.camera.projection import RectifiedView


class CameraPixelModelTests(unittest.TestCase):
    def test_native_rectified_raw_roundtrip_across_sensor(self):
        calibration=load_scene_camera_calibration(ROOT/'assets/neon/scene_camera_370641.json')
        view=RectifiedView(calibration)
        x,y=np.meshgrid(np.linspace(80,1520,13),np.linspace(80,1120,11))
        native=np.c_[x.ravel(),y.ravel()]
        reconstructed=view.raw_pixels(view.pixels(native))
        np.testing.assert_allclose(reconstructed,native*.4,atol=2e-6)

    def test_image_warp_places_rectified_points_on_original_raw_pixels(self):
        import cv2
        calibration=load_scene_camera_calibration(ROOT/'assets/neon/scene_camera_370641.json')
        view=RectifiedView(calibration)
        for native in ([200.,200.],[800.,200.],[1400.,200.],[200.,1000.],[800.,1000.],[1400.,1000.]):
            raw=np.asarray(native)*.4
            rectified=view.pixels(np.asarray(native)[None])[0]
            image=np.zeros((480,640),np.uint8)
            cv2.circle(image,tuple(np.rint(rectified).astype(int)),3,255,-1)
            warped=view.raw_image(image)
            yy,xx=np.nonzero(warped>100)
            self.assertGreater(len(xx),0)
            center=np.array([xx.mean(),yy.mean()])
            self.assertLess(float(np.linalg.norm(center-raw)),2.)

    @unittest.skipUnless(os.environ.get('MOCAP_RENDER_TESTS')=='1','requires explicit offscreen-render check')
    def test_compiled_camera_projection_matches_opencv_without_editing_pose(self):
        from postprocessing.analysis.camera import renderer_projection_checks
        calibration=load_scene_camera_calibration(ROOT/'assets/neon/scene_camera_370641.json')
        cameras=np.tile(np.eye(4),(3,1,1))
        cameras[:,:3,:3]=Rotation.from_euler('xyz',[[30,-15,20],[-75,25,-40],[110,20,90]],degrees=True).as_matrix()
        cameras[:,:3,3]=[[.2,-.8,1.4],[.4,.1,1.5],[-.2,.3,1.2]]
        source=cameras.copy()
        checks=renderer_projection_checks({'mocap_camera':cameras},RectifiedView(calibration),range(3))
        self.assertLess(max(c['raw_640_max_px'] for c in checks),1.)
        self.assertLess(max(c['exact_warp_roundtrip_max_px'] for c in checks),1e-8)
        np.testing.assert_array_equal(cameras,source)


    @unittest.skipUnless(os.environ.get('MOCAP_RENDER_TESTS')=='1','requires explicit offscreen-render check')
    def test_actual_rasterized_points_after_lens_warp(self):
        from postprocessing.analysis.camera import rasterized_projection_checks
        calibration=load_scene_camera_calibration(ROOT/'assets/neon/scene_camera_370641.json')
        camera=np.eye(4)[None]
        camera[0,:3,:3]=Rotation.from_euler('xyz',[30,-15,20],degrees=True).as_matrix()
        camera[0,:3,3]=[.2,-.8,1.4]
        before=camera.copy()
        result,rows=rasterized_projection_checks({'mocap_camera':camera},RectifiedView(calibration),[0])
        self.assertEqual(result['count'],105)
        self.assertEqual(result['missing'],0)
        self.assertLess(result['corrected_error_px']['maximum'],1.)
        self.assertLess(result['corrected_error_px']['maximum'],result['previous_error_px']['maximum'])
        np.testing.assert_array_equal(camera,before)


if __name__=='__main__':unittest.main()
