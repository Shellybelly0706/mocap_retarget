"""Independent camera conventions and initial-only fusion regression checks."""
import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from utils.neon.real2sim.projection import project,polygon_mask,mask_iou
from utils.neon.real2sim.calibration import fit_marker_camera
from utils.neon.real2sim.observations import observe_table


class Real2SimTests(unittest.TestCase):
    def test_projection_and_pixel_metric_have_known_answers(self):
        k=np.array([[400.,0,320],[0,410,240],[0,0,1]])
        p=project(np.array([[0,0,2],[.1,.2,2],[0,0,-1]]),np.eye(4),k)
        np.testing.assert_allclose(p[:2],[[320,240],[340,281]])
        self.assertTrue(np.isnan(p[2]).all())
        a=polygon_mask(np.array([[10,10],[20,10],[20,20],[10,20]]),(40,30))
        self.assertEqual(mask_iou(a,a),1.)
        self.assertEqual(mask_iou(a,np.zeros_like(a)),0.)

    def test_initial_image_fit_recovers_camera_and_does_not_read_future(self):
        k=np.array([[400.,0,320],[0,410,240],[0,0,1]])
        n=45;limit=20;t=np.arange(n)
        r=Rotation.from_euler('xyz',np.c_[.03*np.sin(t/5),.05*np.cos(t/7),.02*t]).as_matrix()
        p=np.c_[.02*np.sin(t/4),.01*np.cos(t/3),np.full(n,-1.)]
        pose=np.tile(np.eye(4),(n,1,1));pose[:,:3,:3]=r;pose[:,:3,3]=p
        offsets=np.array([[0,.05,.1],[.08,.04,.05],[-.05,.03,.05]])
        markers=p[:,None]+np.einsum('nij,mj->nmi',r,offsets)
        error=Rotation.from_euler('xyz',[1.,-2.,1.5],degrees=True).as_matrix()
        registered=error.T@r
        corners=np.array([[-.45,-.3,0],[.45,-.3,0],[.45,.3,0],[-.45,.3,0]])
        quads=[project(corners,c,k) for c in pose]
        initial=pose.copy();initial[limit:]=np.nan
        fit=fit_marker_camera(markers,('top','front','side'),registered,initial,np.eye(4),corners,quads,corners,[None]*n,k,frame_limit=limit)
        predicted,valid=fit.apply(markers,registered)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(predicted,pose,atol=.001)
        self.assertLess(fit.fitted_pixel_rmse,.05)
        quads[limit:]=[np.full((4,2),1e9)]*(n-limit)
        markers[limit:]=1e9
        repeated=fit_marker_camera(markers,('top','front','side'),registered,initial,np.eye(4),corners,quads,corners,[None]*n,k,frame_limit=limit)
        np.testing.assert_array_equal(repeated.correction_world,fit.correction_world)
        np.testing.assert_array_equal(repeated.offsets_imu_to_markers,fit.offsets_imu_to_markers)

    def test_image_table_seed_rejects_larger_wall(self):
        image=np.zeros((480,640,3),np.uint8);image[:]=[65,110,65]
        image[:150]=220
        image[250:420,130:480]=225
        observation=observe_table(image,[300,330])
        self.assertIsNotNone(observation.quad)
        self.assertTrue(observation.mask[330,300])
        self.assertFalse(observation.mask[50,300])


    def test_gyro_propagation_uses_body_rates_and_irregular_native_times(self):
        from utils.neon.real2sim.imu_diagnostics import integrate_body_gyro
        stamps=np.array([0,10_000_000,25_000_000,100_000_000,1_000_000_000],np.int64)
        rates=np.tile([0.,0.,90.],(len(stamps),1))
        initial=Rotation.from_euler('x',30,degrees=True).as_matrix()
        integrated=integrate_body_gyro(stamps,rates,initial)
        np.testing.assert_allclose(integrated[-1],initial@np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]),atol=1e-12)
        with self.assertRaises(ValueError):integrate_body_gyro(stamps[::-1],rates,initial)

    def test_native_rational_pixel_roundtrip_including_image_edges(self):
        from utils.neon.camera import SceneCameraCalibration
        from utils.neon.real2sim.projection import RectifiedView
        k=np.array([[883.38,0,801.97],[0,883.04,598.65],[0,0,1.]])
        d=np.array([-.12908493,.10835268,.00077608,-.00066960,.00095774,.16868406,.05241748,.02658420])
        view=RectifiedView(SceneCameraCalibration('test',k,d))
        p=np.array([[100,100],[1500,1100],[800,600],[200,1000]],float)
        back=view.raw_pixels(view.pixels(p))
        np.testing.assert_allclose(back,p*.4,atol=1e-5)

    def test_short_cube_tracks_keep_identity_and_stop_after_expiry(self):
        import cv2
        from utils.neon.real2sim.tracking import CubeImageTracker
        rng=np.random.default_rng(42)
        image=np.zeros((200,300,3),np.uint8)
        image[60:100,100:140]=rng.integers(30,255,(40,40,3),dtype=np.uint8)
        corners=np.array([[100,60],[140,60],[140,100],[100,100]],float)
        tracker=CubeImageTracker(max_gap_frames=1,scale=1.)
        detected,sources=tracker.update(image,[dict(id=2,hamming=1,margin=100,corners=corners.tolist())])
        self.assertEqual(sources.tolist(),[0,0,1,0])
        shifted=cv2.warpAffine(image,np.array([[1.,0,3],[0,1.,2]]),(300,200))
        tracked,sources=tracker.update(shifted,[])
        self.assertEqual(sources.tolist(),[0,0,2,0])
        np.testing.assert_allclose(tracked[0]['corners'],corners+[3,2],atol=.2)
        missing,sources=tracker.update(shifted,[])
        self.assertEqual(missing,[])
        self.assertFalse(sources.any())

    def test_distorted_cube_pnp_recovers_pose_with_native_lens_model(self):
        import cv2
        from utils.neon.cube_reconstruction import reconstruct_cubes
        k=np.array([[883.38,0,801.97],[0,883.04,598.65],[0,0,1.]])
        d=np.array([-.12908493,.10835268,.00077608,-.00066960,.00095774,.16868406,.05241748,.02658420])
        camera=np.eye(4);camera[:3,:3]=np.diag([1.,-1.,-1.]);camera[:3,3]=[.45,-.2,1.05]
        cube=np.eye(4);cube[:3,3]=[-.1,.2,.025]
        tag=np.eye(4);tag[:3,:3]=np.diag([1.,-1.,-1.]);tag[:3,3]=[0,0,.02503]
        boundary=.03;h=boundary/2
        pts=np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]])
        world=pts@(cube@tag)[:3,:3].T+(cube@tag)[:3,3]
        pixels=project(world,camera,k,d)
        references=[dict(tag_id=j,cube_edge_m=.05 if j<2 else .07,detection_boundary_m=.03) for j in range(4)]
        poses,raw,valid,errors,corrections,_=reconstruct_cubes([[dict(id=0,hamming=1,margin=100,corners=pixels)]],camera[None],np.full((1,4,4),np.nan),k,d,np.eye(4),[.05,.05,.07,.07],boundary_reference=references,max_hamming=1)
        self.assertTrue(valid[0,0])
        np.testing.assert_allclose(raw[0,0],cube,atol=1e-5)
        self.assertLess(errors[0,0],1e-5)

    def test_planar_ambiguity_rejects_lower_error_face_down_solution(self):
        import cv2
        from utils.neon.cube_reconstruction import reconstruct_cubes
        k=np.array([[883.38,0,801.97],[0,883.04,598.65],[0,0,1.]])
        d=np.array([-.12908493,.10835268,.00077608,-.00066960,.00095774,.16868406,.05241748,.02658420])
        # A small oblique square has two subpixel fits with different normals.
        points=np.array([[603.977844,559.573669],[602.027100,542.382629],
                         [574.748047,549.086060],[577.678223,566.326904]])
        camera=np.eye(4)
        camera[:3,:3]=np.array([[.9843673289962808,-.11057698378430815,.13709008812417256],[-.17548175635750815,-.6823417036006709,.7096590397599531],[.01507032814548997,-.7226219829098061,-.6910791235633506]])
        camera[:3,3]=[0.,0.,1.]
        references=[dict(tag_id=j,cube_edge_m=.05 if j<2 else .07,detection_boundary_m=.03) for j in range(4)]
        detections=[[dict(id=0,hamming=0,margin=100,corners=points)]]
        args=(detections,camera[None],np.full((1,4,4),np.nan),k,d,np.eye(4),[.05,.05,.07,.07])
        accepted,raw,valid,errors,_,report=reconstruct_cubes(*args,boundary_reference=references)
        self.assertTrue(valid[0,0])
        self.assertGreater(accepted[0,0,2,2],.9)
        self.assertLess(errors[0,0],.5)
        self.assertEqual(report['alternative_pose_selected_frames']['0'],1)

    def test_initial_rgb_locates_known_inventory_without_future_tags(self):
        from utils.neon.real2sim.cube_initialization import initialize_cubes,_side_mask
        k=np.array([[400.,0,320],[0,400.,240],[0,0,1.]])
        table=np.eye(4);camera=np.eye(4);camera[:3,3]=[-.45,-.6,1.]
        forward=np.array([-.45,.30,0])-camera[:3,3];forward/=np.linalg.norm(forward)
        right=np.cross(forward,[0,0,1.]);right/=np.linalg.norm(right)
        camera[:3,:3]=np.column_stack([right,np.cross(forward,right),forward])
        image=np.zeros((480,640,3),np.uint8);image[:]=[65,110,65]
        centers=[[-.65,.10,.02503],[-.25,.10,.02503],[-.65,.30,.03503],[-.25,.30,.03503]]
        for j,center in enumerate(centers):
            mask,_=_side_mask(np.array(center),0.,.05 if j<2 else .07,table,camera,k,(640,480))
            image[mask]=[15,15,160] if j in (0,2) else [160,40,15]
        poses,reports=initialize_cubes(image,np.ones((480,640),bool),camera,k,table,np.full((4,4,4),np.nan))
        self.assertTrue(np.isfinite(poses).all())
        np.testing.assert_allclose(poses[:2,2,3],.02503)
        np.testing.assert_allclose(poses[2:,2,3],.03503)
        self.assertEqual(len(reports),4)
        self.assertTrue(all(r['colour_silhouette_iou']>.5 for r in reports))

    def test_mujoco_camera_projection_matches_opencv_pixels(self):
        from utils.neon.real2sim.rendering import CameraMatchedRenderer
        from utils.neon.real2sim.projection import table_corners
        from utils.paths import BACKGROUND_ASSETS_DIR
        import json
        k=np.array([[300.,0,327.],[0,310.,231.],[0,0,1.]])
        table=np.asarray(json.loads((BACKGROUND_ASSETS_DIR/'test_scene/table_reference.json').read_text())['T_global_from_table'])
        camera=np.eye(4);camera[:3,:3]=table[:3,:3]@np.diag([1.,-1.,-1.])
        camera[:3,3]=table[:3,3]+table[:3,:3]@np.array([-.45,.30,1.])
        renderer=CameraMatchedRenderer(k,(640,480))
        try:
            renderer.render(camera,np.full((4,4,4),np.nan))
            import mujoco,cv2
            renderer.renderer.enable_segmentation_rendering()
            seg=renderer.renderer.render()
            mask=(seg[:,:,0]==renderer.table_geom)&(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
            y,x=np.where(mask)
            predicted=project(table_corners(table),camera,k)
            np.testing.assert_allclose([x.min(),x.max(),y.min(),y.max()],
                [predicted[:,0].min(),predicted[:,0].max(),predicted[:,1].min(),predicted[:,1].max()],atol=2.)
        finally:renderer.close()


if __name__=='__main__':unittest.main()
