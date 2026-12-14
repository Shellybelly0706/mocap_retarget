"""Explicit OpenCV projection, rectification and image-space geometry."""
from itertools import permutations
import numpy as np


def project(points_world, world_camera, matrix, distortion=None):
    import cv2
    pose=np.asarray(world_camera)
    if not np.isfinite(pose).all():return np.full((len(points_world),2),np.nan)
    camera=(np.asarray(points_world)-pose[:3,3])@pose[:3,:3]
    pixels=cv2.projectPoints(camera,np.zeros(3),np.zeros(3),matrix,distortion)[0].reshape(-1,2)
    pixels[camera[:,2]<=.001]=np.nan
    return pixels


def sample_polygon_edges(vertices,samples_per_edge=32):
    """Dense 3-D boundary for curved edges in the original distorted image."""
    vertices=np.asarray(vertices)
    t=np.linspace(0,1,samples_per_edge,endpoint=False)
    return np.concatenate([a[None]+t[:,None]*(b-a)[None] for a,b in zip(vertices,np.roll(vertices,-1,axis=0))])


def table_corners(world_table):
    local=np.array([[0,0,0],[-.9,0,0],[-.9,.6,0],[0,.6,0]])
    return local@world_table[:3,:3].T+world_table[:3,3]


def match_quad(observed,predicted):
    if not np.isfinite(predicted).all():raise ValueError('Table is behind the camera')
    return min((np.asarray(observed)[list(p)] for p in permutations(range(4))),
               key=lambda q:np.square(q-predicted).sum())


def polygon_mask(points,size):
    import cv2
    width,height=size;mask=np.zeros((height,width),np.uint8)
    if np.isfinite(points).all():
        cv2.fillConvexPoly(mask,np.rint(np.clip(points,-10000,10000)).astype(np.int32),1)
    return mask.astype(bool)


def mask_iou(a,b):
    union=np.count_nonzero(a|b)
    return float(np.count_nonzero(a&b)/union) if union else float('nan')


class RectifiedView:
    """One fixed rectification for video, projected edges and MuJoCo camera.

    Keep original K and eight rational coefficients for raw-image diagnostics.
    alpha=1 retains the wide-angle view; black pixels are explicitly invalid.
    """
    def __init__(self,calibration,size=(640,480)):
        import cv2
        self.size=tuple(size)
        self.native_matrix=calibration.matrix.copy()
        self.distortion=calibration.distortion.copy()
        self.raw_matrix=calibration.matrix.copy()
        self.raw_matrix[0]*=size[0]/calibration.resolution[0]
        self.raw_matrix[1]*=size[1]/calibration.resolution[1]
        self.matrix,_=cv2.getOptimalNewCameraMatrix(self.raw_matrix,self.distortion,size,1,size)
        self.maps=cv2.initUndistortRectifyMap(self.raw_matrix,self.distortion,None,self.matrix,size,cv2.CV_32FC1)
        x,y=self.maps
        self.valid=(x>=0)&(x<size[0]-1)&(y>=0)&(y<size[1]-1)
        yy,xx=np.mgrid[:size[1],:size[0]]
        raw=np.stack([xx,yy],axis=-1).astype(float).reshape(-1,1,2)
        inverse=cv2.undistortPointsIter(raw,self.raw_matrix,self.distortion,None,self.matrix,
            (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,50,1e-9)).reshape(size[1],size[0],2)
        self.inverse_maps=(inverse[:,:,0].astype(np.float32),inverse[:,:,1].astype(np.float32))
        self._raw_pixel_grid=raw
        self._raster_inverse_cache={}

    def image(self,bgr):
        import cv2
        return cv2.remap(cv2.resize(bgr,self.size),*self.maps,cv2.INTER_LINEAR)

    def pixels(self,native_pixels):
        import cv2
        return cv2.undistortPointsIter(np.asarray(native_pixels,dtype=float).reshape(-1,1,2),
            self.native_matrix,self.distortion,None,self.matrix,
            (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,50,1e-9)).reshape(-1,2)

    def raw_pixels(self,rectified_pixels):
        import cv2
        points=np.c_[rectified_pixels,np.ones(len(rectified_pixels))]@np.linalg.inv(self.matrix).T
        return cv2.projectPoints(points,np.zeros(3),np.zeros(3),self.raw_matrix,self.distortion)[0].reshape(-1,2)

    def raw_image(self,rectified,*,source_matrix=None):
        """Warp a pinhole image into native pixels using its actual raster K.

        MuJoCo's classic rasterizer uses square pixels and pixel-edge camera
        coordinates. Its effective image matrix can differ slightly from the
        requested OpenCV K. Passing the compiled raster K accounts for that
        difference without editing recording intrinsics or any camera pose.
        """
        import cv2
        maps=self.inverse_maps
        if source_matrix is not None:
            matrix=np.asarray(source_matrix,dtype=float)
            if matrix.shape!=(3,3) or not np.isfinite(matrix).all() or min(matrix[0,0],matrix[1,1])<=0:
                raise ValueError('Expected a finite positive-focal source image matrix')
            key=tuple(matrix.ravel())
            if key not in self._raster_inverse_cache:
                inverse=cv2.undistortPointsIter(self._raw_pixel_grid,self.raw_matrix,self.distortion,None,matrix,
                    (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,50,1e-9)).reshape(self.size[1],self.size[0],2)
                inverse[~np.isfinite(inverse)]=-1
                self._raster_inverse_cache[key]=(inverse[:,:,0].astype(np.float32),inverse[:,:,1].astype(np.float32))
            maps=self._raster_inverse_cache[key]
        return cv2.remap(rectified,*maps,cv2.INTER_LINEAR)


def raster_camera_matrix(scene,width,height):
    """OpenCV pixel-centre K of a compiled classic MuJoCo perspective view."""
    import mujoco
    camera=mujoco.mjv_averageCamera(scene.camera[0],scene.camera[1])
    if camera.orthographic:raise ValueError('A perspective sensor camera is required')
    plane_height=camera.frustum_top-camera.frustum_bottom
    plane_width=plane_height*width/height
    return np.array([[camera.frustum_near*width/plane_width,0.,width/2-camera.frustum_center*width/plane_width-.5],
                     [0.,camera.frustum_near*height/plane_height,camera.frustum_top*height/plane_height-.5],
                     [0.,0.,1.]])
