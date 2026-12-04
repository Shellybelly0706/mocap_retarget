# Initial-tag Neon IMU calibration and cube reconstruction

[Documentation index](README.md)

The 1204 workflow uses the first ten original Neon scene-camera frames to locate
fixed tagStandard52h13 ID 4 at the front-right table corner and calibrate the
recording's native IMU world into the saved baseline Motive world. It does not
use a head/nose attachment. The camera-to-IMU link remains the manufacturer's
nominal transform; it is not refitted from avatar geometry.

## Run

From the repository root in `mocap_torch`:

```bash
python tests/reconstruct_neon_imu.py data/1204/Reconstruct \
  --output data/1204/reconstruction/neon_imu_tag4
python tests/visualize_test_scene.py
python tests/visualize_test_scene.py --check-only
MUJOCO_GL=egl python tests/visualize_test_scene.py --frame 0 --render data/previews/neon_imu.png
```

The default result is loaded by `visualize_test_scene.py` when present. Override
with `--neon-result PATH`; `--table-only` restores the independent synthetic
scene with gravity-driven cubes. Reconstruction requires a fresh output directory
and never changes the raw recording. Native video frame indices and nanosecond
timestamps are retained; all native IMU sample IDs/timestamps are exported too.

The official AprilTag 3 detector library is cached locally under ignored
`data/dependencies/apriltag/libapriltag.so`, with licence/source provenance.
Alternatively pass `--apriltag-library /path/to/libapriltag.so` or install the
[official detector](https://github.com/AprilRobotics/apriltag) as a system library.
The ctypes adapter uses its tagStandard52h13 family. OpenCV is already available
in the supported environment; no second environment or requirements file is used.

## Source modules

`src/utils/neon/imu_calibration.py` owns the calibration math and result:
`calibrate_initial_imu` consumes initial camera poses, timestamp-matched native
rotations and the provided camera/IMU transform. It returns an
`ImuWorldCalibration` with the world rotation, initial position, original source
IDs/timestamps, inliers and residuals. It has no video, detector, GUI or head-model
dependency. The result saves independently as `imu_calibration.json`.

`cube_reconstruction.py` owns initial cube-tag scale calibration and oriented
box/table support checks, retaining raw poses and corrections.

`reconstruction.py` orchestrates recording IO and calls those modules;
`planar_tracking.py` tracks subsequent camera motion;
`reconstruction_viewer.py` displays saved poses. Calibration does not live in the
visualization entrypoint.

## Calibration and motion sources

The physical printed patterns have **no added white margin**, confirmed by the
user. The table pattern is 50 mm wide. The physical reference photo and initial
resting-height calibration show approximately 50 mm code patterns on both cube
sizes; a 70 mm white cube top must not be used as the code width. Standard52h13's
detected boundary spans 6 of the 10 printed modules. Each cube boundary is
calibrated independently from its known initial resting height; the table uses
**30 mm**. The default `--tag-size`
is the table's 30 mm detection boundary, not the full printed width.

`T_A_B` maps B coordinates into A. Initial tag observations give
`T_global_camera = T_global_tag @ inverse(T_camera_tag)`, then
`T_global_imu = T_global_camera @ inverse(T_imu_camera)`. Paired native quaternions
provide candidate rotations `R_global_imu @ transpose(R_nativeWorld_imu)`.
A robust rotation mean of the first ten frames establishes the saved full SO(3)
world alignment. This does not assume the initial head is level.

The first source frames are the **only** table-tag anchors. Later table-tag poses
are held-out diagnostics and do not update tracking or the IMU-world calibration.
After initialization, translation comes from fixed table-plane optical features,
not accelerometer double integration. Forward/backward Lucas–Kanade flow and
RANSAC PnP update camera pose; ORB keyframes on the masked table surface permit
re-localization after blur. Raised cube tags are masked from table tracking.
Accepted poses require spread inliers, low reprojection error and plausible
height/motion. Failed source frames remain missing.

Camera source flags are: 0 missing; 1 initial table-tag anchor; 2 table-plane
optical flow; 3 table-plane ORB re-localization. The saved source flags distinguish
absolute initialization from subsequent visual estimates. The IMU supplies
orientation continuously after the fixed initial world alignment.

Each detected cube ID (0 small red, 1 small blue, 2 large red, 3 large blue) is
solved by PnP and composed with the camera world pose. Its top-tag centre is
converted to cube centre using half the known cube edge. Occluded/rejected cube
poses are NaN, not held or interpolated. The recorded CSV/NPZ distinguishes each
cube's validity and camera source.

## Playback

The MuJoCo window shows the independent Neon CAD, RGB IMU axes, table corner
frame, observed trajectory segments and reconstructed cubes. The video window
uses the same source frame. Space plays/pauses; Left/Right step; Home restarts.
In the video window A/D step and R restarts. V switches CAD orientation between
calibrated IMU and visual pose for comparison. Mouse camera controls remain live
while paused. Closing either window or Esc exits.

Each displayed cube has a local coordinate frame at its geometric centre:
X red, Y green, Z blue, with +Z toward the top tag. The axes follow the full
reconstructed cube rotation, including tilt, and the same held pose during gaps.
Cube IDs label the frames; held frames are explicitly marked `HELD`.

The OpenCV replay and paired PNG previews draw current AprilTag quadrilaterals,
corner points, centre crosses and ID/colour/size labels on the original camera
image. Pixel coordinates are scaled from the saved native-image detections to
the display resolution. The HUD shows accepted/held/hidden cube pose state,
reprojection error, detector margin and Hamming count. Orange outlines identify
decoded cube tags whose current poses were rejected. Missing detections have
no frozen image boxes; only their 3D cube poses are held. Table ID 4 is annotated
as a detection for inspection and still only calibrates the initial frames.
The overlays do not rerun detection or change calibration, poses or recordings.

Replay cubes are kinematic mocap bodies driven by measured poses. They are
held at their last observed pose during missing/rejected detections by default,
so they do not blink. The status shows observed and held cube counts. Holding is
for display only: raw positions, validity masks and exports remain unchanged.
Use `--cube-gaps hide` to inspect observation gaps directly. Before a cube's first
observation it remains hidden; seeking uses source-frame history and never a
future observation. The observing camera starts on the opposite long side of
the table from the earlier view, with the same target, distance and elevation. The synthetic `--table-only` mode
retains free joints/gravity. If IMU position is unavailable, the CAD is hidden;
orientation axes are explicitly shown at the initial calibration anchor.

## Outputs and limits

- `imu_calibration.json`: standalone initial-world calibration and source-frame provenance.
- `calibration.json`: first-frame world calibration, residuals, tag/table geometry,
  camera source counts and source-file hashes.
- `imu_reconstruction.npz`: video-aligned poses, cube poses, missing masks,
  tracking diagnostics, native IMU samples/orientations and original IDs/times.
- `imu_world_video.csv`, `imu_world_native.csv`, `cube_world_video.csv`: numerical
  exports with original timestamps and validity flags.
- `tag_detections.json`: detector IDs, corners and quality for every source frame.

The initial alignment residual is a consistency check, not independent accuracy.
Later IMU/vision disagreement is retained in the exports and displayed; it is
not hidden by continuously re-fitting the world transform. Table-plane tracking
assumes the masked surface remains stationary and can drift after initialization.
The baseline table reference retains unknown horizontal marker-inset error;
manufacturer camera/IMU extrinsics and nominal CAD optical origin also limit
accuracy. Reconstructed movement is an estimate, not surveyed ground truth.

## Camera model and cube support

The recording's own `calibration.bin` supplies the per-device 1600 × 1200 matrix
and eight OpenCV rational distortion coefficients. For module 370641 these are
identical to the saved factory JSON. Raw-image tag PnP uses K and D once.
Table-feature tracking now rectifies images with those parameters and uses the
unchanged K with zero D for all optical features, masks, mapping and PnP. A
straight quadrilateral mask in the original distorted image is not used.

Cube tag code width is calibrated from the initial known resting heights,
separately from cube edge length and white paper face width. Full 3D lift and tilt
are retained. The known table plane is a unilateral lower bound: any correction
to the lowest oriented-box vertex is recorded separately from the raw PnP pose.
Corrections above 3 cm are flagged as low confidence. These constraints do not
constitute independent calibration accuracy. Raw and constrained poses remain
available in `cube_pose_global_raw` and `cube_pose_global`.
