# Initial-tag Neon IMU calibration and cube reconstruction

[Documentation index](README.md)

The paired test scene fuses timestamp-matched mocap head-marker/body motion
with native Neon IMU rotation. The glasses are worn on the face: head-front
comes from the calibrated Neon forward direction and fixed sensor geometry,
not Motive's anatomical marker names. Raw XYZ and original source identities
remain unchanged. Both Legacy and Calibrated placement are available.

The initial synchronized table-tag window provides the fixed world calibration
and the optional small mount residual. After that window no table-tag pose
measurements update either the mount or the live pose. Camera intrinsics and
distortion come from the recording's own calibration.bin by default.

For camera-matched RGB/MuJoCo rendering, held-out projection metrics and the
new raw-head-marker calibration workflow, see [real2sim](real2sim.md).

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

## Paired fusion: Legacy and Calibrated placement

```bash
# Prepare initial simultaneous tag/IMU/mocap observations, once per new take:
python tests/calibrate_neon_head.py --take 1 --calibration-frames 30
python tests/calibrate_neon_head.py --take 2 --calibration-frames 30

# Default: retain the legacy hardcoded placement. Raw markers are shown by default (hide them in Player settings).
python tests/visualize_test_scene.py --take 1 --glasses-mount legacy
python tests/visualize_test_scene.py --take 2 --glasses-mount legacy

# Available only when the initial residual passes the configured bounds:
python tests/visualize_test_scene.py --take 2 --glasses-mount calibrated
```

Raw markers start visible, and the checkbox can hide them. A third native
window to the right of real video shows the simulated Neon table/cube view with
matching camera pose and lens distortion.

Player settings exposes **Glasses mount: legacy / calibrated**, **Raw markers**,
SMPL-X skin/skeleton and transparency, along with the shared playback controls.
Head markers show corrected anatomical meaning and the original source in
brackets, e.g. `HeadFront [src:HeadSide]`. Their coordinates are the actual
recorded marker centres, not skeleton joint positions. Missing marker samples
are hidden; no measured XYZ is interpolated or replaced. Disable the skin to
inspect markers that lie inside the neutral template surface.

Legacy uses the original hardcoded head-to-glasses transform and CAD face-anchor
pivot. Calibrated uses that same baseline plus a **fixed small initial residual**:
`T_calibrated = T_residual @ T_legacy`. The default bounds are 5 cm of face-anchor
correction and 10 degrees of relative rotation. `--max-mount-correction-m` and
`--max-mount-correction-deg` set explicit limits. A correction outside the bounds
is reported as rejected; selecting it cannot silently replace Legacy with a
large unrelated transform. Legacy remains available. The runtime rotation is
always the registered native Neon quaternion, in both options; the measured
relative rotation residual is diagnostic, not a head-driven orientation source.

For head-frame H and CAD face anchor a_G, placement is:

```text
a_H = T_head_from_glasses(selected mode) @ a_G
p_anchor_world(t) = p_head_world(t) + R_head_world(t) @ a_H
R_glasses_world(t) = R_native_IMU_world(t) @ R_IMU_from_CAD
p_glasses_world(t) = p_anchor_world(t) - R_glasses_world(t) @ a_G
```

The head reference motion/position comes from mocap; its facing direction follows
Neon, preserving the fixed factory/CAD axis relation. Incorrect HeadFront/Side
names cannot turn the head away from the glasses. Dummy fingers stay neutral
relative to the wrists; untracked legs stay hidden unless `--full-body` is used.
The neutral SMPL-X skin is a visual approximation, not a participant shape fit.

The first 30 **synchronized rows** are the calibration window: native Neon
frames 189–218 for take 1 and 152–181 for take 2. Source IDs/timestamps come from
`frame_alignment.csv`; the starts of the two files are never equated, and the
wearer need not remain stationary while starting them. Initial tag poses use
native K/D, IPPE and LM refinement. Later tag 4 detections are video annotations
only. Cube tags 0–3 still locate moving objects. Cube poses are recomputed from
the selected fusion camera pose, with the same calibrated tag sizes and K/D.

The intermediate `head_mount_calibration.json` contains the unconstrained fit
in the exported Motive Head frame as a diagnostic; it is not a third player
mount option. The accepted/rejected residual around the actual legacy placement
is the relevant fusion report. Save it and the derived marker meanings with:

```bash
python tests/visualize_test_scene.py --take 1 --check-only \
  --save-mount-calibration data/1204/reconstruction/recording_1_head_calibrated/residual_mount_calibration.json \
  --save-head-semantics data/1204/reconstruction/recording_1_head_calibrated/head_marker_semantics.json
```

## Marker coordinates versus marker meanings

Only the three known head source tracks are considered for semantic correction.
Their anatomical roles are reassociated when spatial margins are clear: crown
height in the known Z-up tracking world, forehead along Neon heading, and side
along Neon right. Ambiguous frames retain the last association. Label swaps can
be handled per frame without changing any XYZ, original IDs, timestamps or
recording files. Unidentified hand/body marker roles are never inferred.

`head_marker_semantics.json` records original source columns, per-frame role
associations, confirmation flags and change events. The source labels remain
available in the player for audit. Current take 1 is consistently interpreted as
HeadFront from source HeadSide and HeadSide from source HeadFront. This is a
geometric interpretation of the recorded points, not edited source metadata.

The first calibration residuals measure internal consistency, not independent
accuracy. Table marker insets, camera/IMU extrinsics, clock agreement and avatar
geometry still limit the result. Large residuals should expose reference/model
problems instead of being called a successful minor calibration. IMU/head
orientation differences remain diagnostic; the player never substitutes mocap
or visual orientation for Neon, even when those differences are large.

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
`reconstruction_viewer.py` displays saved poses. `head_calibration.py` owns the
rigid head/IMU transform math; `head_reconstruction.py` runs initial synchronized
calibration and mocap-position/IMU-orientation reconstruction. Calibration does
not live in the visualization entrypoint.

## Standalone archived visual-tracking comparison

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

The test-scene viewer uses the same **Player settings** panel and native MuJoCo
and Neon video windows as `visualize_recording.py`. It starts paused at `--frame`
(zero by default). The timeline, Restart, Previous/Next, Play/Pause, speed
(0.25/0.5/1/2×), Loop and Reset view share the recording player's transport code.
Both views use one original source-frame index and timestamp clock.

The MuJoCo window shows the independent Neon CAD, RGB IMU axes, table corner
frame, observed trajectory segments and reconstructed cubes. Display switches
control table/cube/IMU frames, trajectory, tag annotations, holding missing cube
poses. Glasses orientation always uses the calibrated native Neon IMU;
head/mocap rotation and visual rotation are never substituted. The saved visual
rotation remains a diagnostic only, and the IMU/vision discrepancy is reported.
Focus glasses and Focus table adjust
only the observing camera. Space plays/pauses; Left/Right (or A/D) step;
Home (or R) restarts. The former V key and orientation-source checkbox have been
removed. Player settings identifies Neon IMU as the required orientation source. Mouse camera controls
remain live while paused. Closing any of the three windows or Esc exits.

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
