# 1210 three-marker mounted Neon and SMPL-X

The user explicitly requested this extension to the isolated test branch on
2026-12-10. It restores the marker fitter from `chi`, not the previous body/head
attachment pipeline. Glasses do not attach to an estimated face or SMPL-X joint.

## Required files on another computer

The neutral model (Git LFS), initial body layout and reviewed Wen hand layout are
now tracked on this branch. Their paths are:

```text
assets/avatar/smplx/SMPLX_NEUTRAL.npz
assets/avatar/smplx/marker_layout/Zixuan_upper_25/marker_layout.json
assets/avatar/smplx/marker_layout/Wen_1210_hand_review/marker_layout.json
```

After cloning `chi_testing`, run `git lfs pull`, then create/update `mocap_torch`
from root `environment.yml`. It includes the full fitting/hand dependencies as
well as replay. The declared PyTorch wheel targets CUDA 12.8 on NVIDIA Linux/
Windows hosts. CPU-only or macOS installations need the corresponding official
PyTorch 2.7.1 wheel in place of `torch==2.7.1+cu128`; use `--device cpu` for fitting.
No capture-specific layout needs to be recovered manually from a result folder.

Private inputs remain separate from Git. Copy `data/1210/` (raw recordings,
aligned sessions and the desired reconstruction) and
`data/priors/vposer/V02_05/` (YAML config plus `snapshots/*.ckpt`) to the new
checkout. The provided `neon_3_hands_v18` body/scene caches reproduce saved replay;
they do not include every historical warm-start needed to repeat its exact
optimization history. Fresh fitting can use the body and hand entrypoints with
new output directories.

Rebuild/install official AprilTag 3 for the destination OS and place the shared
library at `data/dependencies/apriltag/libapriltag.so` on Linux, or on its library
search path. Do not copy a Linux binary to another OS.

Historical result and alignment JSON files contain absolute paths. If the new
checkout root differs, replace **only the old checkout prefix in path strings and
source-hash dictionary keys** in copied JSON reports with the new root before
running. Preserve original reports alongside the copies. Do not change any hash
values or NPZ/CSV/video bytes. `recording`, `video`, `session`, `body_mesh` and
`target_layout` in the scene report must resolve to the copied inputs. This is a
file-copy workflow, without an additional export/import system.

The restored v18 layout hash is documented beside the layout; verify it and the
source hashes before comparing results. Existing table-camera validation failures
and experimental hand accuracy remain unchanged by transferring the files.

## Source pairing

| Aligned session | Neon source folder | Current mocap CSV | Original suffix | Frames |
| --- | --- | --- | --- | --- |
| recording_1 | 2 | 2.csv | _000 | 979 |
| recording_2 | 3 | 3.csv | _001 | 774 |
| recording_3 | 4 | 4.csv | _002 | 826 |
| recording_4 | 5 | 5.csv | _003 | 1853 |

Original CSV files were renamed in place at the user's request. Bytes, internal
take names, IDs, timestamps and missing observations are unchanged. Renaming and
pairing manifests live under `data/1210`. Alignment source paths were updated;
original paths remain recorded. C3D filenames are unchanged. Neon 1 has no body
mocap export in this download. The unsuffixed December 4 file contains only the
table calibration and is now `table_calibration_1204.csv`.

Every pair first runs `tests/align_recording.py`. The native Neon timestamps
remain canonical, with nearest Motive source rows and no fitted motion lag.
Motive-computer/Neon clock agreement is still an assumption, not a calibration.

## Glasses pose

The three active mount centres are CAD IDs 1, 2 and 4; the longest-rod sphere,
ID 3, is absent. Their asymmetric triangle identifies the Motive labels as:

| Motive marker | CAD marker |
| --- | --- |
| RigidBody_Neon:Marker1 | 4 |
| RigidBody_Neon:Marker2 | 1 |
| RigidBody_Neon:Marker3 | 2 |

Rigid SE(3) fitting uses the predefined ball centres, including the measured
8 mm hinge-to-clamp placement. No scale or timing adjustment is optimized.
`mocap_glasses` is the source-global-from-original-CAD transform. Multiplying
by the fixed CAD optical reference gives `mocap_camera` in OpenCV axes.
The reference is the nominal CAD lens opening, not a measured worn optical centre.

The primary mode explicitly uses Motive's **reconstructed Rigid Body Marker**
positions. Directly measured **Marker** tracks produce separate
`mocap_camera_measured`/`mocap_glasses_measured` diagnostics. Their original XYZ,
missing masks and rejected triangle fits are preserved. Reconstructed coverage
must not be reported as raw three-marker observation coverage.

Native-IMU comparison freezes one rotation registration over the first 30 aligned
rows and retains the native timestamp-matched quaternions. It is labelled `imu`;
mocap rotation never becomes an IMU measurement. RGB table observations validate
the mounted pose but do not update it.

## Body fit

```bash
python tests/fit_aligned_smplx.py \
  --session data/1210/aligned/recording_2 \
  --c3d "data/1210/mocap/c3d/Table_Take 2026-12-04 01.48.35 PM_001.c3d" \
  --output data/1210/reconstruction/NEW_RUN/body --device cuda
MUJOCO_GL=egl python tests/reconstruct_mounted_neon.py \
  --recording data/1210/Neon/3 --session data/1210/aligned/recording_2 \
  --body-mesh data/1210/reconstruction/NEW_RUN/body/body_global.npz \
  --target-layout assets/background/test_scene/neon3_targets.json \
  --output data/1210/reconstruction/NEW_RUN/scene
```

Only exact C3D source rows selected by the alignment mapping are fitted. Known
anatomical marker labels reuse surface seeds; unknown custom/finger markers are
excluded. The previous participant's hairline/scalp constraints are not reused.
Shape, attachments and upper-body pose are estimates with the trained VPoser
prior. Head rotation can refine against the three head markers; fingers remain
neutral and unobserved leg pose is fixed. One same-row, same-label C3D-to-CSV
registration expresses the fitted mesh in the original Motive global frame.
The body cache and glasses must have identical native frame IDs and timestamps.

## Targets and validation

`neon3_targets.json` records operator view FED/CBA, 15 cm spacing, and
A=(-0.25,0.20,0) m relative to the table's lower-right origin. Labels describe
target centres. Real decoded tag IDs establish initial occupancy: large red
(2) at F, large blue (3) at E, small red (0) at C and small blue (1) at B.
The targets seed the four initial cube poses only. All later motion uses the
legacy tag/RGB fusion, world holds and contact/settling estimates without grid
snapping. Missing handling poses retain an uncertain accepted world pose.
Yellow cross stroke dimensions are illustrative; their centres follow the
user specification. Later table tags do not update either primary camera source.

The nominal mounted-camera result currently fails RGB table-outline validation:
median about 53 px and p95 about 295 px on 294 available outline frames at
640-pixel width. Low CAD triangle residuals do not establish camera accuracy.
The source table reference is still the December 4 baseline. Worn mount
geometry, nominal optical reference, source tracking and clock agreement remain
possible error sources. No visual correction or lag has been silently applied.

Superseded reconstruction directories were deleted at the user's request.
Raw recordings, global alignment and timestamped comparison reports remain.
Body marker residuals are in-sample fit errors, not independent body accuracy.

## Current coupled head/glasses reconstruction

The current result is `data/1210/reconstruction/neon_3_hands_v18/scene`.
It uses gender-neutral SMPL-X (`SMPLX_NEUTRAL.npz`) and displays only upper-body
faces, retaining arms/hands when they move below the waist. The model's leg
parameters are not measured; lower-body surfaces are hidden.
The independent `SMPL-X skeleton` toggle shows the cached global SMPL-X joints
and their model parent links. It excludes legs and does not change sensor images.
Disable `SMPL-X upper body` to inspect the skeleton without the skin.
The fitted hand skeleton is an optional five-colour overlay at 45% opacity with
outlined bones and joints, including skin fingertip endpoints. The `Hand skeleton`
checkbox starts enabled and controls both rendered views independently of the
skin and optional full skeleton. This annotation is
present in the observer and player simulated camera; the real RGB and independent
camera comparison renderer remain unchanged. Hand focus buttons are available
for both sides.

Both hands use the corrected capture-specific labels in
`assets/avatar/smplx/marker_layout/Wen_1210_hand_review/marker_layout.json`.
In particular, raw `RHandOut` is the right little finger; `CustomMarker7` is the
right outer palm, and `CustomMarker3` is the inner palm. Raw names are preserved.
The user-confirmed thumb "end" labels seed proximal thumb attachments; exact
per-person surface locations remain provisional. Every hand marker has 10 mm
outward surface-normal standoff. The staged fitter from
`origin/zekun_test_hand_reconstruction` (commit `d1dcd97`) uses 24 official MANO
PCA components per hand, bounded finger rotations, confidence-aware temporal
priors, separate short-gap proposals (maximum four aligned frames) and overlapping
pose windows. Semantic/contact constraints are disabled without reviewed labels.
Palm/wrist rigid fitting plus fixed-length two-bone arm IK initializes a joint
shoulder/elbow/wrist surface-marker refinement. Soft wrist-anatomy constraints
distribute pronation into the forearm, while global-hand-pose priors preserve
useful hand motion. Only shoulder/elbow/wrist rotations change in the derived
layer. Torso/head/shape, original source poses and raw missing masks remain fixed.

A separate, auditable association layer exchanges the model's `RWristOut` and
`CustomMarker7` inputs on 139 confident rows (243–259, 268–270, 272–390). It uses
the outer wrist's distances to raw `RWristIn` and `RElbowOut`; raw names/points and
missing masks are never rewritten. Per-frame source-column maps are saved in
`staged_hand_association_*` arrays. Ambiguous rows retain original source
identities. The player marks affected frames as an estimated label exchange.
This association is inferred from geometry, not an independently reviewed label.

This is a reviewable estimate, with observed hand-marker residual median 18.3 mm
and p95 76.4 mm. The right four non-thumb fingers fit poorly in parts of the take
(33–53 mm median by track); the RGB/world camera alignment also remains uncertain.
Joint arm refinement trades a small increase in median fitted arm-marker error
for improved wrist anatomy; it is not an accuracy correction.
See the [timestamped wrist/forearm review](../report/2026-12-10_17-40-10_CET_neon3_wrist_forearm/README.md).

Per the user's later clarification, all 671 rows with three labelled mount
markers preserve the original glasses pose exactly as the reconstruction
reference. Raw triangle quality warnings remain visible but do not change that
reference. These poses supervise head orientation and the model-derived face/CAD
bridge registration. The anatomical eyeballs are constrained behind the nominal
CAD lens plane; no Neon gaze or eye-state measurements are used.

HeadTop belongs to the crown, HeadFront to the individual's midline hairline,
and HeadSide to the anatomical right scalp. Attachments are constrained to those
regions as soft preferences. Scalp penetration is tolerated up to 5 mm before a
weak penalty applies; outside-head clearance is not a hard requirement.
Hairline height is estimated for this
subject over an admissible band, not fixed to a universal model height.

The 103 missing-marker rows are two intervals: 2.434–4.335 s and 7.602–9.069 s
on the aligned clock. The export drops all three labelled markers together,
and the original Motive pose freezes in 100 of those rows. This does not prove
that all three physical balls were invisible. Three raw head markers remain
available throughout. Their rigid motion, one initially calibrated head/glasses
relation and smooth corrections to the two observed endpoints produce a
continuous offline motion estimate. The body/head fit follows that estimated
motion with lower prior weight during missing data. Original masks/timestamps
and native IMU arrays are unchanged; no motion lag is fitted.

The six table targets are now **initial-position priors only**. All subsequent
box motion is the legacy tag/RGB fusion, world hold and contact/settling pipeline,
with no grid snapping. F/E initialize large red/blue (tags 2/3); C/B initialize
small red/blue (tags 0/1).

The whole upper body is fitted jointly: torso, shoulders, arms, neck and head.
A trained VPoser prior, soft local spine/neck/head limits and source-time velocity
and acceleration priors discourage counterrotation and isolated posture spikes.
These are reconstruction priors, not measured joint limits. Eyeball surfaces
remain constrained behind the nominal lens plane. See the latest timestamped
upper-body comparison report for fit errors, frame 57 and validation limits.

The legacy hardcoded face/head-joint mounting and real-to-sim camera-derived
glasses placement have been removed. The CAD glasses are an independent world
mocap body, driven directly by `mocap_glasses` in every replay mode. A camera
estimate cannot place or move them. Without a marker-localized result, no
glasses mesh is created. Gap estimates use only the measured raw head-marker
motion calibrated against fully tracked glasses poses; no fitted-head-joint
lever arm is used. SMPL-X is supervised by glasses, never the reverse.

```bash
conda activate mocap_torch
MUJOCO_GL=glfw python tests/visualize_test_scene.py \
  --result data/1210/reconstruction/neon_3_hands_v18/scene \
  --camera-pose mocap
```

## Image-evidence cube replay (v19)

The current review result is
`data/1210/reconstruction/neon_3_cube_tracks_v19/scene`. Its body mesh and hand fit
remain the original `neon_3_hands_v18` cache. Rebuild only the cube layer with:

```bash
python tests/reconstruct_cube_tracks.py \
  --result data/1210/reconstruction/neon_3_hands_v18/scene \
  --output data/1210/reconstruction/NEW_CUBE_RUN/scene
MUJOCO_GL=glfw python tests/visualize_test_scene.py \
  --result data/1210/reconstruction/NEW_CUBE_RUN/scene --camera-pose mocap
```

The mocap camera is user-designated ground truth: all camera/IMU/glasses arrays,
intrinsics, extrinsics, timestamps and original cube observations remain unchanged.
The exporter verifies every original NPZ array after writing the new cache.
There is no camera refit, visual camera replacement or timing correction.

The old image hand/contact mask falsely entered handling at rows 4 and 76 while
recorded hands were far from the cubes, followed by unsupported release/placement
jumps. The new path never calls that mask or the legacy contact simulator. It
tests a cube's image motion against at least two agreeing other cube tags using
complete-tag robust homography hypotheses. This is a local image-motion reference
for the sequential placement task; it is never converted into camera motion or
a 3-D world correction. Four consecutive motion candidates are required.

The supplied initial positions remain explicitly prior-based world holds until
image evidence confirms movement. Moving observations use the existing rigid-cube
PnP results with source-time position/rotation filtering and bounded changes.
Missing evidence remains held/uncertain. After six quiet image samples, a supported
upright pose is tested against those corners with the **fixed** camera. A large
measured height discrepancy prevents quiet airborne objects from being forced onto
the table. Later placements are fitted, not snapped to the initial target grid.

Processed object tracks are now the fixed player default, shared with comparison
export. There is no tracking checkbox. Original observations remain saved for
offline analysis. Legacy contact caches are preserved only for historical replay;
the normal raw processing path neither generates nor uses them. Pose regularization
uses a 60 ms time constant, an eight-frame visual reference and four-frame motion
confirmation; these introduce estimation delay without shifting timestamps.

The actual 774-frame replay was checked at 20 frames. The first 300 frames retain
exactly constant initial cube poses; the old large-red/blue tracks had maximum
27.6/24.6 cm single-frame startup jumps. Six later manipulation sequences were
recognized, and the rebuilt lifts span about 5.3–6.9 cm above oriented-box support.
These are estimator checks, not independent metric accuracy. Two or more objects
moving together, insufficient reference tags, blur and occlusion remain uncertain.

The original table/RGB comparison still **fails**: median 50.53 px and p95
220.73 px over 294 outline frames at 640-pixel width. That metric is unchanged
because the camera and table transforms were preserved. Stable cubes do not make
the overall real-to-sim geometry an accuracy pass. Keep the original result and
review the same-frame comparison before interpreting world positions as accurate.

## Integrated raw-recording processing (v20)

`tests/process_test_scene.py` is the primary entrypoint for the current mounted
scene. It requires the raw Motive CSV, native Neon directory, declared initial
layout and a fresh output directory. `--body-mesh` is optional and used only for
display. See the [complete command](../README.md#process-the-current-mounted-camera-test-scene).

The pipeline writes `aligned/`, `scene/` and `processing.json`. It performs global
timestamp alignment before camera/cube processing. The mounted camera uses the
same already-accepted marker/CAD and raw-head gap policy as v18, finalized once
before object processing. Full-tracking poses remain unchanged; gap estimates
retain their source codes. There is no image-based camera adjustment, body-based
placement, clock fit, or hand/contact mask in this workflow.

Fresh AprilTag detections and RGB patch tracks stay distinct. Decodes are saved
in `original_detections.json`; fused observations are in `detections.json` with
source codes. Decoded-only raw cube poses and fused PnP poses/masks are retained
separately. The shared `cube_processing.tracking_layer` runs before export. The
cache rebuild adapter invokes that same function, not a second implementation.
RGB-fusion and legacy body-cache adapters invalidate/rebuild derived object tracks
when their inputs change, rather than copying stale caches.

The normal `reconstruct_mounted_neon.py` entrypoint also runs these object stages
automatically on an existing authoritative session. Tracking requires an explicit
initial layout. `--legacy-cubes` is only for the historical decoded-only experiment.
The separate 1204 native-IMU/visual experiment remains available for comparison.

Both the player and comparison renderer select the processed object layer by
default through one shared selector. The player has no object-tracking checkbox
and follows the result's default camera (`mocap` for mounted runs). Raw PnP remains
saved for analysis. Replay reads final exported tracks; it does not repair poses
on startup.

A complete 774-frame run from raw CSV/Neon inputs, including a new aligned video,
fresh detections, RGB fusion and final comparison movie, completed at
`data/1210/reconstruction/neon_3_pipeline_v20_verified`. No previous scene cache
was read. The previously fitted body was reused only for observer display. It
reproduces the stable first 300 frames and the six later motion events.

Independent camera regeneration agrees with v18 to at most 2e-15 in matrix entries
(machine roundoff); sampled IMU rotations differ by at most 4.5e-16. Source frame
IDs, timestamps, raw marker samples and missing masks are exact matches. During
the object stage the camera is read-only and its bytes are verified unchanged.
These checks validate processing consistency, not physical accuracy. The fresh
table/RGB comparison still fails (median 50.53 px, p95 205.23 px over 294 outline
frames at 640-wide resolution); camera/table geometry was not adjusted to hide it.
