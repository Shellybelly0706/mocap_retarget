# chi_testing — table, cubes and Neon camera reconstruction

The full project is preserved on `chi` (pushed through `c4a627c`). This branch
isolates the table scene and camera experiment. The explicitly requested 1210
extension restores the SMPL-X marker fitter and adds a separate three-marker
mounted-glasses pose source. Original recordings and local licensed assets are preserved.

Use the existing `mocap_torch` environment. AprilTag 3 with tagStandard52h13 must be
available at `data/dependencies/apriltag/libapriltag.so` or on the library path.

## Process the current mounted-camera test scene

Run the complete scene pipeline from a raw CSV and native Neon recording:

```bash
conda activate mocap_torch
MUJOCO_GL=egl python tests/process_test_scene.py \
  --motive data/1210/mocap/csv/3.csv \
  --recording data/1210/Neon/3 \
  --target-layout assets/background/test_scene/neon3_targets.json \
  --body-mesh data/1210/reconstruction/neon_3_hands_v18/body/body_global.npz \
  --output data/1210/reconstruction/NEW_PIPELINE_RUN
python tests/visualize_test_scene.py \
  --result data/1210/reconstruction/NEW_PIPELINE_RUN/scene
```

This runs fresh timestamp alignment, mounted-marker geometry checks, camera
reconstruction, tag detection, RGB fusion, cube PnP, image-evidence
object tracking, validation and comparison export. It does not read a previous
scene reconstruction. The optional saved body mesh is reused for display only;
body/hand fitting remains a separate workflow. Use `--no-render` to omit the movie.
The player and exported comparison use the same processed cube layer. There is no
object-tracking switch in the player; mocap is the saved result's default camera.
Original detections, source identities and raw PnP remain available for analysis.
See the [camera-view audit](docs/camera_view_audit.md) for the remaining world/image
disagreement, the lens-model checks and the corrected render pixel mapping.

Add `--sensor-fusion` to export `sensor_fused_glasses` and `sensor_fused_camera`
for comparison. After the initial registration, the orientation estimate uses
geometry-checked glasses mocap, head-marker motion and native Neon gyro steps in
6:2:2 proportions. During glasses dropouts, head and gyro contribute equally
when available. Position uses the two marker sources. The exported weights and
table-outline errors are saved in `poses.npz` alongside the existing scene.

Use `--kalman-fusion` to export `kalman_glasses` and `kalman_camera`. The filter
uses the existing OptiTrack + head solution as its pose measurement. The Neon
gyro predicts orientation between frames, and the measured camera pose provides
position. The report records the assumed sensor noise and table-outline error.
Select **Kalman fusion** in the player's **Camera** menu, or launch with
`--camera-pose kalman`, to view the fused glasses mesh and simulated camera.

## Historical 1204 native-IMU experiment

```bash
conda activate mocap_torch
MUJOCO_GL=egl python tests/real2sim.py --take all --output data/1204/chi_testing/new_run
python tests/visualize_test_scene.py --result data/1204/chi_testing/new_run/take_2
python -m unittest discover -s tests/unit -v
```

The `all` selector runs Neon/1 and Neon/2 against their existing global-timestamp
preprocessed sessions, plus the standalone `data/1204/Reconstruct` recording.
Fresh output directories are required. See [global-time preprocessing](docs/alignment.md).

Each output has native-source poses, initial registration, detections, source
hashes, a real/sim/overlay movie and `imu_analysis.json/png`. The `visual/` folder
contains a separate video-estimated camera diagnostic for the backward analysis.
Its full camera rotation is explicit and never substitutes into the native-IMU
path. Later table tags do not update either path's camera pose; RGB table outline
and texture are the visual diagnostic inputs.

The player opens one resizable window: the observer, real camera and simulated
camera share three equal panels above a compact timeline, controls and labelled tracking
status. It opens in a normal desktop window; resizing gives extra space to the views.
All views share one source-frame clock. Drag or zoom
inside the observer panel to move its inspection camera. Raw head markers start visible. Select
`imu` or `visual diagnostic` explicitly; first-person pixels use the recording's
rational distortion. Observer orbit changes only the observer view. The Neon
CAD glasses mesh is available only for marker-localized results and follows its
own CAD world pose, independently of the selected camera. Legacy hardcoded face
mounting and camera-estimated glasses placement have been removed. Toggle
`Glasses mesh` to hide it; it does not appear in the simulated sensor image.

## 1210 mounted-glasses and body reconstruction

Neon folders 2/3/4/5 match the original mocap exports `_000`/`_001`/`_002`/`_003`
by global timestamps. Their CSVs are now named `2.csv`–`5.csv` in place; original
names and unchanged content hashes are recorded in `data/1210/mocap/csv/renaming_manifest.json`.
The aligned sessions `recording_1`–`recording_4` correspond to those four pairs,
respectively. Neon 1 is unpaired; `table_calibration_1204.csv` is the old table baseline.

Neon 3's current result combines marker-fitted SMPL-X and the CAD-mounted glasses
in the original Motive global frame:

```bash
conda activate mocap_torch
MUJOCO_GL=glfw python tests/visualize_test_scene.py \
  --result data/1210/reconstruction/neon_3_pipeline_v22_marker_geometry/scene \
  --camera-pose mocap
```

The current replay is produced by the integrated raw-data scene pipeline with the
saved v18 body. Two agreeing other cube tags provide a local image-motion reference.
Cube motion requires sustained visible evidence. During occlusion, cubes hold
their last supported poses. The
homography never supplies a camera pose or a world correction. See
[the rebuild command, validation and limits](docs/mounted_neon.md#image-evidence-cube-replay-v19).

`mocap mount` uses Motive's reconstructed rigid-body marker positions with the
predefined CAD mount. A complete raw marker triangle must pass the existing 3 mm
per-marker rigid-fit check before its Motive pose can enter the camera track.
Rejected triplets use the raw-head gap estimate. The original Motive poses, raw
marker data and rejected rows remain available in the reconstruction files.
Smoothing is off by default. The native-IMU mode uses unchanged timestamp-matched
quaternions and a fixed initial registration from geometry-validated mount poses.
It is a distinct baseline; this result has no visual camera mode.
The six tabletop targets follow the user-defined FED/CBA layout at 15 cm spacing,
with A=(-25,20) cm from the lower-right table origin.
The grid initializes large red/blue at F/E and small red/blue at C/B, verified
by decoded tag IDs. It is used only for the initial poses. Subsequent motion
uses processed tag/RGB image evidence and explicit holds, without grid snapping or a hand-contact mask.
The fitted SMPL-X skin is an observer reference and is excluded from sensor
comparison pixels so its approximate face fit cannot occlude the table.
The model is explicitly **gender-neutral SMPL-X, upper body only**. The independent
`SMPL-X skeleton` checkbox shows the fitted upper-body joints and bones. The
five-colour hand skeleton is drawn at 45% opacity over the skin in the observer and
annotated simulated camera, including fingertip endpoints. Toggle `Hand skeleton`
to show or hide it in both views; it starts enabled. Real RGB is unchanged.
Turn off `SMPL-X upper body` for a skeleton-only view. `Focus left hand` and
`Focus right hand` give close-ups. Geometry-validated glasses poses are the
reference for head supervision. Raw head-marker motion bridges missing and
rejected intervals with a calibrated attachment and smooth endpoint corrections.
The player labels those frames as head-motion estimates. Capture uses the
original masks, timestamps and native IMU measurements. No gaze data is used.
All model eyeball surfaces must remain behind the nominal lens plane. Scalp
marker locations are soft anatomical preferences, with subject-specific midline
hairline height. Joint torso/shoulder/neck/head fitting uses learned pose,
soft joint-limit and source-time motion priors to discourage counterrotation.
Glasses gap estimates use measured head-marker motion only; a fitted SMPL-X
head joint cannot position the glasses.
Body, head and dorsal-hand marker centres use the user-specified 10 mm outward
surface-normal standoff. The current body shape was refitted with that offset.
Both hands are reconstructed using the user's corrected marker identities and
the staged fitter restored from `origin/zekun_test_hand_reconstruction`. Nominal
surface attachments remain estimates. A recorded geometric-association estimate
resolves confident `RWristOut`/`CustomMarker7` track exchanges in 139 frames,
including frame 312; raw labels, samples and masks remain unchanged. Measured
palm/wrist poses initialize fixed-length arm IK, then shoulder/elbow/wrist
rotations are fitted jointly against arm markers with soft wrist-anatomy and
global-hand-pose priors. The player labels estimated exchanges. Torso, head,
shape and original source poses are preserved in separate layers. Finger fitting
uses 24 official MANO PCA components per hand, anatomical rotation limits and
source-time motion priors. Missing observations retain their masks; short-gap
candidates and remaining model-only poses are labelled estimates. No motion lag,
RGB correction, gaze or invented contact labels are used.

This hand fit is **experimental**: median residual over observed hand markers is
18.3 mm, p95 76.4 mm. Right index/middle/ring/little tracks still have median
residuals of 33–53 mm. The wrist/forearm correction improves anatomy without
uniformly reducing fitted residuals. See [the wrist/forearm review and comparisons](report/2026-12-10_17-40-10_CET_neon3_wrist_forearm/README.md).

The current mounted-camera table-outline comparison **fails** (median about
53 pixels at 640-pixel width). The result is a reconstruction for inspection,
not an independently accurate camera calibration. [Workflow and scope](docs/mounted_neon.md).

The table is fixed at the recorded baseline world pose. Cube edges are 5/5/7/7cm; all four prints are nominal 5cm.
Large-cube prints are centred on the 7cm white tops. Independent perspective-
normalized RGB face ratios support this clarification; PnP uses 3cm detector
boundaries, and rendering uses 5cm print extents. Smoothing, support and holds are labelled estimates. These
outputs are experiments: inspect validation status and tracking coverage before
claiming accurate reconstruction or IMU drift.

Latest local results: [validated tag scale and corrected three-take report](report/2026-12-04_22-54-00_CET/README.md).
Independent RGB ratios support 5cm centred prints on 7cm cube tops; the new report
includes the measurements, corrected movies and controlled before/after metrics.
The [earlier camera/IMU analysis](report/2026-12-04_22-43-32_CET/README.md) remains
applicable to orientation; its large-cube print assumption is superseded.

Validate print size directly from RGB without a reconstructed camera pose:

```bash
python tests/validate_cube_tag_scale.py \
  --result data/1204/chi_testing/centered_5cm_tags_v1/take_1 \
  --result data/1204/chi_testing/centered_5cm_tags_v1/take_2 \
  --result data/1204/chi_testing/centered_5cm_tags_v1/take_reconstruct \
  --output report/NEW_TIMESTAMP/tag_scale_validation
```

Replay enables **Smooth motion** by default. It applies timestamp-aware position
and shortest-path rotation filtering to the visual camera and cubes. A large
pose jump needs consecutive confirmation; cubes without a reliable, fully visible
tag hold their last filtered world pose and ease back on reacquisition. Weak or edge-clipped detections are held. In the original reconstruction, poses
with >3cm support corrections are also held; RGB-fused results preserve reliable
image updates and report those corrections as depth uncertainty instead.
Lifts and tilts remain allowed; the oriented cube stays above the table plane.

This is a display estimate with a small motion lag, not an accuracy correction.
Source poses and frame timestamps are unchanged. Turn Smooth motion off for the
original reconstruction and precise overlay diagnostics; also disable Contact physics when available. Native-IMU mode keeps
native camera rotation exactly; only its position and cube motion are smoothed.

## Tag/RGB fusion replay

For take 2, the stale-hold failures at row 747 and the ending are addressed in
`data/1204/chi_testing/rgb_fusion_v1/take_2`. Tag IDs seed RGB patch tracking between
successful decodes; the player reports TAG/RGB/missing counts. Missing cubes retain
a fixed accepted world target while the display finishes easing toward it. Short
intervening gaps no longer erase reacquisition confirmation. Camera/world pose
uncertainty remains separate; this is not a full-object detector under occlusion.

```bash
python tests/fuse_test_scene.py \
  --result data/1204/chi_testing/centered_5cm_tags_v1/take_2 \
  --output data/1204/chi_testing/NEW_FUSION/take_2
MUJOCO_GL=glfw python tests/visualize_test_scene.py \
  --result data/1204/chi_testing/rgb_fusion_v1/take_2 \
  --camera-pose visual --frame 747
```

[Exact frame and ending comparisons](report/2026-12-04_23-46-00_CET/README.md).

## Contact-constrained resting cubes

Take 2's current replay is `data/1204/chi_testing/contact_v5/take_2`. It adds a
**Contact physics** toggle, enabled by default for results with contact caches.
Untouched/resting intervals have a single upright tabletop pose, fit offline
from tag/RGB observations and preferably full-table camera anchors. Handling
allows lifts/tilts; inferred release uses gravity/contact settling with a fitted
placement constraint. Missing held objects remain explicitly uncertain.

```bash
python tests/prepare_contact_replay.py \
  --result data/1204/chi_testing/rgb_fusion_v1/take_2 \
  --output data/1204/chi_testing/NEW_CONTACT/take_2
MUJOCO_GL=glfw python tests/visualize_test_scene.py \
  --result data/1204/chi_testing/contact_v5/take_2 \
  --camera-pose visual --frame 400
```

This is an offline contact prior, not measured forces or an online estimator.
The glove/skin proximity rule is specific to these recordings. Resting gap and
motion are zero by construction; camera drift and some image misalignment remain.
Native IMU replay and source timestamps/poses are unchanged. Turn both Contact
physics and Smooth motion off to inspect original poses. All 28 regression checks
pass, including GUI visibility; the actual player toggle and three windows were
also checked. Generated recordings and reports remain local under existing ignore
rules; code and instructions are versioned.

[Contact comparison and limitations](report/2026-12-05_00-12-39_CET/README.md).
