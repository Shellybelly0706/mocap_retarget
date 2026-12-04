# Camera-matched Neon real-to-sim reconstruction

[Documentation index](README.md)

`tests/real2sim.py` reconstructs and evaluates the paired tabletop takes locally.
It produces actual MuJoCo first-person renders at the reconstructed Neon camera
pose, video overlays, pixel differences, per-frame metrics and a provenance report.
It uses the supported `mocap_torch` environment and existing source recordings;
no online service, extra model or second environment is needed.

## Run and inspect

```bash
# Both 1204 takes, full source-frame coverage; use a fresh output directory.
MUJOCO_GL=egl python tests/real2sim.py --take both

# A faster sampled comparison, retaining original IDs/timestamps.
MUJOCO_GL=egl python tests/real2sim.py --take 2 --stride 5 \
  --output data/1204/real2sim_sample_take2

# Another local aligned recording using the same workflow.
MUJOCO_GL=egl python tests/real2sim.py --take 1 \
  --result PATH_TO_CACHED_RECONSTRUCTION --session PATH_TO_ALIGNED_SESSION \
  --output NEW_OUTPUT_DIRECTORY

# Read-only quaternion / gyro consistency check; never changes playback.
python tests/check_real2sim_imu.py --take both

# Replay saved calibrated poses with SMPL-X, raw markers and the shared player.
python tests/visualize_test_scene.py --take 2 \
  --real2sim data/1204/real2sim/take_2
```

Default outputs are `data/1204/real2sim/take_1` and `take_2`. Open `index.html`
locally or play `comparison_raw.mp4`. The raw movie compares the original
wide-angle Neon pixel grid against a rendered image with the same distortion.
`comparison.mp4` contains rectified RGB, MuJoCo, an edge overlay and RGB pixel
differences. Both are H.264 when local FFmpeg is available.

Replay opens three native view windows from left to right: the orbitable MuJoCo
scene, real Neon video, and the simulated Neon camera. The right view uses the
current compiled sensor/cube poses and the recording's lens distortion, showing
the table and cubes without debug markers or approximate body skin. All three
share one source frame/time. Raw markers are visible by default in the observer
scene; the Player checkbox can hide them. No raw-marker command-line opt-in is
needed.

The 3-D replay starts in Calibrated mode for a real2sim result. Its mount selector
also retains Legacy, including the original fixed world registration. Both use
native Neon quaternions; neither mode substitutes head or visual rotations.
The ordinary viewer without `--real2sim` retains its existing default and bounded
SMPL-X-origin residual workflow. The new calibrated result references measured
head markers directly; its physical marker-to-sensor lever arms are not the same
quantity as an anatomical wearing residual around the neutral mesh's nose.

## Compare three fixed camera transforms

```bash
# Fit an offline candidate and export actual 50% real/sim overlap movies.
# Parent reconstruction stays unchanged. Use a fresh camera_alignment directory.
MUJOCO_GL=egl python tests/evaluate_camera_alignment.py --take both

# Inspect the candidate in the three-window player; no orientation-source change.
python tests/visualize_test_scene.py --take 2 \
  --real2sim data/1204/real2sim/take_2 --glasses-mount real2sim
```

The player now exposes **hardcoded / calibrated / real2sim** for a saved real2sim
result. `legacy` remains a command-line alias for hardcoded. Startup remains
Calibrated; select an offline candidate explicitly after inspecting its report.

- **Hardcoded:** original CAD face-anchor mount and source fixed world registration.
- **Calibrated:** the saved initial-window table/tag calibration with measured
  head-marker lever arms, frozen after the initial window.
- **Real2sim:** an offline fixed transform estimated from multiple table-outline
  observations, mocap marker XYZ and the same native quaternion motion. The
  manufacturer camera/IMU assembly transform is retained; fit a constant world
  registration and marker-to-sensor lever arm. No per-frame visual orientation
  or gyro orientation is introduced. Later table tag 4 detections are not inputs.

The **Real/sim overlay** checkbox blends the right camera pane with the matching
real frame at 50%, without changing camera poses or source timestamps.

All three inspect identical world table/cube trajectories so camera errors cannot
be hidden by re-solving object positions for each camera. The ordinary viewer
without `--real2sim` retains its existing Legacy/initial-residual workflow.

Offline estimation uses alternating **two-second blocks** for training and held-
out evaluation. This new offline mode is distinct from initial-only calibration;
RGB table outlines across the take can fit its constant transform. The candidate
is saved under `camera_alignment/` with unchanged source IDs/timestamps, parameters,
training/evaluation rows, error CSV, overlap video, snapshots and a local HTML
report. It does not overwrite the parent poses or automatically replace replay.

The overlap movie compares hardcoded, calibrated and real2sim side by side,
blending real and rendered foreground pixels at 50%. Yellow outlines are image-
derived table edges; magenta outlines are projected simulation edges. Both use
the original distorted pixel grid. Labels identify fitting versus held-out frames.

Initial evaluation at 640×480 on the same held-out blocks gives median table-
corner errors of approximately 39.75/29.45 px (hardcoded), 36.45/25.03 px
(initial Calibrated), and 32.56/23.78 px (offline Real2sim), for take 1/2.
The offline fit requires extra lever-arm shifts of about 9.7/18.9 cm. These exceed
the comparison's conservative 5 cm residual check, so **Calibrated remains the
recommended default**. Lower pixel error alone is insufficient to validate a
large mount correction. Exact counts and fitted transforms are in each report.

## What is calibrated, and what stays fixed

The first 30 authoritative aligned rows form the explicit calibration window.
Native starts are not treated as simultaneous. Initial table-tag observations and
RGB tabletop edge intersections constrain a single fixed IMU-world registration
and fixed marker-to-IMU lever arms. The reference is measured HeadTop, with other
available head markers contributing fixed redundant sensor-origin estimates.
Wrong source head labels are handled by the existing audited semantic association.
No SMPL-X joint or template nose surface supplies the physical camera origin.

For marker j, with initially calibrated IMU-frame coordinate `r_j`:

```text
R_world_IMU(t) = R_world_registration_fixed @ R_native_IMU(t)
p_world_IMU(t) = robust median_j [p_world_marker_j(t) - R_world_IMU(t) @ r_j]
T_world_camera(t) = T_world_IMU(t) @ T_IMU_camera_fixed
```

Only initially observed marker offsets are usable; later frames cannot calibrate
new offsets. Marker XYZ, source labels/IDs, missing samples and the authoritative
timestamp pairing remain unchanged. No accelerometer translation is integrated.
The six-parameter initial image fit has explicit bounds and weak priors; it does
not change camera intrinsics, distortion, object scale or the fixed table pose.
The nominal factory camera/IMU transform remains a calibration assumption.

After initialization, table tag 4 is never used to update the pose. Later table
outlines are held-out measurements only. Outline-derived camera poses appear only
in diagnostic angular/position errors, never as playback rotation or translation.

## Lens and rendering conventions

Each recording supplies its own `calibration.bin`. Neon uses OpenCV's eight-
coefficient rational distortion model here, not the four-coefficient fisheye API.
The rectified view has one fixed matrix, explicit valid-pixel mask and known
resolution. Native tag corners use iterative inverse distortion; the default
five inverse iterations can leave several native pixels of error near the edges.

MuJoCo's OpenGL camera axes are converted explicitly from OpenCV axes, with
separate X/Y focal lengths and principal point. Tests compare rendered geometry
pixels against analytic OpenCV projections. A pinhole render is mapped back into
the original distorted image grid for `comparison_raw.mp4`; it is not compared
directly against a distorted frame without this mapping.

## Four persistent cubes

The inventory is fixed: IDs 0/1 are 5 cm red/blue cubes; IDs 2/3 are 7 cm red/blue.
The existing per-cube printed-pattern/detected-boundary scale reference is retained
and included in the report. Cube body size and tag boundary size are different
quantities. Explicitly verify that physical scale reference for other recordings.

High-margin known tag IDs with at most one corrected bit initialize/reset a track.
Both planar IPPE solutions are refined with native K/D. The tagged face must
point into the upward table hemisphere; reject downward solutions. Within a
0.5-pixel reprojection tie, prefer causal orientation continuity. This resolves
small-tag flips without forcing every cube upright or rotating textures toward
the observer. Rejected poses retain the last valid display pose.
PnP is refined with native K/D. Forward/backward-checked optical flow can bridge
short recognition gaps (at most 15 frames). Failed or expired tracks retain the
last valid 3-D display pose; they do not count as new measurements.

When a tag is unreadable in frame zero, RGB colour/size identifies the cube and
its coloured side silhouette estimates an initial pose using the known initial
resting configuration. This assumption applies to initialization only. These are
explicit RGB estimates with quarter-turn yaw ambiguity, not decoded tags. They
are held until later tag observations become available. Lifting/tilting remains
possible after initialization while the tagged face stays upward. The table lower-bound correction is retained and
reported separately, including raw unconstrained cube poses.

`cube_observation_source`: 0 absent, 1 decoded tag, 2 short optical-flow track,
3 initial RGB estimate. `cube_held_source` identifies the last valid source row.
No future samples are used to fill earlier missing observations.

## Contact, stationary objects and support

The accepted cube poses now pass through a causal REST / INTERACTION / SETTLING
model. In REST, each cube is fixed in world coordinates with its bottom on the
table. Independent tag noise cannot move an untouched cube or make it hover.
Initial poses use the known resting configuration, including an upright top face.

INTERACTION requires nearby explicitly named wrist/back-of-hand markers together
with black-glove proximity in RGB. A homography from at least two uncontacted
cube tags removes common image motion when available, so moving the camera does
not itself count as moving a cube. Subpixel relative motion is suppressed.
During an interaction, hand translation predicts short occlusions; relative tag
motion and rotation provide filtered corrections. Lifts and tilts remain allowed,
and the printed face stays in the upward table hemisphere.

After evidence of release, SETTLING applies a gravity/support prior and returns
the cube to a fixed supported pose. This is a reduced tabletop dynamics model,
not identified friction/contact parameters or detailed finger/force measurements.
Throws, stacking and external forces are outside its current assumptions. Black-
glove segmentation and contact thresholds are specific to this capture setup.

Raw observations are not overwritten. `world_cube_raw` retains unconstrained PnP;
`world_cube_pnp` retains the image-pose result before the dynamics model;
`world_cube` is the final supported/contact estimate. `cube_valid` remains the
original image-pose availability mask. `cube_motion_state`, `cube_contact_hand`,
`cube_motion_measurement_used`, `hand_image_contact` and `cube_image_motion_px`
identify the derived state/evidence. `object_dynamics.json` records parameters
and statistics. REST/INTERACTION/SETTLING labels are not new detector results.

The live real and simulated camera panes use equal 960×720 image canvases and
identical annotation margins above the images. Lens distortion is applied once,
full image content is retained, and resizing either camera window keeps both
window dimensions aligned. A remaining difference in projected table size or
shape is a camera-pose/calibration error, not something corrected by stretching
one image. The simulated first-person pane deliberately shows the tracked table
and cubes without debug markers or approximate body skin.

## Files and accuracy interpretation

- `report.json`: calibration, held-out statistics, inventory, assumptions and hashes.
- `camera_calibration.json`: frozen registration/lever arms and initial fit source IDs.
- `real2sim_poses.npz`: aligned source IDs/timestamps, IMU/camera/cube world poses,
  raw cube poses, observation/hold states, K/D and image-derived observations.
- `frame_metrics.csv`: framewise image-space and rigid-head consistency measurements.
- `comparison_raw.mp4`, `comparison.mp4`, `frame_*.jpg`, `raw_overlay_*.jpg`:
  camera-matched visual evidence.
- `alignment_metrics.png`, `index.html`: summary plot and local report.

Pixels are measured at the stated rectified resolution (default 640×480), not
native 1600×1200. Table envelope IoU is an automatic white-table/green-floor mask
comparison. Corner errors require four unclipped edge intersections with an
acceptable independent rectangular-table PnP fit; report their coverage. Side
notches, occlusions and segmentation error limit these measurements. RGB MAE
includes lighting, materials and missing real surroundings. Colour IoU is only
reported when both real and rendered coloured side pixels are observable.
Cube tag reprojection is a fitting residual, not independent pose accuracy.

The first completed 1204 comparison contains 847/842 aligned frames. Initial
median table-corner errors are about 1.35/2.06 px, but held-out medians grow to
33.78/24.86 px (176/255 accepted outline observations). Held-out table-envelope
IoU improves from the previous calibrated baseline's 0.673/0.777 to 0.772/0.816.
This is an improvement, not a successful full-take alignment.

IMU-versus-measured-head-marker direction differences are about 8.00/7.39 degrees
median, while corresponding marker-pair length errors remain about 0.81/3.07 mm.
These observations support a time-varying stream disagreement that one constant
mount correction cannot remove. They do not by themselves distinguish native
quaternion drift, timing error, marker motion or remaining geometric assumptions.
A separate read-only gyro propagation check gives median head-direction errors
of 3.61/4.03 degrees, compared with native fused-quaternion errors of 8.00/7.39.
No raw IMU interval exceeds 50 ms. This suggests corrections in the supplied
fused orientation contribute to the disagreement; it does not prove a magnetic
cause or make gyro-only propagation ground truth. `imu_diagnostics.json`, CSV
and PNG preserve this check separately, without changing replay.

Neon's supplied quaternions come from an on-device fusion engine combining
accelerometer, gyro and magnetometer measurements. The manufacturer notes that
absolute yaw can take time to converge: [IMU data streams](https://docs.pupil-labs.com/neon/data-collection/data-streams/)
and [IMU calibration](https://docs.pupil-labs.com/neon/data-collection/calibrating-the-imu/).
Initial registration into the mocap world and this internal sensor calibration
are different operations.

Do not replace raw IMU rotation to hide this failure. Initial calibration fit
quality alone must not be presented as evidence that the full recording matches.

Reusable implementation lives in `src/utils/neon/real2sim/`: projection, image
observations, calibration, tracking, cube initialization, rendering, workflow and
saved-result replay are separate modules. Run regression checks with:

```bash
MUJOCO_GL=egl python -m unittest discover -s tests/unit -p test_real2sim.py -v
```
