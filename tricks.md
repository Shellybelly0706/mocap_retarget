# Capture, reconstruction and replay: rules and inductive biases

[Documentation index](docs/README.md) · [Real2sim implementation and evidence](docs/real2sim.md)

This is a reusable prompt contract for continuing `mocap_retarget`, with a
2026-12-04 checkpoint for the 1204 takes. Read the relevant phase before changing
its code. These prompts preserve the user's intent, the assumptions that made
implementation possible, and the failures that remain visible in validation.
They do not certify the current reconstruction as accurate.

## Start every task with this prompt

> Build a reproducible egocentric capture pipeline combining Motive/OptiTrack,
> Neon RGB video and native Neon IMU data in an explicitly defined world frame.
> Preserve original measurements and timestamp identities. Use mocap to supply
> position and body motion; use native Neon quaternions, with a fixed initial
> registration, for glasses rotation. Calibrate each take independently, freeze
> calibration after its declared initial window, and validate by projecting the
> simulated scene into the actual Neon view. Keep Legacy replay available.
> Distinguish measurements, estimates, priors, display conveniences and held-out
> evidence. Expose disagreement rather than changing the inputs to conceal it.

Use these meanings throughout:

| Category | How to act |
| --- | --- |
| User requirement | Preserve it unless the user changes it. |
| Physical fact for this setup | Encode it explicitly; verify before transferring to another setup. |
| Inductive bias / modelling prior | Use it only within its stated scope; retain evidence when it fails. |
| Implementation default | Keep it configurable and record the actual value used. |
| Observation / benchmark | Attribute it to its take, method, resolution and evaluation subset. |
| Unverified assumption | Keep it visible; do not promote it to a measured fact. |

## Phase 1 — Plan and record the physical capture

> Record the physical configuration and sensor streams before designing a fit.
> Distinguish what was measured from what was inferred from a photograph or model.

- Pair Motive/OptiTrack upper-body tracking with Neon front-camera video and
  the Neon module's native IMU. The Companion/Monitor workflow makes recordings;
  the Ubuntu monitor is not itself the scene-video recorder.
- Record take IDs, capture date, device/module serial, export units and coordinate
  space, frame rates, clock domains, physical dimensions and marker/tag placement.
- For this experiment, use a 0.90 × 0.60 m tabletop and 0.85 m floor-to-top height.
  The operator's placement along the long edge is a setup sanity check. Never
  rotate the recovered world or move a measured trajectory merely to make the
  spectator view look plausible. The wearer can move during recorder startup.
- Keep four physical cube identities: 0 small red, 1 small blue, 2 large red,
  3 large blue. Small edges are 0.05 m; large edges are 0.07 m. Use darker red/blue
  materials, rigid cube shapes and top-mounted tagStandard52h13 patterns.
- Put table tag 4 at the front-right tabletop corner, flush with both edges.
  Its printed pattern is 0.05 m square, with no added external white margin.
  Record pattern rotation; “on the correct corner” does not determine tag axes.
- Assume the glasses are worn rigidly on the face during one take. Treat slippage
  or marker motion as a possible violation, not something to absorb silently.
- For future collections, seek independent clock and extrinsic checks and varied
  initial views where practical. Do not claim today's recordings contain a
  stationary startup, clock verification or a surveyed camera/head transform.

**Bias:** known dimensions, unique size/colour identities, a static table and a
rigid worn sensor reduce otherwise ambiguous monocular reconstruction.

## Phase 2 — Import and preserve source data

> Treat recordings as immutable evidence. Generate derived products separately.

- Import only relevant recordings; keep date/take/source names recognizable.
  Put raw captures and derived products under ignored `data/` directories.
- Preserve source video, IMU binaries/dtypes, calibration files, metadata,
  original CSV/C3D files, source frame IDs, timestamps, units and missing masks.
  Record source paths and hashes. Do not overwrite or rewrite originals.
- Use fresh output directories for new preprocessing/reconstruction runs.
  Keep failed/incomplete runs identifiable; archive development artifacts away
  from the active take directories.
- Keep tracking gaps missing. Do not turn missing markers into zeros, silently
  interpolate source XYZ, or backfill earlier frames from later observations.
- Read C3D independently with ezc3d; respect native start IDs, point units and
  negative-residual gaps. Keep data loading independent of fitting/GUI imports.
- Preserve original track names even when a separate anatomical association is
  corrected. A semantic correction is not a new measured trajectory.

**Bias:** none is needed to preserve observations. Any later interpolation,
tracking, filtering or hold must be stored as a derived estimate with provenance.

## Phase 3 — Preprocess and align time

> Align actual source timestamps, not file starts. Preserve the authoritative map.

- This is a mandatory data-preprocessing stage for **every take**, before IMU
  world/mount calibration, reconstruction or replay. Use the existing global
  timestamp method: Neon native UTC versus Motive Capture Start Time + row Time.
- A motion-correlation optimum is a diagnostic hypothesis, not a measured clock
  offset. Do not silently replace global-time alignment with a motion-fitted lag.
  The 2026-12-04 audit applied no timing correction.

- Crop to timestamp overlap and choose the nearest native Motive row for each
  native Neon video frame. `frame_alignment.csv` is authoritative.
- Retain the selected source Frame/Time cells and their original meanings. Keep
  UTC nanoseconds as integers; use relative floating-point seconds for numerics.
- Sample native Neon quaternions at the video timestamps using SLERP. Preserve
  bracketing IMU source indices, fractions and gap checks. Do not extrapolate or
  bridge long IMU gaps silently; the current interpolation limit is 50 ms.
- Do not equate Neon start and Motive start, or pair their first poses because
  both are called “frame zero.” The user moved between starting the recorders.
- Distinguish nearest-sample distance from clock accuracy. Motive/Neon clock
  agreement remains unverified. Time Echo observes Companion/Ubuntu offset,
  not the Motive Windows clock.
- Investigate offset/drift separately when evidence suggests it. Do not change
  pairing as an incidental fitting, calibration or replay adjustment. Any future
  corrected alignment must be explicit, versioned and compared with the original.

**Current checkpoint:** take 1 has 847 aligned frames, starting at native Neon
189; take 2 has 842, starting at 152. The initial 30-row windows are 189–218 and
152–181. Thirty rows means aligned video rows, not 30 raw IMU samples.

## Phase 4 — Define world, table and sensor frames

> Name every frame and write each transform's direction before composing it.

- Use metres and proper rotation matrices. Define `T_A_B` to map B coordinates
  into A: `p_A = R_A_B p_B + t_A_B`. Compose `T_A_C = T_A_B @ T_B_C`.
- Use the baseline Motive global frame as the scene's world/marker-tracking
  frame. Do not conflate it with Neon magnetic/gravity world, a rigid-body export
  pivot, the table frame or an individual AprilTag frame.
- Keep table origin at the front-right tabletop corner. Local +X points right
  along the 90 cm edge, +Y toward the back along the 60 cm edge, +Z upward.
  The tabletop occupies X in [-0.90, 0] and Y in [0, 0.60].
- Load the user-designated fixed world/table transform from
  `assets/background/test_scene/table_reference.json`; do not refit it to make
  later images agree. Preserve the independent baseline extraction provenance.
- That baseline used three observed corner-marker centres, inferred the fourth
  corner, and corrected the user-supplied 1 cm marker height above the surface.
  Horizontal marker-to-edge insets remain unknown. The measured marker rectangle
  is approximately 88.0 × 57.9 cm, not the nominal 90 × 60 cm tabletop.
- Store the table tag's centre and rotation relative to the table separately.
  A 5 cm flush-corner tag centre is offset [-0.025, +0.025] m from the origin;
  its printed/detected plane has a small explicit surface-height offset.
- Keep stored native quaternion order WXYZ explicit; convert to SciPy XYZW
  explicitly and validate finite unit rotations. Do not mix active/passive or
  inverse transforms to repair an apparent axis mismatch.
- Use OpenCV camera axes X right/Y down/Z forward. Neon IMU axes are X right/
  Y forward/Z up. MuJoCo's rendering camera uses X right/Y up/-Z forward.
  Apply and test these conversions explicitly.

**Bias / limit:** the fixed table is the user-designated reference for this
experiment. Its excellent temporal repeatability is not surveyed absolute
accuracy; the unknown insets remain an uncertainty in all downstream results.

## Phase 5 — Interpret marker meanings

> Trust valid measured XYZ, but allow anatomical meanings to be wrong.

- The known head markers are crown, central forehead/hairline, and anatomical
  right scalp. Use their geometry and Neon forward direction to detect clearly
  contradictory Motive HeadTop/HeadFront/HeadSide assignments.
- Keep source columns, names and coordinates unchanged. Save a separate per-frame
  role-to-source association, confidence and change events with original IDs/times.
  Show labels such as `HeadFront [src:HeadSide]` in the viewer.
- Reassociate only with clear geometric evidence. Retain the previous association
  when ambiguous; preserve missing XYZ rather than inventing the absent marker.
- The current crown-height and horizontal-heading tests assume an upright
  collection. Do not extend “highest point is crown” to arbitrary inverted or
  strongly tilted poses without revising and validating the model.
- Make displayed head-front follow the calibrated Neon/glasses forward axis.
  This is a fixed sensor-facing direction, not instantaneous gaze direction.
- Do not use the resulting head-front/IMU agreement as independent validation:
  the rendering was constructed to agree with that direction.
- Never infer unidentified hand/finger marker roles from their numbering.

**Current observation:** take 1 reassigns HeadFront from source HeadSide and
HeadSide from source HeadFront throughout the aligned take. Take 2 retains its
original head association. This is derived interpretation, not edited metadata.

## Phase 6 — Calibrate each take, then freeze calibration

> Calibrate from simultaneous initial observations; keep wearing parameters fixed.

- Require a calibration for every take. Do not transfer a different take's wearing
  transform or sensor world registration without an explicit justification.
- Use only the declared initial aligned window. The current default is 30 rows.
  Require enough simultaneous valid observations and expose weak observability,
  bounds, source rows, inliers and fitting residuals.
- Use initial table tag observations, and in real2sim the initial RGB table
  outline, to constrain the camera/world relation. Use the recording's own lens
  calibration and nominal fixed camera/IMU geometry.
- After this window, never use table tag 4 to update camera pose, sensor world
  registration or the wearing transform. Later table outlines may diagnose error;
  they do not supply playback poses. Keep cube tags 0–3 available for object motion.
- Retain three camera choices for saved real2sim replay: hardcoded (Legacy),
  calibrated from the initial table/tag window, and offline Real2sim. The offline
  option fits a fixed camera/head-marker calibration from multiple RGB table
  outlines with separate temporal-block validation; it does not change quaternion
  input or use later table-tag poses. Compare identical world objects in all modes
  and keep initial calibration as default unless the candidate passes validation.
- Retain Legacy hardcoded head/glasses placement. Keep an initial calibrated
  placement selectable, with its source and meaning clearly identified.
- In the older residual workflow, fit a fixed residual around Legacy. Defaults
  are 5 cm face-anchor correction and 10 degrees relative rotation; these are
  implementation acceptance bounds, not user-measured tolerances. Reject values
  outside the stated bounds. Increasing a bound does not establish accuracy.
- In the new real2sim workflow, reference measured head-marker centres directly.
  Fit fixed marker coordinates in the IMU frame and one constant world
  registration. Do not use the neutral SMPL-X nose/head joint as a surveyed
  physical reference. A marker-to-sensor lever arm is not the same quantity as
  a small anatomical wearing residual around the mesh nose.
- Preserve nominal camera/IMU extrinsics and CAD assembly geometry. Manufacturer
  nominal geometry is not a per-device survey or a camera-to-head calibration.
  Separate changing a coordinate origin from correcting an actual wearing error.

**Real2sim model:** with fixed initial marker offsets `r_j` in IMU coordinates,

```text
R_W_I(t) = R_W_N_fixed @ R_N_I_native(t)
p_W_I(t) = median_j [p_W_marker_j(t) - R_W_I(t) @ r_j]
T_W_C(t) = T_W_I(t) @ T_I_C_fixed
```

Only initially calibrated, currently observed marker offsets contribute. Keep
unknown offsets unknown. Save the calibration independently of the viewer.

## Phase 7 — Reconstruct glasses motion

> Use one declared camera/IMU pose chain for the glasses and reconstructed objects.

- Always drive glasses rotation from native Neon module quaternions with a fixed
  initial world registration and fixed assembly transforms. Do not substitute
  mocap/head or visual-tracker rotation, even when it would look better.
- Fail clearly when required IMU data/registration is unavailable. Do not offer
  an orientation-source toggle, manual rotational override or hidden fallback.
  `--no-imu` is a body-fitting comparison, not permission to change glasses rotation.
- Native IMU data does not contain a measured 3-D position trajectory. Do not
  describe it as a relative six-DoF position sensor or claim that the legacy
  viewer integrated acceleration to recover position; it did not.
- In paired reconstruction, use measured mocap position with the selected fixed
  placement model. Keep the glasses on the physical head reference without making
  head rotation an alternative sensor orientation source.
- Distinguish native fused quaternions from raw angular velocity. Neon quaternions
  already include on-device accelerometer/gyro/magnetometer fusion. Initial world
  registration does not stop that internal estimate from changing later.
- Keep gyro propagation and independent image pose estimates diagnostic unless
  the user explicitly changes the orientation policy. Never relabel a diagnostic
  orientation as the required native quaternion trajectory.

**Historical failure to remember:** the older standalone glasses-only pipeline
used visual camera translation/rotation for cubes, while the displayed glasses
used IMU rotation. Its cubes could look internally consistent despite a wrong
world camera trajectory. Its table-plane tracker could also drift. Do not use
that appearance as evidence that the IMU camera chain was correct.

## Phase 8 — Reconstruct body and hands

> Explain what the body model represents and what its observations can support.

- Distinguish direct neutral SMPL-X visual retargeting from a saved marker fit.
  Today's test-scene skin is not a fitted participant-specific body/head surface.
- Use neutral SMPL-X and zero shape coefficients by default. Shape fitting must
  be explicit. Do not change head shape, forehead location or tilt to hide a
  glasses-mount or sensor-registration error.
- Where fitting is requested, retain the supported official SMPL-X/PyTorch,
  trained VPoser, Adam/L-BFGS workflow. VPoser supplies a body-pose prior, not a
  finger prior or an optimizer. Do not restore MoSh++ or the retired environment.
- Use the verified head layout regions. A marker is on a measured surface;
  an internal skeleton joint is not its physical marker centre.
- For these sparse-hand takes, show neutral dummy fingers following measured
  wrists. Do not present them as measured finger articulation.
- Keep unobserved leg motion fixed; hide lower-body skin/branches by default as
  a display choice. Do not refit or delete saved motion merely to hide legs.

**Bias:** anatomy, a neutral template, pose regularization and dummy articulation
fill unobserved model degrees of freedom. They do not create new measurements.

## Phase 9 — Reconstruct the four objects

> Maintain four persistent identities, with six-DoF motion and explicit uncertainty.

- Keep the fixed inventory and dimensions from phase 1. Occlusion or a missing
  decode changes pose evidence, not the number of physical cubes.
- Use tag IDs when decoded. In the current real2sim workflow, known IDs with
  sufficient margin and at most one corrected bit can initialize/reset tracks.
  Refine PnP with native K/D; do not discard wide-angle tags on unrefined IPPE alone.
- Require the printed cube face to point upward relative to the table normal.
  This is the user's physical setup constraint, not camera-facing billboarding.
  Refine both planar pose candidates; reject downward normals and use causal
  orientation continuity to resolve subpixel-equivalent solutions. Retain lifts
  and tilts within the upward hemisphere. Never freeze a rejected face-down pose.
- Use short forward/backward-checked optical flow to bridge recognition gaps.
  The current maximum is 15 video frames. Reject bad/expired tracks and record
  whether the source is a decode or optical flow.
- If a tag is unreadable in frame zero, the known colour/size inventory can
  initialize it from its RGB side silhouette and known initial tabletop contact.
  Mark this as an estimate; retain quarter-turn yaw ambiguity. Apparent size alone
  is not a universal identity test under arbitrary perspective/occlusion.
- Initial contact is a scoped prior. The user confirmed that cubes can later be
  lifted or tilted. Do not snap all poses upright or force zero height throughout.
- Keep synthetic scene physics distinct from recorded replay. Synthetic cubes
  settle under gravity/contact; recorded poses drive kinematic replay bodies. Do
  not integrate gravity or let simulation overwrite recovered object trajectories.
- Use oriented-box vertices for table penetration checks. Preserve raw cube
  poses and save correction magnitudes. Today's implementation extends the table
  lower-bound plane and flags corrections above 3 cm; document that assumption
  before applying it to objects that may leave the tabletop region or fall.
- Treat a support correction as a prior-induced modification, not a new measured
  pose. Good-looking contact or tag reprojection does not establish world accuracy.
- Treat uncontacted resting cubes as fixed world objects supported by the table.
  Gate motion with known wrist/back-of-hand points and RGB glove proximity;
  remove common camera image motion using other stationary cubes when available.
  During contact use filtered relative tag motion and hand-guided occlusion
  estimates. After release use gravity/support settling. Keep raw PnP and missing
  masks separately from these model estimates. Contact is inferred, not a force
  measurement; the current black-glove prior is specific to this setup.
- After a tracking failure, hold the last valid display pose to avoid blinking.
  Do not overwrite missing source measurements, imply the cube stayed still, or
  use a future observation to fill an earlier frame.

**Source states:** 0 absent, 1 decoded tag, 2 optical flow, 3 initial RGB estimate;
store the last valid source row separately for held poses.

### Unresolved tag-scale discrepancy

The user originally described full 5/7 cm cube-top printed patterns without extra
margins. Today's saved scale reference instead contains approximately 5 cm
printed patterns for all four cubes, and the current large-cube assets have a
5 cm pattern on a 7 cm white top. These are different assumptions.

> Preserve both the original user statement and the actual reference used for
> today's results. Verify physical printed extent and detector corner convention
> before resolving this discrepancy or transferring the scale to another setup.
> Do not silently equate cube edge, sticker extent and detected code boundary,
> or claim the existing inferred scale was physically surveyed.

The current standard52h13 convention uses a 30 mm detected boundary for the
50 mm table pattern (6/10 modules). Existing cube detected boundaries are about
29.08, 29.61, 29.43 and 30.03 mm. Today's benchmarks use that saved reference.

## Phase 10 — Validate real2sim in the actual camera view

> The reconstructed Neon view must agree with the recorded view. Measure it.

- Render from the reconstructed sensor camera, not an arbitrary spectator view.
  Use the same camera pose chain for the rendered scene and reconstructed cubes.
- Load each recording's `calibration.bin`. Use its focal lengths, principal point,
  resolution and eight-coefficient OpenCV rational distortion. Do not guess a
  webcam FOV or select the four-coefficient fisheye API just from appearance.
- Apply distortion exactly once. Compare rectified RGB with a render using the
  same rectified matrix, or distort the render into the original Neon pixel grid.
  Track invalid rectification pixels explicitly.
- Check inverse-distortion convergence near image edges. Test OpenCV projection
  against actual rendered MuJoCo pixels. Project dense edge samples for curved
  outlines in distorted images; joining only distorted corner points is inadequate.
- Compare table edges first because they test the camera independently of cube
  tag fits. Keep the fixed table pose independent of the image calibration.
- Produce real/sim views, edge overlays, RGB difference images and per-frame
  metrics. Report resolution, source IDs, calibration/held-out split and coverage.
- Use table envelope IoU and accepted corner errors; use cube colour regions
  only where observable. A white-table/green-floor mask is a dataset-specific
  segmentation prior, not manually annotated ground truth.
- Report model limitations: rectangular tabletop versus real notches, hands and
  occlusions, approximate materials/lighting/legs/background, tag scale and clock
  assumptions. RGB MAE includes appearance differences as well as geometry.
- Hold out later frames. Never call initial fitting residuals, tag corner
  reprojection, imposed support, or constrained head-facing agreement independent
  reconstruction accuracy.

**Diagnostic bias:** a rigid table and known dimensions make a useful redundant
camera check. Outline-derived camera poses remain diagnostic; they must not
silently replace the required native-IMU playback orientation.

## Phase 11 — Replay without changing the saved evidence

> Make comparison easy while preserving one source-frame clock and clear states.

- Reuse the shared Player settings for paired and test-scene replay: timeline,
  paused start, play/pause, restart, previous/next, speed, loop and view reset.
  MuJoCo and Neon RGB must advance using one frame index and source timestamp.
- Keep mouse orbit/pan/zoom responsive while paused. Changing a spectator camera
  must not change reconstructed world poses, calibration or video frame selection.
- Preserve the requested opposite-side table inspection view. Keep observer view
  choices separate from the calibrated first-person Neon rendering used for metrics.
- Show raw marker centres by default; do not require a parser/CLI flag. Keep the
  Player checkbox for hiding them.
- Open a third native window to the right of real RGB showing the simulated Neon
  camera from the same compiled sensor/object poses and recorded lens model.
  Synchronize all three views on seek, pause, playback, looping and mount changes.
  Keep debug overlays/approximate body skin out of the table/cube camera comparison.
  Use equal pixel canvases, aspect ratios and external annotation margins for
  real/sim images; synchronize their window resizing and retain full image content.
- Expose Raw markers, SMPL-X skin/skeleton/transparency, table frame, cube axes,
  IMU axes, trajectory, detections and hold-missing controls as applicable.
- Keep Legacy and Calibrated placement selectable. Identify which calibration
  workflow a result uses; these labels must not conceal different camera sources.
- Without `--real2sim`, preserve the ordinary viewer's Legacy default and explicit
  residual acceptance bounds. With a saved real2sim result, start Calibrated and
  retain Legacy as a comparison.
- Draw true current detection boxes/IDs and distinguish TAG, TRACKED, INITIAL RGB
  and HELD states. Do not display a held/projected box as a new detector result.
- Raw marker toggles show recorded centres and gaps. Skeleton joints, dummy
  fingers, held objects and skin are different layers with different evidential
  status. Show cube-centre coordinate axes and correct table/IMU axes.
- Keep saved missing masks intact. Do not bridge unknown trajectory segments
  merely for a smoother line or interpret a displayed gap as an IMU dropout
  without checking native sample timestamps.

## Phase 12 — Implement, test and report reproducibly

> Make the next take repeat today's workflow locally without hidden notebook state.

- Put reusable processing under `src/utils/`; keep IO, calibration, reconstruction,
  rendering and transport separate. Keep calibration in source modules, not
  embedded in a visualization script. Use `utils.paths` for shared locations.
- Put runnable workflows under `tests/`, regression checks under `tests/unit/`,
  guides under `docs/`, assets under their existing avatar/Neon/background groups.
- Use the single supported `mocap_torch` environment. Do not add a competing
  environment or restore retired dependencies. Load required pretrained assets
  strictly; no random replacement for missing weights.
- Prefer checks with known geometric answers: transform composition, rendered
  pixel conventions, rational distortion round trips, initial-only data access,
  unchanged source XYZ/IDs, gap handling and causal holds.
- Verify real recordings and actual GUI transport where relevant. Check compiled
  glasses orientation, head-facing convention, both mount modes, source mapping
  and four-object persistence. Separate smoke checks from full-take evaluation.
- Save human-facing comparison reports under root `report/<timestamp>/`, using
  Europe/Berlin time. Keep same-frame method panels, overlap videos, metrics and
  explicit failed-frame reviews together. Keep generated private imagery ignored
  by Git and retain separate timestamp folders for later comparisons.
- Record source/configuration hashes, parameters, initial fit rows, failed frames,
  correction magnitudes, diagnostic confidence and assumptions with each result.
- Report remaining error and coverage. Do not say “calibrated,” “aligned,”
  “ground truth” or “reconstructed” as if the word itself established accuracy.
- Update this contract when the user changes a requirement. Update the dated
  evidence checkpoint separately when measurements improve; retain comparable
  baselines rather than rewriting the history of what produced today's result.

## 2026-12-04 evidence checkpoint — preserve the limits too

The full local real2sim comparison processed 847/842 aligned frames for take 1/2.
Nineteen targeted tests and all 1,689 playback-frame checks passed. These checks
establish tested code/data invariants, not physical accuracy.

| Measurement | Take 1 | Take 2 | Interpretation |
| --- | ---: | ---: | --- |
| Initial median table-corner error | 1.35 px | 2.06 px | Initial fitting consistency |
| Held-out median table-corner error | 33.78 px | 24.86 px | Full-take projection remains inaccurate |
| Accepted held-out corner observations | 176 | 255 | Automatic outline diagnostic coverage |
| Held-out median table-envelope IoU | 0.772 | 0.816 | Improved but incomplete projection agreement |
| Previous calibrated baseline median IoU | 0.673 | 0.777 | Comparison using the same image observations |
| Native quaternion/head-marker direction error, median | 8.00° | 7.39° | Time-varying stream disagreement |
| Gyro diagnostic/head-marker direction error, median | 3.61° | 4.03° | Better redundant motion agreement; not ground truth |
| Marker-pair length error, median | 0.81 mm | 3.07 mm | Constellation remains nearly rigid |
| Native IMU intervals over 50 ms | 0 | 0 | Large disagreement is not explained by such dropouts |

Pixel metrics use the 640×480 rectified view and accepted automatic observations,
not all native 1600×1200 pixels or surveyed pose truth. Gyro propagation never
changes playback. Better gyro agreement suggests that time-varying corrections
in the supplied fused quaternions contribute; magnetic interference/convergence
has not been proven. Timing, fixed axes/extrinsics, marker motion and table/scale
uncertainty remain possible contributors. Do not claim that a larger permitted
mount residual fixes these errors.

Local evidence: `data/1204/real2sim/take_1` and `take_2`, especially `report.json`,
`camera_calibration.json`, `frame_metrics.csv`, `imu_diagnostics.json`, the raw-view
and rectified comparison videos, and saved pose/source-state arrays.

## Implementation map

| Phase | Current reusable code / entry point |
| --- | --- |
| Timestamp alignment | `tests/align_recording.py`, `src/utils/synchronization/`, `src/utils/recording/session.py` |
| Head meanings and raw XYZ display | `src/utils/recording/head_marker_semantics.py`, `raw_markers.py` |
| Initial sensor calibration | `src/utils/neon/imu_calibration.py`, `head_calibration.py`, `head_reconstruction.py`, `residual_mount.py` |
| Body retargeting and fitting | `src/utils/recording/test_scene_avatar.py`, `src/utils/smplx/neutral.py`, `torch_pipeline.py` |
| Cube PnP, support and image tracks | `src/utils/neon/cube_reconstruction.py`, `real2sim/tracking.py`, `real2sim/cube_initialization.py` |
| Camera-matched reconstruction and metrics | `tests/real2sim.py`, `src/utils/neon/real2sim/{calibration,projection,observations,rendering,workflow}.py` |
| Read-only IMU diagnosis | `tests/check_real2sim_imu.py`, `src/utils/neon/real2sim/imu_diagnostics.py` |
| Native replay | `tests/visualize_test_scene.py`, `src/utils/neon/real2sim/viewer.py`, `src/utils/recording/player_settings.py` |

See [real2sim](docs/real2sim.md) for executable commands and output formats,
[alignment](docs/alignment.md) for clock assumptions, and [Neon reconstruction](docs/neon_imu.md)
for the earlier residual workflow. The prompts define intended constraints; inspect
current code and reports before asserting that every assumption has been validated.

## Copyable continuation prompt

> Read `AGENTS.md`, `tricks.md` and `docs/real2sim.md`.
> Continue from the 1204 take 1/2 results and their saved reports. Preserve raw
> recordings, source timestamps/mapping, the fixed table reference, four persistent
> cube identities, Legacy comparison, native-IMU-only glasses rotation and the
> initial-only table-tag rule. Investigate held-out camera projection errors using
> measured head markers and redundant image/gyro diagnostics. Keep diagnostic
> hypotheses separate from accepted calibration and playback sources. Verify the
> unresolved physical tag scale rather than assuming it. Improve one identifiable
> cause at a time, compare against the existing held-out metrics, and report both
> improvements and remaining errors with their coverage and assumptions.

## 2026-12-04 pipeline audit checkpoint

The full audit is saved in `report/2026-12-04_22-21-56_CET/`. Both paired
reconstructions fail held-out camera projection validation; a procedure named
Calibrated is not an accuracy pass. Take 1/aligned 194 (native 383) has a roughly
46-degree camera-orientation discrepancy and 168/131 px calibrated/Real2sim
table-corner error on the 640x480 rectified canvas. Recording rational lens
parameters and actual MuJoCo projection were checked; raster/warp differences
were below 1.6 px. Changing heading disagreement remains the dominant measured
pose-chain failure. Do not diagnose a particular hardware or magnetic cause as
proven, or hide it with the offline 9.7/18.9 cm lever-arm corrections. Global UTC
alignment and native quaternion replay remain unchanged. The exploratory
100 ms mocap/video motion optimum is not an accepted clock correction.
