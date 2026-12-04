# Project purpose and supported workflow

Build an egocentric data collection pipeline pairing OptiTrack/Motive upper-body
motion with Pupil Labs Neon front-camera video. Fitting, visualization and avatar
retargeting support that objective. The unified collection/session exporter is
still under development; do not describe the repository as only a body fitter.
Read `README.md`, `docs/README.md`, `docs/environment.md` and
`docs/roadmap.md` for current behavior and limits.

## Pipeline rules and modelling assumptions

Before changing capture, preprocessing, calibration, reconstruction, real2sim or
replay, read `tricks.md`. It contains the user's phased
prompt contract, the scope of modelling priors, and the dated 1204 evidence and
unresolved assumptions. Preserve the distinction between user requirements,
implementation defaults, derived estimates and independently validated accuracy.
Update its rules when the user changes them; update dated benchmarks separately.

## GPU fitting on chi

The user requested merging the GPU pipeline into `chi` and completely removing
the MoSh++ dependency. Root `environment.yml` defines the single supported
`mocap_torch` environment: Python 3.10, PyTorch 2.7.1+cu128 and official SMPL-X.
Do not restore the retired native solver, bundled mesh package, archive installer,
Python 3.7 setup or alternate backend selector. Do not add another environment
YAML or requirements file. Keep upstream VPoser architecture loading through
the pinned `human_body_prior` package; it does not supply the fitting optimizer.

`tests/fit_smplx.py` and viewer `--fit-smplx` use `utils.smplx.torch_pipeline`.
`torch_fitting` implements Adam then L-BFGS, shared bounded triangle attachments
and overlapping pose windows. VPoser is a frozen trained body-pose prior, not a
finger prior or optimizer. Strictly load pretrained weights, record hashes and
never silently substitute random weights. `tests/setup_environment.py --device
cuda` checks actual model/VPoser gradients and viewer imports without compiling
native solver extensions. A dependency or smoke check is not a full-take fit.

Use `SMPLX_NEUTRAL.npz` and fixed zero betas by default. `--fit-shape` is explicit;
do not infer participant gender from fitted shape or claim the mean body is a
subject-specific reconstruction. Unobserved leg rotations remain fixed.
Fourteen custom hand tracks remain unmapped: never guess their identities from
numbers. Finger fitting requires explicit finger groups and currently has only
a mean-pose penalty, with anatomy/contact/penetration validation still open.
The fitter remains experimental pending held-out accuracy and temporal checks.

The three head markers were verified by the user: crown, anatomical right scalp
and central forehead at the hairline on the sagittal midline. Use the derived
`Zixuan_upper_25` layout. Keep the forehead attachment on exact canonical X=0
and in the high 50–80% eye-to-crown band. Keep right/crown markers in annotated
regions. Hairline height is a search region, not a measured SMPL-X landmark.
Neck/head refinement is regularized around VPoser. Expose remaining residuals
instead of lowering the forehead marker or biasing head tilt to hide error.

Native Neon IMU gravity is the requested head pitch/roll baseline despite the
uncalibrated initial position. Use fixed nominal head/module axes, no free tilt
offset fitted from a biased head, no magnetic yaw constraint and no integrated
IMU translation. `imu_fitting` validates source CSV hash/frame IDs and the
unchanged paired mapping, then samples native quaternions at original source
timestamps. Clock agreement and worn extrinsics remain assumptions. `--no-imu`
is an explicit comparison. Do not apply the default session to another take.

## Data, assets and synchronization

- Preserve original recordings, timestamps, frame IDs, units, coordinate
  conventions and missing markers/frames. Generated fits retain source IDs;
  saved frames must not be silently interpolated for playback.
- Store captures, derived sessions/results and additional private weights under
  ignored root `data/`. The licensed SMPL-X assets already supplied in Git LFS
  remain under `assets/avatar/smplx/`. Do not commit additional VPoser weights.
- C3D loading uses independent ezc3d and retains native zero/nonzero start IDs,
  point units and negative-residual gaps. Layout initialization only transfers
  exact labels from an explicit reference layout; unknown assignments stay null.
  Historical paths in layout provenance are metadata, not runtime dependencies.
- Alignment crops by global timestamps and nearest-row samples to native Neon
  video frames. `frame_alignment.csv` is authoritative. Sampled Motive CSV
  Frame/Time cells and rate metadata retain their source meaning. Do not apply
  IMU timing correction or alter pairing as part of fitting/viewer changes.
- Motive/Neon clock agreement is explicitly unverified. Time Echo measures
  Ubuntu minus Companion time, not the Motive Windows clock. Sample proximity
  does not establish synchronization accuracy.
- `src/neon/` monitors clock offset. Companion/Monitor makes the recordings;
  the monitor does not capture scene video. Motion and scene video remain core
  streams; gaze/IMU support them rather than substitute for either.
- Retired solver assets are preserved locally under ignored
  `data/archive/retired_solver_assets/`. Do not treat them as installation inputs
  or add them back. Do not rewrite Git history merely to remove the old runtime.

## Code and playback

Put reusable helpers under `src/utils/`, grouped into `optitrack`, `markers`,
`smplx`, `synchronization`, `avatars`, `neon` and `recording`. Use `utils.paths`
for shared locations. Keep data loading, processing, scene construction and
playback separate; data-only imports must not require fitting/GUI dependencies.
Runnable workflows belong under `tests/` and regression checks in `tests/unit/`.
Keep documentation and examples aligned with supported CLI options. Detailed
project guides live in `docs/`, with navigation in `docs/README.md`. Keep root
`README.md` concise; asset-specific provenance stays beside its assets. Research
PDFs and citations belong in `docs/papers/` with descriptive filenames and official
source links. Update guide links when moving documentation.

`visualize_recording.py` opens separate native MuJoCo, video and Player settings
windows sharing one clock/frame index. Mouse camera controls must work while
paused and playing without advancing video. Default to the SMPL-X skeleton;
Motive is an explicit comparison. Hide lower-body skin/leg branches by default
as a display-only cut of saved parameters; `--full-body` restores them. Do not
refit solely to hide legs. Without saved fitting parameters the neutral skin
is direct visual retargeting, not a completed marker fit.

Neon CAD nose/brow mounting and temple-arm opening are visual approximations.
Do not change head shape to fit glasses or call factory intrinsics a surveyed
camera-to-head extrinsic calibration. Preserve camera/IMU assembly geometry and
debug axes. IMU is in the top bar, local X right/Y forward/Z up; its world is
not the OptiTrack world. Glasses orientation must always come from timestamp-matched
native Neon IMU quaternions with fixed world registration and camera/IMU geometry.
Never substitute head/mocap or visual-tracker rotation, including as a fallback.
Fail clearly when IMU input/registration is unavailable. Head motion may supply
translation only. Player settings must not offer an orientation-source toggle or
manual rotation override. `--imu-orientation` is a compatibility flag, not opt-in.
`--no-imu` remains a body-fitting comparison and never disables glasses IMU rotation.

For paired test-scene fusion, glasses are worn on the face: head-front follows
the calibrated Neon forward direction and fixed sensor geometry, not Motive's
HeadFront label. Marker XYZ/source identities stay untouched; clearly wrong
head-marker meanings may be reassociated conservatively from their geometry
and Neon heading, with the original association recorded for audit. Do not infer
unidentified hand-marker roles. Player settings must expose Raw markers and
Legacy hardcoded placement and Calibrated fixed initial residual placement.
For saved real2sim results also expose the user-requested third Real2sim camera
calibration option. This offline mode may estimate fixed world registration and
marker-to-sensor lever arms from multi-frame RGB table outlines, with separate
temporal-block held-out evaluation. Keep native quaternion motion and factory
camera/IMU geometry fixed; do not use later table-tag poses or per-frame visual
rotation. Preserve the initial-only mode as the default until the offline
candidate passes accuracy and transform-plausibility checks. Compare cameras
against identical world object trajectories and retain the original reconstruction.
Raw markers must start visible without a CLI opt-in. Test-scene playback also
opens a synchronized simulated Neon camera window to the right of real RGB,
using the same current sensor/object poses and the recording's lens model.
Cube tagged faces must stay in the upward table hemisphere; resolve planar pose
ambiguity using that constraint and temporal continuity while retaining lift/tilt.
Uncontacted resting cubes stay fixed on the table; use explicit hand/image motion
evidence for interaction and gravity/support settling after release. Preserve raw
PnP and measurement masks separately from these physics/contact estimates.
Real/sim camera panes must use matching pixel canvases, aspect ratios and external
annotation margins, with synchronized resizing; never stretch away pose errors.
For the initial-residual workflow, reject corrections outside the explicit
minor-residual limits instead of silently fitting a different large mount.
Offline Real2sim candidates remain inspectable with their validation status;
a large fitted correction is not automatically an accepted wearing calibration. No later table-tag pose updates.

Group models/skins under `assets/avatar/`, Neon references under `assets/neon/`
and backgrounds under `assets/background/<theme>/`. Use shared asset paths.

## Verification

Run relevant checks in `mocap_torch`:

```bash
python -m unittest discover -s tests/unit -v
python tests/fit_smplx.py --help
python tests/visualize_recording.py --help
python tests/visualize_optitrack.py --help
```

Use `--check-only`/`--validate-only` for local captures without a GUI. For fitting
or runtime changes verify real GPU gradients and an actual fit when inputs are
available; inspect paired output. Report absent hardware/assets, remaining
accuracy limitations and whether a run was smoke-only. Do not claim independent
accuracy from agreement with a constraint used in the optimization.
