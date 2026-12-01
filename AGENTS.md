# Project purpose

This repository is building an **egocentric data collection pipeline** combining:

- **OptiTrack / Motive upper-body tracking**, including marker and skeleton
  motion exported as CSV or C3D.
- **Pupil Labs Neon front-facing scene/world-camera video**, with its exported
  frame timestamps.

The central objective is to pair the participant's egocentric view with their
upper-body motion over time. Motion fitting, visualization, and avatar
retargeting are supporting capabilities. Do not describe the project as only
a MoSh++/SMPL-X fitting or robot-retargeting project.

Read `README.md` for the intended collection workflow and current capabilities.
Read `TODO.md` for open calibration work and unresolved accuracy limitations.
Distinguish implemented tools from the unified collection/session-export
workflow that is still being developed.

## PyTorch/VPoser test branch

The user explicitly requested a test branch and a rebuilt GPU fitting environment.
On `test/pytorch-smplx-vposer`, root `environment.yml` defines `mocap_torch`
(Python 3.10 / NumPy 1.23.5 / PyTorch 2.7.1+cu128 / SMPL-X). Use it for the
new fitter and viewer; keep existing `mocap_data` and `moshpp` installations intact.
This branch-specific workflow supersedes the older default-environment references
below. Do not add a second environment YAML or requirements file.

`tests/fit_smplx.py` defaults to `--backend torch` here. Original MoSh++ is
explicit `--backend moshpp` in its Python 3.7 environment. The reusable CUDA
backend lives in `utils.smplx.torch_*` and `utils.smplx.vposer`. It uses the official
PyTorch SMPL-X layer and trained VPoser v2 decoder, Adam then L-BFGS, shared shape
and bounded surface-attachment calibration, plus overlapping temporal pose windows.
Keep lower-body rotations fixed by default for this upper-body capture.
VPoser is a body prior; do not describe it as a finger prior or optimizer.

The user authorized downloading VPoser in their logged-in official SMPL-X session.
Its archive is in Downloads and extracted under ignored `data/priors/vposer/V02_05`.
Do not commit these additional licensed weights. Loading is strict, records hashes,
and never silently substitutes random weights. `tests/setup_environment.py
--torch-fitting --device cuda --vposer-dir data/priors/vposer/V02_05` verifies real
GPU derivatives and viewer imports without compiling the native MoSh++ stack.

The user confirmed the three 1126 head markers: crown, anatomical right scalp,
and central forehead at the hairline on the sagittal midline. The torch default
is the derived `Zixuan_upper_25` layout; legacy `Zekun_upper_25` stays unchanged.
Its old HeadFront seed was on the side/back and HeadSide near the back. Keep
forehead barycentric attachment calibration on the exact canonical X=0 mesh
intersection and constrain right/crown markers to their annotated regions.
Neck/head may refine around VPoser with a pose penalty. SMPL-X has no measured
hairline height: the upper forehead band is a search region, not a measured
subject landmark. Report remaining head residuals instead of sliding attachments
off their verified anatomical regions to reduce error.

The 14 custom hand markers are still unmapped; do not invent correspondences.
The optional torch finger optimizer requires explicit finger layout groups and
currently has only a mean-pose penalty, not validated anatomical/contact constraints.
Keep this fitter experimental until accuracy, shape and temporal behavior are
compared against the CPU baseline. Save source IDs, gaps and timing unchanged in
viewer-compatible NPZ files. A smoke run or dependency install is not a full-take fit.

## Neutral mean shape and IMU head baseline

The user requested a less gendered appearance and explicitly selected the Neon
IMU as a baseline even though its initial position is not calibrated. Keep the
SMPL-X NEUTRAL asset and default to fixed zero betas (neutral mean); subject shape
optimization is explicit `--fit-shape`. Do not describe the old fitted coefficients
as evidence of the participant's gender. Unobserved legs remain fixed/hidden.

Use native IMU gravity tilt to constrain absolute pitch/roll with fixed nominal
head/module axes. Do not estimate a free tilt offset from the previously biased
fitted head; do not constrain magnetic yaw or integrate IMU position. The fitting
helper is `utils.smplx.imu_fitting`. It verifies source CSV hash/frame IDs and the
unchanged authoritative mapping, then samples IMU on original source timestamps.
Clock agreement remains assumed. The nominal worn head/module mount is not a
surveyed extrinsic calibration. `--no-imu` is an explicit comparison option.

Keep the forehead on the midline in a high hairline band (50–80% of the canonical
eye-to-crown span). The previous point was only about 27 mm above the eye line;
that low forehead fit and an upward head pitch contradicted the user's placement
and the IMU. Preserve residual errors visibly rather than moving the point down
to the brows to compensate for generic head-shape or marker calibration errors.

## Data and synchronization

- Treat motion and scene-camera video as the two core streams. Gaze and IMU
  data can support related work and alignment, but are not substitutes for
  either core stream.
- Preserve original recordings, timestamps, frame IDs, units, and coordinate
  conventions. Keep derived alignment and fitted motion identifiable as
  derived data.
- Make clock domains, offset direction, resampling, and alignment assumptions
  explicit in changes that affect synchronization. Retain missing-marker and
  missing-frame information rather than silently filling gaps.
- Neon Time Echo measures Ubuntu minus Neon Companion time. It does not
  measure the Motive Windows computer's clock offset. Do not assume that all
  devices share a clock or claim sub-millisecond accuracy without evidence.
- `tests/align_recording.py` performs the requested global-timestamp crop and
  nearest-row sampling onto native Neon video frames. It applies no IMU clock
  correction. The output mapping is authoritative; sampled Motive CSV Frame/Time
  cells and rate metadata retain their source meaning. The two device clocks'
  agreement is an explicit, unverified assumption.
- `src/neon/` is our clock-offset monitor. Recording happens through Neon
  Companion / Neon Monitor; the monitor does not capture scene video itself.
- Store imported sessions and generated results under root `data/`. Its
  contents are ignored by Git except `.gitkeep`; do not commit captures or
  generated session results. The user supplied licensed SMPL-X assets through
  Git LFS on `main`; these now live under `assets/avatar/smplx/`. Keep additional
  private models in ignored `data/` unless the user explicitly directs otherwise.

## Code organization

- Put reusable implementations in `src/utils/`, grouped by responsibility:
  `optitrack`, `markers`, `smplx`, `synchronization`, `avatars`, `neon`, and
  `recording` (paired-session IO, scenes and playback).
- Separate loading, processing, scene construction, and playback. Keep GUI and
  fitting dependencies out of data-only helpers where possible.
- Group avatar models and their derived textures/skins under `assets/avatar/`.
  Neon geometry and camera calibration live under `assets/neon/`.
- Group scene backgrounds under `assets/background/<theme>/`, such as
  `assets/background/christmas/`. Add future backgrounds as sibling themes
  and use `BACKGROUND_ASSETS_DIR` from `utils.paths` for their shared root.
- `tests/visualize_recording.py` opens separate native MuJoCo and Neon video
  windows, controlled by a third **Player settings** window. All three share
  one clock and aligned frame index. MuJoCo mouse controls must work while
  paused and playing without advancing the video. It loads the validated
  `assets/avatar/smplx/SMPLX_NEUTRAL.npz` by default, with the avatar's SMPL-X
  skeleton selected. The Motive skeleton is an explicit comparison option.
  Upper-body playback hides lower-body skin and leg skeleton branches by
  default; this is a display-only cut using the existing fitted parameters,
  not a reason to refit. `--full-body` restores the complete saved avatar.
  `--smplx-model` overrides the model path. Do not call the Motive skeleton or
  another avatar SMPL-X.
- The optional neutral SMPL-X skin path is visual retargeting, not MoSh++
  fitting. The real-model skin has been rendered; nose fit remains provisional. The
  default SMPL-X glasses anchor uses eye height and the nasal surface, with a CAD
  brow-bar standoff; do not restore the low nose-tip offset. `neon.frame_fit`
  opens the separate rigid CAD arms about nominal hinges for approximate skin
  clearance. It does not scale the glasses or alter the front camera/IMU assembly.
  Do not change the subject's head shape or call this a calibrated physical fit. Legs
  and face are untracked neutral pose. Neon nose-bridge placement is provisional
  and adjustable; factory camera intrinsics do not calibrate head-camera
  extrinsics. Keep optical axes visible for debugging and retain that distinction.
- The user's next SMPL-X objective is a saved reconstruction of the OptiTrack
  motion as SMPL-X parameters, not only displaying an avatar. Treat the current
  direct-retargeting viewer as a preview; do not describe it as completed
  marker-based body-shape/pose fitting.
- The user selected the legacy MoSh++ workflow first. `tests/fit_smplx.py`
  restores that workflow using reusable fitting/pipeline helpers. Use the
  `moshpp` Python 3.7 tool environment for native fitting, as explicitly
  authorized by the user. Use `mocap_data` for alignment and visualization.
  The layouts arrived in main commit `77c22c3` and
  live under `assets/avatar/smplx/marker_layout/`. Their model checksum and
  neutral topology have been verified. The first 1126 pass uses the complete
  legacy 25-marker body layout; its 14 CustomMarker tracks are explicitly
  excluded. Treat this as transferred initialization, with fresh Stage I
  calibration still required. The 39-marker draft remains unset for future
  custom-marker mapping. The user supplied `smpl-fast-derivatives` in Downloads;
  it contains original CPython 3.7 binaries. Install it in `moshpp` with
  `tests/setup_environment.py --legacy-fitting --smpl-archive PATH`.
  Do not claim a fitting run completed based only on dependency installation.
- Neon's IMU is inside the module's top bar, with local X right, Y forward,
  Z up. Use `assets/neon/imu_reference.json` and `utils.neon.imu` for the nominal
  camera-to-IMU transform; do not co-locate the two frame origins. The IMU's
  magnetic/gravity world is not the OptiTrack world. `--imu-orientation` fits
  a validated world-yaw/mount registration and samples native quaternions on
  the existing video timeline, without changing the global timestamp alignment.
  IMU mode drives rotation about the geometric nose bridge, not translation.
  Its CAD IMU origin remains nominal/approximate, not a surveyed chip location.
- Use `src/utils/paths.py` for shared repository locations. Avoid machine-specific
  absolute paths and the removed `mocap_data/` directory. `mocap_data` remains
  the Conda environment name in `environment.yml`.
- Use `tests/` for deliberately chosen runnable workflow entry points, such as
  `tests/visualize_optitrack.py`; keep their implementation in reusable helpers.
  Do not automatically create one launcher per helper.
- `tests/unit/` contains automated helper regression checks. Legacy command
  wrappers have been removed from `src/utils/`; import domain helpers directly
  and keep runnable workflow entry points in `tests/`.
- `src/mesh/` and `src/moshpp/` contain bundled third-party sources with local
  adaptations. `src/neon/` and `src/utils/` contain project-specific code.

See `src/utils/README.md` for helper APIs and `ENVIRONMENT.md` for data tooling.
Root `environment.yml` defines `mocap_data`: Python 3.10 / NumPy 1.23.5 for
viewer, video, Neon, CAD and data processing. The user explicitly authorized a
separate Conda tool environment named `moshpp`: Python 3.7 / NumPy 1.21.6 for
the original native MoSh++ fitting dependency. Setup commands are documented in
`ENVIRONMENT.md`; do not add a second environment YAML or requirements file.
`tests/setup_environment.py` builds components for the active environment;
use `--legacy-fitting --smpl-archive PATH` in `moshpp`. Fit there with
`tests/fit_smplx.py --backend moshpp`, then load the saved NPZ with `--smplx-result` in the
`mocap_data` viewer. Do not claim dependency installation completed the fit.

## Verification

For helper changes on this branch, run the relevant checks in `mocap_torch`:

```bash
python -m unittest discover -s tests/unit -v
python tests/visualize_optitrack.py --help
```

Use `--check-only` or `--validate-only` when validating available local captures
without a GUI. Report when a full recording, visualization, or fitting run
could not be checked because hardware, captures, or licensed assets were absent.
