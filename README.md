# Egocentric data collection with OptiTrack and Pupil Labs

We are building an **egocentric data collection pipeline** that pairs
**upper-body tracking from OptiTrack** with **front-facing scene-camera video
from Pupil Labs Neon**. The goal is to collect and process recordings that
connect what a participant sees with how their upper body moves over time.

| Source | Data | Role in the pipeline |
| --- | --- | --- |
| OptiTrack / Motive | Upper-body marker and skeleton tracking, exported as CSV or C3D | Describe the participant's upper-body motion |
| Pupil Labs Neon | Front-facing scene/world-camera video and frame timestamps | Record the participant's egocentric view |
| Clock measurements and synchronization events | Time Echo logs, measured clock offsets, and event anchors where available | Establish the temporal relationship between motion samples and video frames |

The intended result is a paired session with motion and video on a documented
time basis, while retaining the original recordings, timestamps, frame IDs,
units, and coordinate conventions. SMPL-X fitting, MuJoCo visualization, and
avatar retargeting support motion reconstruction and quality inspection within
this larger collection pipeline.

## Collection and processing workflow

1. Record upper-body motion in Motive and scene-camera video with Pupil Labs
   Neon during the same session. Run the Neon clock-offset monitor alongside
   recording.
2. Import the Motive CSV/C3D exports, Neon video, video-frame timestamps, and
   available clock measurements under the root `data/` directory.
3. Inspect tracking coverage, marker labels, video timing, units, and coordinate
   conventions before further processing.
4. Align the motion and video timelines using clock measurements and, where
   needed, common recorded events or motion-based alignment.
5. Inspect a synchronized motion/video preview and retain the alignment method,
   measured offsets, and remaining timing uncertainty with the session.
6. Optionally fit the markers to SMPL-X and produce derived motion or avatar
   visualizations for further inspection.

## Current implementation

The repository provides reusable capture loaders, an OptiTrack visualization
entry point, a Neon clock-offset monitor, offline synchronization and paired
video-preview utilities, a shared-transport MuJoCo/video player, and optional
MoSh++ and experimental PyTorch/VPoser SMPL-X fitting tools. These are
building blocks for the collection pipeline; a unified collection and session
export workflow is still being developed.

Neon recording is performed through the Companion App / Neon Monitor and
exported afterward. The code in `src/neon/` monitors clock offsets; it does not
receive or record the scene-camera video itself.

The existing fitting profiles target the `Zekun_upper` captures in `data/1112`.
Those source C3D captures use 120 Hz and Z-up coordinates. The fitting workflow
rotates them to SMPL-X's Y-up coordinates and samples every fourth frame for
30 Hz output. These are profile-specific settings, not requirements for every
future collection session. Capture data and licensed model assets are local
and are not committed to Git.

## Repository layout

```text
.
├── assets/
│   ├── avatar/                   # avatar VRM files, textures, and derived skins
│   ├── background/               # scene backgrounds, grouped by theme
│   │   └── christmas/            # Christmas scene textures
│   └── neon/                     # Neon CAD, STL meshes, and calibrated camera
├── data/                         # imported sessions and model assets (ignored)
├── AGENTS.md                     # project purpose and agent working guidance
├── environment.yml               # CUDA fitting/data/viewer environment
├── ENVIRONMENT.md                # data tooling notes
├── src/
│   ├── utils/                    # reusable pipeline helpers
│   │   ├── optitrack/            # capture IO, skeletons, scenes, and playback
│   │   ├── markers/              # conversion, quality analysis, and layouts
│   │   ├── smplx/                # fitting, kinematics, and rendering
│   │   ├── synchronization/      # clocks, alignment, and video helpers
│   │   ├── recording/            # aligned-session scene and paired player
│   │   ├── neon/                 # CAD, camera calibration and head mounting
│   │   └── avatars/              # asset decoding, retargeting, and scenes
│   ├── neon/                     # Pupil Labs Neon clock-offset monitor
│   ├── moshpp/                   # bundled, locally adapted MoSh++ source
│   └── mesh/                     # bundled psbody.mesh source
├── tests/
└── moshpp_outputs/               # generated fitting results (ignored)
```

## Environments on the PyTorch/VPoser test branch

This branch uses **`mocap_torch`** for CUDA marker fitting and the existing
collection, alignment and three-window viewer. It was created separately;
existing `mocap_data` and `moshpp` installations remain usable.

| Conda environment | Python | Purpose |
| --- | --- | --- |
| `mocap_torch` | 3.10 | PyTorch 2.7.1 / CUDA 12.8, SMPL-X, VPoser, data tools and viewer |
| `mocap_data` | 3.10 | Existing CPU data/viewer baseline from `chi` |
| `moshpp` | 3.7 | Original native MoSh++ fitting baseline |

Root `environment.yml` defines `mocap_torch`. CUDA 12.8 supports the laptop's
RTX 50-series GPU; the wheel supplies its CUDA runtime, but needs a compatible
NVIDIA driver. Create and verify it with:

```bash
conda env create -f environment.yml
conda activate mocap_torch
python tests/setup_environment.py --torch-fitting --device cuda \
  --vposer-dir data/priors/vposer/V02_05
```

This runs real SMPL-X and pretrained VPoser derivatives on the requested device
and checks the viewer imports. It does not build the old CPU solver. If the
VPoser weights have not been downloaded yet, omit `--vposer-dir` for an explicitly
reported architecture-only check. Actual fitting always requires trained weights.
For updates, use `conda env update -n mocap_torch -f environment.yml --prune`.
The original native setup remains `python tests/setup_environment.py
--legacy-fitting --smpl-archive assets/dependencies/smpl-fast-derivatives.tar.bz2`
in `moshpp`; see `ENVIRONMENT.md`.

## GPU marker-to-SMPL-X fitting

`tests/fit_smplx.py` defaults to **`--backend torch` on this branch**. It uses
PyTorch SMPL-X, the official pretrained VPoser v2 decoder, Adam followed by
L-BFGS, optional shared shape calibration, bounded marker surface calibration, and
batched pose fitting with overlapping windows. VPoser constrains body pose;
it is not a hand prior or a complete fitting algorithm.

Download **VPoser v2.0** after login at the
[official SMPL-X downloads page](https://smpl-x.is.tue.mpg.de/download.php).
Extract `V02_05.zip` under ignored `data/priors/vposer/`. The experiment directory
must contain its YAML and `snapshots/*.ckpt`; when the official archive contains
multiple epochs, the loader selects the highest numbered epoch and records its
checksum. No model Python code from the archive is executed, and missing or
incomplete weights never fall back to random initialization.

```bash
conda activate mocap_torch
python tests/fit_smplx.py --backend torch --device cuda --check-only
python tests/fit_smplx.py --backend torch --device cuda --mode smoke
python tests/fit_smplx.py --backend torch --device cuda --mode full \
  --output data/1126/reconstruction/recording_1/torch_neutral_imu_full
python tests/visualize_recording.py data/1126/aligned/recording_1 \
  --smplx-result data/1126/reconstruction/recording_1/torch_neutral_imu_full/smplx_fit.npz
```

The default appearance is now the **neutral mean SMPL-X shape**: all betas are
fixed to zero, as requested. The model was already the neutral-gender asset;
previously fitted shape coefficients had changed its appearance. `--fit-shape`
explicitly enables subject-shape fitting again. A generic mean body is not a
participant-specific anthropometric reconstruction.

The native **Neon IMU gravity reference is the baseline for head pitch/roll**.
The default `--imu-session` is `data/1126/aligned/recording_1`. The fitter samples
native module quaternions at original Motive CSV timestamps and verifies those
against the existing authoritative pairing. It does not change timestamps or
infer translation from IMU. The fixed nominal head/module axes are used; no
constant tilt offset is fitted from the potentially biased reconstructed head.
Magnetic-world yaw is not constrained. The head's position and heading remain
marker-driven. The worn mounting rotation remains nominal, not surveyed.
Use `--no-imu` for a marker-only comparison or supply another matching
`--imu-session`; mismatched takes fail preflight. `--imu-tilt-weight` controls the
baseline's fitting weight.

The default capture is the first 1126 take and the torch layout is
`assets/avatar/smplx/marker_layout/Zixuan_upper_25/marker_layout.json`, with
**25 body markers**. It inherits the 22 non-head assignments and corrects the
three head seeds using the user's recorded placement: crown, anatomical right
scalp, and central forehead at the hairline. Forehead calibration is constrained
to the canonical sagittal plane, crown/right markers stay in their scalp regions,
and neck/head rotations can refine around VPoser with a pose penalty. SMPL-X
contains no measured hairline: its height is calibrated within an upper forehead
band, now restricted to 50–80% of the eye-to-crown height to keep the attachment
near the hairline, so anatomical and residual inspection remain necessary. The older layout
is unchanged and remains the MoSh++ default. Its **14 custom markers remain excluded** until anatomically verified
surface assignments exist. `--optimize-fingers` requires explicit `finger_left`
or `finger_right` layout groups; it never guesses identities from numbering.
Finger articulation otherwise remains at the model hand mean. Hand fitting uses
full axis-angle parameters and a basic mean-pose penalty; advanced anatomy,
contact/collision constraints and finger accuracy validation remain open work.

Unobserved leg rotations are fixed to identity by default, and the viewer hides
lower-body skin. `--full-body-fitting` allows VPoser leg rotations; that does not
make unobserved lower-body motion measured. `--full-body` on the viewer only
changes visibility. Faces remain untracked and fixed.

Torch smoke fits the first **120 source rows at native rate**; full fits all rows.
`--start-frame`, `--frame-count` and `--sample-step` select source rows explicitly.
`--temporal-weight 0` disables velocity smoothing; marker calibration rounds and
search radius are exposed with `--marker-calibration-rounds` and `--marker-radius`.
Original frame IDs, C3D-relative times, raw marker gaps, units, exclusions, model
and checkpoint hashes are saved. No motion/video clock alignment is changed.
A complete paired preview needs `--mode full --sample-step 1`.

Each output directory receives `preflight_report.json`, `fitting_report.json`,
and viewer-compatible `smplx_fit.npz` with the skeleton/skin parameters, shared
triangle/barycentric marker attachments and predicted markers. Existing fitting
runs are not overwritten. Use a fresh `--output` for each experiment.

This is an experimental replacement for the **fitting step**, not an equivalent
MoSh++ port. It lacks MoSh++ soft-tissue modeling, and low training-marker residuals
alone do not establish shape or motion accuracy. Keep the CPU fit as the baseline;
compare per-marker residuals, held-out poses and temporal behavior before selecting
a default. `TODO.md` records validation and remaining finger work.

## Required local assets

The fitting profiles expect these files relative to the repository root:

```text
data/1112/c3d/*.c3d
assets/avatar/smplx/marker_layout/*/marker_layout.json
assets/avatar/smplx/SMPLX_NEUTRAL_moshpp.pkl
assets/avatar/smplx/SMPLX_NEUTRAL.npz
assets/avatar/smplx/moshpp_support/pose_body_prior.pkl
assets/avatar/smplx/moshpp_support/pose_hand_prior.npz
```

The user supplied the licensed SMPL-X models and fitting support files through
Git LFS on `main` (commit `390216a`), imported into `assets/avatar/smplx/`.
Run `git lfs pull` after cloning to retrieve actual models rather than pointer
files. Capture data and generated results remain local under ignored `data/`.

Scripts resolve asset, capture, and output paths relative to the repository
root. Install bundled libraries from `src/mesh` and `src/moshpp`; existing
editable installations need to be reinstalled after this move.

## Synchronize motion with egocentric video

Synchronization is provided through reusable functions in
[`src/utils/synchronization/`](src/utils/synchronization/):

- `clocks` reads Time Echo anchors and converts between Neon and Ubuntu clocks.
- `motive` and `motive_motion` load exported tracking data and its timing.
- `neon_video` loads the exported scene video and frame timestamps.
- `alignment` fits temporal mappings from shared events or motion signals.
- `video_rendering` produces paired motion/video previews from prepared inputs.

Use these helpers from Python with `src/` on the import path (`PYTHONPATH=src`).
The unified collection and synchronization entry point remains to be built.
Use exported scene-camera frame timestamps when available and preserve the
original timestamps alongside derived alignment results.

Time Echo measures the offset between the Ubuntu computer and Neon Companion.
It does not measure the clock offset of the Windows computer running Motive.
Global-timestamp alignment therefore also needs a known relationship between
the Motive and Ubuntu clocks, or an explicitly documented assumption. The
current tools do not guarantee sub-millisecond synchronization.

## Optional SMPL-X processing

Reusable helpers under [`src/utils/smplx/`](src/utils/smplx/) support derived
human-body motion and quality inspection:

- `fitting.build_overrides(mode, sequence)` builds MoSh++ configuration for the
  existing `upper`, `righthand`, and `righthand-added` capture profiles.
- `reconstruction.reconstruct_vertices(...)` reconstructs meshes from fitted
  SMPL-X parameters.
- `kinematics` computes poses, joint transforms, and skinned vertices.
- `scene`, `mujoco_model`, and `playback` construct and display a MuJoCo scene.
- `rendering` draws mesh/marker previews, and `head_markers` provides diagnostics.

Legacy MoSh++ fitting requires the local licensed model assets and the
**`moshpp` Python 3.7 tool environment** described above. The default PyTorch
backend uses `mocap_torch`. Reconstruction and playback of saved
parameters use `mocap_torch`. Import these helpers directly when
building a workflow; the former fitting, rendering, and viewer CLI wrappers
have been removed.

The legacy MoSh++ fitting workflow is now available through
`tests/fit_smplx.py`, with reusable orchestration in `utils.smplx.pipeline`:

```bash
conda activate moshpp
python tests/fit_smplx.py --backend moshpp --check-only
```

The user selected this marker-based reconstruction workflow for 1126 first.
The fitting environment and imported model/priors are prepared. Main commit
`77c22c3` supplied the layouts under `assets/avatar/smplx/marker_layout/`.
Their model checksum and neutral topology have been validated. The default
1126 job reuses the complete 25-marker body layout; all 25 labels are present,
and 1,370 frames meet the 95% availability threshold. The 14 custom markers
are excluded from this first pass. Reusing the legacy layout is an
initialization; new-subject Stage I calibration is still needed. Install the
supplied `psbody.smpl` archive in `moshpp`; preflight reports missing runtime
components and does not produce fitted parameters. Once ready, use `--mode smoke` or
`--mode full`; outputs include body shape, per-frame pose/translation, source
sample rows and C3D-relative times. See
[`ENVIRONMENT.md`](ENVIRONMENT.md#legacy-mosh-reconstruction)
for setup, layout reuse and the Stage I/II workflow.

Run the full 1126 Stage I/II job in **`moshpp`**, then load the saved result in
the **`mocap_torch`** viewer. These are separate commands in separate environments:

```bash
conda activate moshpp
python tests/fit_smplx.py --backend moshpp \
  --c3d "data/1126/mocap/c3d/Take 2026-11-26 11.50.55 AM.c3d" \
  --mode full --sample-step 1 \
  --output data/1126/reconstruction/recording_1/full

conda activate mocap_torch
python tests/visualize_recording.py data/1126/aligned/recording_1 \
  --smplx-result data/1126/reconstruction/recording_1/full/mocap/c3d/Zixuan_Skeleton/Take_2026-11-26_11.50.55_AM_stageii.npz
```

The output directory contains the Stage I and Stage II solver results, an
AMASS-style SMPL-X parameter NPZ, the optimized working layout, and provenance
reports. `--sample-step 1` fits every native 120 Hz C3D frame because the
authoritative Neon mapping is not a perfectly regular every-fourth-frame
sequence. The viewer then selects the exact 450 Motive source frame IDs; it
does not interpolate missing fitted frames or modify the global-timestamp
alignment. It also estimates and validates one rigid world transform from
same-frame marker observations because this capture's C3D and Motive CSV
exports use different X/Y axis directions; that transform changes coordinates
for display only, not fitted parameters or source data. In `moshpp`, add
`--check-only` to the fitting command to write preflight diagnostics without
starting optimization. The viewer's `--fit-smplx` runs fitting in its own Python
process; use the separate commands above for the supplied Python 3.7 binary.
This legacy job fits the validated neutral model; its
shape parameters must not be applied to the female or male template.

The validated local body-only run for the first 1126 take is under
`data/1126/reconstruction/recording_1/shape_gradient_corrected/`. It contains
1,801 frames at 120 Hz and the source frame mapping. Its full-take marker
median/p95 residuals are 3.35/10.89 mm (historical fit: 4.73/13.89 mm on the
same observations). The 14 custom markers remain excluded and fingers remain
unfitted. See `TODO.md` for the remaining wrist/hand errors and local reports.
Use its `mocap/c3d/Zixuan_Skeleton/Take_2026-11-26_11.50.55_AM_stageii.npz`
with `--smplx-result` to inspect this run.

Fitted playback defaults to the avatar's own SMPL-X skeleton, visible through
its skin. The lower-body mesh and leg skeleton are hidden by default because
the current capture covers the upper body. This is a display-only cut using
the existing fit; it does not rerun fitting or rewrite saved parameters.
Use `--skeleton-source motive` for the exported Motive skeleton, or `--full-body`
to show the complete saved avatar. For the validated first take:

```bash
conda activate mocap_torch
python tests/visualize_recording.py data/1126/aligned/recording_1 \
  --smplx-result data/1126/reconstruction/recording_1/shape_gradient_corrected/mocap/c3d/Zixuan_Skeleton/Take_2026-11-26_11.50.55_AM_stageii.npz
```

Those joints lie inside the body, so the native window draws their exact
world-space hierarchy as an x-ray overlay. Player settings has separate
skeleton and avatar-skin toggles. Saved preview images use the equivalent
x-ray composite.

Fitted playback applies the model's pose-dependent surface corrections before
skinning. Raw markers lie on the skin or equipment; skeleton joints lie inside
the body, so their positions should not coincide. When the result includes its
fitting labels, orange raw markers were used by the solver and gray markers
were excluded. The supplied 1126 result uses 25 body markers and excludes all
14 custom markers; finger articulation was not optimized. Its hand pose is
therefore an initialization, not a reconstruction of the finger markers.

## Align and inspect the first 1126 recording

Use the `mocap_torch` environment on this branch. Preprocessing writes a new derived
directory and preserves the original recordings:

```bash
conda activate mocap_torch
python tests/align_recording.py \
  --motive "data/1126/mocap/csv/Take 2026-11-26 11.50.55 AM.csv" \
  --neon data/1126/neon/1 \
  --output data/1126/aligned/recording_1
python tests/visualize_recording.py data/1126/aligned/recording_1
```

The first recording's verified overlap is **450 paired frames over
14.971 seconds**. Run alignment when the output is absent; reuse a complete
existing aligned directory or choose a new directory to make another export.

Preprocessing interprets Motive's capture start in `Europe/Berlin` and adds
each CSV row's recorded `Time (Seconds)`. It intersects this timeline with the
native Neon scene-camera `.time` timestamps, cuts the video to those exact
frames, and selects the nearest OptiTrack row for each retained camera frame.
It applies **no IMU-based correction, clock offset, interpolation, or gap
filling**. Motive's exported time precision contributes to sample timing;
the first take's largest selected-sample difference is **4.491 ms**. This
does not measure clock synchronization accuracy: agreement between Motive's
computer clock and Neon's clock is assumed, not verified.

The derived directory contains:

- `front_camera_aligned.mp4`: exactly the retained camera frames, reencoded
  with their relative timestamp spacing.
- `mocap_aligned.csv`: one source motion row per video frame, retaining
  source Frame/Time cells, units, quaternions, and missing values.
- `frame_alignment.csv`: canonical aligned index and Unix nanosecond timestamp,
  both source indices/IDs, source timestamps, and signed Motive-minus-Neon
  sample differences. Use this mapping for aligned playback; the sampled Motive
  CSV retains its original capture/export rate metadata and can have gaps in IDs.
- `alignment.json`: sources and checksums, crop bounds, method, clock assumption,
  counts, units, original metadata, and sample timing statistics.

Playback opens three separate windows:

- **MuJoCo**: a native OpenGL 3-D view. Left-drag orbits, right-drag pans,
  middle-drag or the wheel zooms; Shift chooses the horizontal motion axis.
- **Neon**: the recorded front-camera video in a separate resizable window.
- **Player settings**: play/pause, timeline, previous/next, restart, speed,
  loop, camera reset/focus, glasses placement, and display toggles.

One clock and aligned frame index drive both views. Camera movement does not
seek or advance the video. Space toggles playback, Left/Right step, and Home
restarts from either view or Player settings. Closing any window closes the
whole player. Display options include the fitted SMPL-X skeleton, avatar skin,
raw markers, and camera optical axes: **X right/red, Y down/green, Z forward/blue**.
The current upper-body view hides the legs without refitting.

The player loads the imported neutral SMPL-X avatar by default, with the Motive
solved skeleton available for comparison. The model has been validated and
rendered with Neon CAD and IMU axes; no model option is required:

```bash
python tests/visualize_recording.py data/1126/aligned/recording_1
```

The default model is `assets/avatar/smplx/SMPLX_NEUTRAL.npz`; `--smplx-model`
can override its path. Without a fitted result, this view uses the neutral
template, zero shape coefficients and linear blend
skinning with solved OptiTrack upper-body/finger motion. It is not a MoSh++ fit;
legs and facial joints are untracked and retain neutral pose relative to their
parents. A pose reference 0.5 seconds into the retained recording sets the
visual rig alignment; it does not trim or shift the recorded timeline.

The glasses follow the head rigidly. With SMPL-X, their default CAD brow-bar
anchor is placed 8 mm above the midpoint of the model's eye landmarks. A ray
through the actual nasal surface sets its depth, with a 14 mm forward standoff
for the CAD bar/nose-pad geometry. This replaces the lower nose-tip offset that
placed the frame across the cheeks. **Focus head** and **Glasses fit…** let you inspect
and adjust translation/rotation; save to `neon_mount.json` and reload with
`--mount data/1126/aligned/recording_1/neon_mount.json`. This is a visual mount,
not calibrated camera-to-head or OptiTrack extrinsics. The attached XML camera
retains module `370641` factory intrinsics and its visible optical frame;
MuJoCo renders pinhole projection, while the recorded video retains lens
distortion.

The CAD's separate rigid temple arms are opened about nominal hinges to clear
the neutral head, without scaling the frame or changing its front camera/IMU
assembly. This is an approximate visual fit based on the avatar surface, not a
measured participant fit. Subject-specific head shape and camera/head extrinsics
still require fitting and calibration.

For the first 1126 take, IMU and OptiTrack head orientation disagree by about
27 degrees at aligned frame 0. The player shows the per-frame residual in IMU
mode. Turn off **IMU orientation** to inspect the rigid head attachment; changing
the visual mount does not resolve that orientation discrepancy or change timing.

To use recorded IMU orientation for the glasses:

```bash
python tests/visualize_recording.py data/1126/aligned/recording_1 --imu-orientation
```

The IMU is in the **top bar of the Neon module**. Its XML frame uses local X
right, Y forward, Z up and the manufacturer's nominal camera-to-IMU transform.
The player estimates the magnetic-world-to-OptiTrack heading difference from
paired head motion; it does not treat these worlds as identical. It samples
native quaternions at the existing video timestamps without shifting the
timeline. Recording 1 has a 0.99° median fit residual and 1.82° held-out
90th-percentile residual. Separate `imu_attachment.json`/`.csv` preserve the
method, source hashes, interpolation and residuals. The UI can toggle IMU
orientation and its sensor axes. Nose translation remains a geometric fit;
the nominal IMU origin inherits the CAD camera reference's uncertainty. See
the [Neon asset notes](assets/neon/README.md#imu-installation-and-attachment)
for transform directions, placement and validation limits.

Validate or export a preview without opening the desktop player:

```bash
python tests/visualize_recording.py data/1126/aligned/recording_1 --check-only
MUJOCO_GL=osmesa python tests/visualize_recording.py \
  data/1126/aligned/recording_1 --frame 100 --focus-head \
  --render data/1126/aligned/recording_1/head_preview.png \
  --export-scene data/1126/aligned/recording_1/scene.xml
```

## Supporting tools

The official Neon reference glasses and a MuJoCo scene are available under
[`assets/neon/`](assets/neon/README.md), including the original STEP CAD,
converted STL meshes, a visible optical frame, and factory camera intrinsics
for module `370641`:

```bash
python tests/visualize_neon.py
python tests/visualize_neon.py --camera scene
python tests/visualize_neon.py --check-only
```

The camera pose uses the CAD lens-opening reference; accurate camera-to-MoCap
alignment still requires measured extrinsics. See the asset README for units,
coordinate conventions, calibration details and previews.

Visualize an OptiTrack C3D or Motive CSV capture with the entry point in
`tests/`:

```bash
conda activate mocap_torch
python tests/visualize_optitrack.py data/1112/c3d/Zekun_upper_1.c3d
python tests/visualize_optitrack.py data/1105/csv/take.csv --check-only
```

The file extension selects the existing viewer in `src/utils/`. Use
`--speed 0.5` for half-speed playback, `--no-loop` to stop at the final frame,
or `--check-only` to validate the capture without opening a window.

Other processing is available through reusable helper packages:

- `utils.markers`: CSV-to-NPZ conversion, quality analysis, frame selection,
  marker-layout editing, and previews.
- `utils.smplx`: fitting configuration, kinematics, reconstruction, and rendering.
- `utils.synchronization`: clock conversion, motion/video alignment, and previews.
- `utils.avatars`: avatar decoding, conversion, and retargeting.

See [`src/utils/README.md`](src/utils/README.md) for the module map and Python
examples. Runnable workflow entry points belong in `tests/`; the current
OptiTrack entry point imports the helper API directly. Run regression checks
with `python -m unittest discover -s tests/unit -v` in `mocap_torch`.

## Monitor Pupil Labs Neon clock offsets

The monitor under [`src/neon/`](src/neon/) records the clock offset between
Ubuntu and the Neon Companion App for offline timestamp synchronization.
See [`src/neon/README.md`](src/neon/README.md) for setup and output details.
Run it from the repository root:

```bash
conda activate mocap_torch
PYTHONPATH=src python -m neon
```

## Licensing and citation

The bundled MoSh++ and mesh components retain their upstream licenses. MoSh++
is licensed for non-commercial scientific research; read
[`src/moshpp/LICENSE`](src/moshpp/LICENSE) before use. If this workflow contributes to
published research, cite AMASS/MoSh++ and the original MoSh work as described
in [`src/moshpp/README.md`](src/moshpp/README.md#citation).
