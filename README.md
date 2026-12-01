# Egocentric recording with OptiTrack and Pupil Labs Neon

This project pairs OptiTrack/Motive upper-body motion with Pupil Labs Neon
front-camera video. It provides capture inspection, timestamp-based alignment,
GPU marker-to-SMPL-X fitting and synchronized playback. A unified collection and
session-export application is still being developed.

The supported fitting pipeline on `chi` uses **PyTorch SMPL-X + trained VPoser v2**
with Adam and L-BFGS. VPoser is a body-pose prior; the optimizer is implemented
in this repository. Fitting, alignment and playback share the `mocap_torch`
environment. The former MoSh++ runtime, native solver and bundled mesh libraries
have been removed. Saved parameter results remain readable without that solver.

## Setup

From the repository root:

```bash
git lfs install
git lfs pull
conda env create -f environment.yml
conda activate mocap_torch
```

Required local fitting assets:

```text
assets/avatar/smplx/SMPLX_NEUTRAL.npz
data/priors/vposer/V02_05/V02_05.yaml
data/priors/vposer/V02_05/snapshots/*.ckpt
```

SMPL-X models use Git LFS and require the appropriate upstream license.
Download pretrained VPoser v2 after login at the
[official SMPL-X download page](https://smpl-x.is.tue.mpg.de/download.php), then
extract its experiment directory to the path above or pass `--vposer-dir`.
Additional licensed weights and recordings stay in ignored `data/`.
The loader checks the architecture strictly and records model/config/checkpoint
hashes; missing weights never become a randomly initialized fitting prior.

Verify actual GPU forward/backward execution and viewer imports:

```bash
python tests/setup_environment.py --device cuda
```

The tested stack is Python 3.10, PyTorch 2.7.1+cu128 and SMPL-X 0.1.28. CUDA
requires a compatible NVIDIA driver. `--device cuda` fails explicitly if CUDA
is unavailable; `--device auto` selects CUDA when available and otherwise CPU.
See [ENVIRONMENT.md](ENVIRONMENT.md) for installation and update details.

## Align the first 1126 take

Import only the `mocap/` and `neon/` recording directories under `data/1126/`;
HHI data is unnecessary for this workflow. Preserve originals.

```bash
python tests/align_recording.py \
  --motive "data/1126/mocap/csv/Take 2026-11-26 11.50.55 AM.csv" \
  --neon data/1126/neon/1 \
  --output data/1126/aligned/recording_1
```

Reuse a complete aligned session; use a fresh directory for a new export.
Alignment crops to the global timestamp overlap and selects the nearest source
Motive row for each native Neon video frame. It retains original Frame/Time
cells, units and missing observations; it applies no IMU timing correction or
gap filling. The first take has 450 paired frames over 14.971 seconds.

The aligned session contains `front_camera_aligned.mp4`, `mocap_aligned.csv`,
`frame_alignment.csv` and `alignment.json`. The mapping CSV is authoritative.
The source rate metadata in the sampled Motive CSV retains its original meaning.
The largest selected-sample difference in the first take is 4.491 ms, which
measures sample proximity rather than clock synchronization accuracy.

Motive start time is interpreted in `Europe/Berlin`. Agreement between the
Motive computer clock and Neon timestamps remains an unverified assumption.
Neon Time Echo measures Ubuntu minus Companion time; it does not measure the
Motive Windows computer's clock offset. Do not claim sub-millisecond alignment.

## Fit raw markers on the GPU

The defaults target the first 1126 C3D and its `Zixuan_Skeleton` namespace.
Run preflight, then a short smoke fit before a full take:

```bash
python tests/fit_smplx.py --device cuda --check-only
python tests/fit_smplx.py --device cuda --mode smoke \
  --output data/1126/reconstruction/recording_1/gpu_smoke
python tests/fit_smplx.py --device cuda --mode full \
  --output data/1126/reconstruction/recording_1/gpu_full
```

Use a **fresh output directory for each fit**. Completed parameters and fitting
reports are never overwritten. Preflight checks inputs and runtime readiness;
it does not optimize or certify fit accuracy. Smoke mode selects 120 source rows;
full mode selects all available rows. `--start-frame`, `--frame-count` and
`--sample-step` select source rows explicitly; the default step is 1. Original
source frame IDs, timing and missing-observation masks are saved unchanged.

For another capture, supply `--c3d`, `--subject-prefix`, `--layout`, `--source-up`
and the matching `--imu-session`. Use `--no-imu` explicitly for a marker-only
comparison. Do not associate a new take with the default 1126 IMU session.
Run `python tests/fit_smplx.py --help` for all optimization controls.

The fitter calibrates shared surface attachments on bounded mesh triangles,
then solves overlapping temporal windows using a frozen VPoser decoder and
the official differentiable SMPL-X model. Default behavior is:

- **Neutral mean shape**: the NEUTRAL model with fixed zero shape coefficients.
  `--fit-shape` enables participant shape optimization explicitly.
- **Upper body**: unobserved leg rotations stay fixed. `--full-body-fitting`
  allows inferred leg poses but supplies no missing lower-body evidence.
- **Head placement**: crown, anatomical right scalp and the central forehead
  hairline. Forehead attachments remain on canonical X=0 in a high band at
  50–80% of the eye-to-crown span. SMPL-X has no measured hairline landmark.
- **Neon IMU baseline**: gravity constrains head pitch/roll using nominal worn
  axes. Native quaternions are sampled at original CSV times after source hash,
  frame-ID and mapping checks. No free tilt offset is learned from a biased
  fitted head, no magnetic yaw is constrained, and no IMU position is integrated.
  The worn mount remains nominal rather than a surveyed extrinsic calibration.
- **Hands**: the 25-marker body layout excludes 14 unidentified custom tracks.
  Fingers remain at their model mean. `--optimize-fingers` requires explicit
  `finger_left`/`finger_right` mappings and currently uses only a mean-pose penalty;
  finger anatomy, contact and penetration constraints remain unvalidated.

Outputs include `smplx_fit.npz`, `preflight_report.json` and `fitting_report.json`.
They record poses, shape, translation, calibrated marker attachments, source
IDs/timing, settings, hashes, marker residuals and IMU diagnostics where applicable.
This experimental fitter does not model soft-tissue dynamics. Low residuals on
fitted markers alone do not establish physical pose accuracy.

### Marker layouts

The default is `assets/avatar/smplx/marker_layout/Zixuan_upper_25/marker_layout.json`.
It transfers 22 non-head assignments from the older `Zekun_upper_25` layout and
corrects the three head seeds using the participant's verified placement.
Older layouts remain reference data; their provenance paths are historical
metadata and are not runtime dependencies.

`--init-layout --layout NEW_PATH` creates a draft without overwriting valid JSON.
Only exact label assignments from an explicit `--reference-layout PATH` are
transferred. Other vertices remain null and require anatomical identification.
There is no bundled automatic marker database. Never infer custom hand marker
identities from their numbers. The surface editor accepts zero offsets; fitting
also accepts finite calibrated marker-to-skin offsets.

### Existing validated result

The preserved result is
`data/1126/reconstruction/recording_1/torch_neutral_imu_full/smplx_fit.npz`.
It contains 1,801 frames at 120 Hz, with native source IDs 0–1800 and zero betas.
The recorded run took 84.1 seconds on an RTX 5070 Ti Laptop GPU. Mapped-marker
median/p95 residuals are 8.00/29.02 mm; maximum is 118.04 mm. Forehead median
residual remains 29.33 mm, requiring further head/marker/mount calibration.
Agreement with the fitted IMU tilt constraint is median 0.116° and p95 0.212°;
this is not an independent absolute orientation accuracy measurement.

## Playback

Load the existing result without fitting again:

```bash
python tests/visualize_recording.py data/1126/aligned/recording_1 \
  --smplx-result data/1126/reconstruction/recording_1/torch_neutral_imu_full/smplx_fit.npz
```

Playback opens separate **native MuJoCo**, **Neon video** and **Player settings**
windows sharing one clock and aligned frame index. Left-drag orbits, right-drag
pans, and the wheel zooms. Mouse camera movement works while paused or playing
and does not advance the video. Space plays/pauses, Left/Right step and Home
restarts. Closing any window closes the player.

The SMPL-X fitted skeleton is the default. Player settings controls transport,
speed, loop, skin, raw markers, skeleton and debug axes. Legs are hidden by
default as a display-only cut; `--full-body` shows the saved lower body.
`--skeleton-source motive` selects the exported Motive comparison skeleton.
Saved fitting source IDs must cover the selected aligned motion frames; missing
poses are reported rather than silently interpolated. C3D/CSV export worlds
are registered from matching marker observations with residual checks.

For a new fit followed immediately by playback:

```bash
python tests/visualize_recording.py data/1126/aligned/recording_1 \
  --fit-smplx --fit-device cuda \
  --fit-output data/1126/reconstruction/recording_1/gpu_player_fit
```

This uses the same full-rate GPU fitter, neutral mean and matching-session IMU
baseline. Add `--check-only` to run preflight alone. The standalone fitter exposes
more optimization controls. Omitting both `--fit-smplx` and `--smplx-result`
uses direct visual retargeting of the Motive skeleton rather than a saved marker fit.

The Neon CAD glasses follow a provisional geometric nose/brow mount. Factory
camera intrinsics do not calibrate camera-to-head extrinsics. **Focus head** and
**Glasses fit…** allow visual adjustment; saved JSON reloads with `--mount PATH`.
The rigid temple arms open about nominal hinges without scaling the assembly.
`--imu-orientation` separately drives glasses rotation after heading registration;
it does not enable fitting or correct timestamp alignment. Optical debug axes
are X right/red, Y down/green and Z forward/blue. The IMU is in the top bar,
with local X right, Y forward and Z up.

Validate or render without opening the player:

```bash
python tests/visualize_recording.py data/1126/aligned/recording_1 --check-only
MUJOCO_GL=egl python tests/visualize_recording.py data/1126/aligned/recording_1 \
  --smplx-result data/1126/reconstruction/recording_1/torch_neutral_imu_full/smplx_fit.npz \
  --frame 75 --render /tmp/paired-preview.png
```

## Supporting tools and repository layout

```bash
python tests/visualize_optitrack.py "data/1126/mocap/c3d/Take 2026-11-26 11.50.55 AM.c3d" --check-only
python tests/visualize_neon.py --check-only
PYTHONPATH=src python -m neon
python -m unittest discover -s tests/unit -v
```

The Neon command monitors Companion/Ubuntu clock offset; recordings are made
through Neon Companion/Monitor. See [src/neon/README.md](src/neon/README.md).
Raw `.tak` conversion requires Motive/NMotive on Windows; it is not supported
by the Linux fitting environment.

| Location | Purpose |
| --- | --- |
| `src/utils/optitrack/` | Independent ezc3d/CSV loading and capture inspection |
| `src/utils/markers/` | Marker quality analysis, explicit layouts and preview helpers |
| `src/utils/smplx/` | GPU fitting, VPoser, anatomy, saved-parameter skinning and rendering |
| `src/utils/synchronization/` | Time domains, alignment and video processing |
| `src/utils/recording/` | Paired-session scenes, native windows and shared playback |
| `src/utils/neon/`, `src/utils/avatars/` | Reference geometry, mount and avatar tooling |
| `src/neon/` | Clock-offset monitor |
| `tests/` | Workflow entry points; helper regression checks in `tests/unit/` |
| `assets/` | Licensed model assets, layouts, CAD and backgrounds |
| `data/` | Ignored recordings, private weights, aligned sessions and generated fits |

Reusable APIs are documented in [src/utils/README.md](src/utils/README.md).
[TODO.md](TODO.md) tracks calibration and accuracy work. Upstream SMPL-X,
VPoser and Neon assets retain their respective licenses; follow their usage
terms and cite their original work when publishing results. The removed solver's
source/archive remains in Git history, not in the supported installation.
