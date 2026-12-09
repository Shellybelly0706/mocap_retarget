# GPU marker-to-SMPL-X fitting

[Documentation index](README.md)

Run commands from the repository root in `mocap_torch`.

The defaults target the first 1126 C3D and its `Zixuan_Skeleton` namespace.
Run preflight, then a short smoke fit before a full take:

```bash
python tests/fit_smplx.py --device cuda --check-only
python tests/fit_smplx.py --device cuda --mode smoke \
  --output data/1126/2process_smplx/recording_1/gpu_smoke
python tests/fit_smplx.py --device cuda --mode full \
  --output data/1126/2process_smplx/recording_1/gpu_full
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
  finger anatomy, contact and penetration constraints remain unvalidated. The
  separate [staged hand experiment](staged_hand_reconstruction.md) preserves a
  completed first-stage fit, repairs only conservatively detected short paired
  wrist/elbow flips in a separate layer, and optimizes small corrections around
  its 24-component-per-hand PCA pose. Reviewed unchanged-label stationary-palm
  runs filter fingertip target jitter in a separate layer and hold final PCA
  pose constant. It does not change this default joint fitter or validate
  provisional marker identities.

Outputs include `smplx_fit.npz`, `preflight_report.json` and `fitting_report.json`.
They record poses, shape, translation, calibrated marker attachments, source
IDs/timing, settings, hashes, marker residuals and IMU diagnostics where applicable.
This experimental fitter does not model soft-tissue dynamics. Low residuals on
fitted markers alone do not establish physical pose accuracy.

## Marker layouts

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

## Recorded validation run

New full runs default to
`data/1126/2process_smplx/recording_1/torch_full/smplx_fit.npz`; this path is
separate from the preserved historical MoSh++ output under `2process_moshpp`.
The recorded validation run contained 1,801 frames at 120 Hz, with native
source IDs 0–1800 and zero betas.
The recorded run took 84.1 seconds on an RTX 5070 Ti Laptop GPU. Mapped-marker
median/p95 residuals are 8.00/29.02 mm; maximum is 118.04 mm. Forehead median
residual remains 29.33 mm, requiring further head/marker/mount calibration.
Agreement with the fitted IMU tilt constraint is median 0.116° and p95 0.212°;
this is not an independent absolute orientation accuracy measurement.
