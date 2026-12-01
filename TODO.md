# TODO: skin and finger fitting

Updated: 2026-12-01. Status: open.

## Objective and current limitation

Fit participant-specific SMPL-X skin and articulated fingers while preserving
the intricate finger motion visible in the raw capture. Save fitted parameters
for playback alongside the original markers and paired Neon video.

The current imported 1126 result loses detailed finger motion: it uses only
the legacy 25-marker body layout, excludes all 14 custom markers, and disables
finger optimization. The displayed fingers therefore follow the hand-pose
initialization rather than a fit to those custom markers. Do not attribute this
loss to temporal filtering without measuring it. The viewer now applies
SMPL-X pose-dependent skin corrections; that display fix does not recover
unfitted motion.

## Validated body baseline (2026-12-01)

The first 1126 take has a fresh body-only Stage I/II fit under
`data/1126/reconstruction/recording_1/shape_gradient_corrected/`, with all
1,801 native frames at 120 Hz. Shape gradients are finite-difference checked;
Stage I uses the equivalent 16-coefficient basis. On the same observations as
the historical fit, full-take surface-marker median/p95 residuals changed from
4.73/13.89 mm to 3.35/10.89 mm. The maximum remains 58.84 mm, and wrist/hand
p95 errors reach approximately 26 mm. These residuals do not validate subject
anthropometry or reconstruct fingers. All 14 custom markers remain excluded.
The 450-frame paired viewer has been rendered and checked. Local calibration,
motion, solver-provenance, gradient and viewer reports accompany the result.

## Experimental PyTorch/VPoser branch (2026-12-01)

- [x] Created and checked out `test/pytorch-smplx-vposer`; rebuilt a separate
  `mocap_torch` environment with PyTorch 2.7.1 / CUDA 12.8 and official SMPL-X.
- [x] Downloaded official VPoser v2 weights using the user's logged-in session;
  kept the extracted archive under ignored `data/priors/vposer/V02_05`.
- [x] Implemented shared shape, bounded triangle/barycentric marker calibration,
  and overlapping GPU pose fitting with Adam followed by L-BFGS. Source gaps,
  IDs and relative times are retained; unobserved leg rotations are fixed.
- [x] Fitted all 1,801 frames of recording 1 in about 81.4 seconds on the RTX
  5070 Ti Laptop GPU. Mapped-marker median/p95 residuals are 7.83/21.78 mm,
  maximum 107.64 mm. These observed-marker residuals are higher than the CPU baseline's
  3.35/10.89 mm; it is not promoted as a quality-equivalent replacement.
- [x] Loaded all 450 authoritative paired frames and rendered the fitted result.
  The existing viewer's skin reconstruction matches the official PyTorch
  forward model in a real-model regression test.
- [ ] Investigate wrist/hand outliers, calibration robustness and held-out poses;
  measure temporal seams, jitter and lag before selecting the GPU backend.
- [ ] Complete the 14 custom hand-marker correspondences. The current real-data
  test still fits only the 25 mapped body markers. The optional finger fitting
  implementation has a mean-pose penalty; additional anatomy/contact constraints
  and real finger-motion validation remain work.

The new command is `python tests/fit_smplx.py --backend torch --device cuda` in
`mocap_torch`. Use `--backend moshpp` in `moshpp` for the CPU baseline. The
full test output is `data/1126/reconstruction/recording_1/torch_full/smplx_fit.npz`.

## Verified head placement and final GPU test

The user confirmed HeadTop on the crown, HeadSide on the anatomical right scalp,
and HeadFront at the center hairline on the sagittal plane. The inherited head
seeds were inconsistent: HeadFront was approximately 73 mm off the center plane
on the side/back, and HeadSide near the back. The derived `Zixuan_upper_25` layout
corrects those seeds without modifying the legacy layout.

The GPU fitter restricts crown/right attachments to their scalp regions, fits
forehead barycentric coordinates on the exact X=0 surface intersection, and
allows regularized neck/head refinement around VPoser. SMPL-X has no measured
hairline height; the upper forehead band is a search region, not ground truth.

The final full-take test is
`data/1126/reconstruction/recording_1/torch_head_refined_full/smplx_fit.npz`:
1,801 frames, 82.8 seconds on the laptop GPU, mapped-marker median/p95
7.07/21.95 mm and maximum 125.93 mm. HeadTop/HeadSide/HeadFront median errors are
3.44/3.73/16.02 mm. The forehead canonical lateral displacement is numerically
zero and the right marker is on negative X. This improves the constrained
forehead fit versus the 26.7 mm result without neck/head refinement, but
remaining head-triangle and wrist errors require investigation. Do not rank
physical head-pose accuracy using marker residuals alone: a misplaced virtual
marker can give low residuals with a biased head orientation.

The regression suite passes 60 tests (4 skipped for optional native/rendering
backends). Unobserved leg rotations remain exactly zero, and the 14 custom hand
markers remain excluded with fixed finger initialization. GPU environment checks
include trained VPoser and SMPL-X gradients, not only import/device enumeration.

## Neutral mean body and independent IMU tilt baseline (2026-12-01)

The user requested a less gendered appearance and selected native Neon IMU data
as the head-orientation baseline despite the uncalibrated initial position.
The SMPL-X asset was already neutral; the fitter now fixes all betas to zero
by default. `--fit-shape` explicitly re-enables participant shape fitting.

The previous head fit pointed upward (median +15.5 degrees) while IMU indicated
downward tilt (median -11.3 degrees). Forehead calibration had also dropped to
about 27 mm above the eye line. The hairline region is now the high band at
50–80% of the eye-to-crown span, with its exact sagittal midline maintained.

`utils.smplx.imu_fitting` validates source CSV hashes, frame IDs, marker-world
registration and the unchanged paired mapping, then samples native module
quaternions at original CSV Frame/Time timestamps. A gravity/up-vector loss
constrains pitch/roll using fixed nominal head/module axes; no tilt offset is
learned from the biased fitted head, no magnetic yaw is constrained, and no IMU
position is integrated. Clock agreement and worn mounting remain assumptions.

The current result is
`data/1126/reconstruction/recording_1/torch_neutral_imu_full/smplx_fit.npz`:
1,801 frames, 84.1 seconds, all shape betas exactly zero. The forehead attachment
is 59.2 mm above the eye line. Tilt disagreement with the supplied IMU baseline
is median 0.116 degrees, p95 0.212 degrees; this is agreement with the fitting
constraint, not independent absolute orientation accuracy. At the inspected
paired frame 75/source frame 301, fitted head elevation is -20.51 degrees versus
IMU -20.62 degrees. The camera's additional nominal 12-degree downward optical
angle is applied once through the documented mounting axes.

Mapped-marker median/p95 residuals are 8.00/29.02 mm, maximum 118.04 mm. Forehead
median residual remains 29.33 mm with the generic neutral head. Keep this error
visible instead of moving the attachment down or pitching the head upward to
compensate. Additional head-shape/mount/marker calibration and wrist outliers
remain open work. All 450 paired viewer frames load and the inspected preview
renders with the head looking down. 65 regression checks run with 4 optional
checks skipped and no failures. The 14 custom hand markers remain excluded.

## 1. Establish the body and finger marker layout

- [ ] Identify each custom marker's hand, finger, anatomical location and
  attachment surface from the capture/export metadata and visual inspection.
  Do not infer identities from marker numbering alone.
- [ ] Complete and validate the expanded layout, including finger/body marker
  categories and SMPL-X surface attachments. Include every usable track;
  document any exclusion, missing observations or ambiguous identity.
- [ ] Check marker availability and identity swaps during fine finger motion.
  Keep missing-marker information; do not silently fill gaps.

## 2. Fit the participant's skin and marker attachments

- [ ] Run fresh Stage I calibration for this participant using varied poses,
  including informative hand poses. Treat the transferred body layout as
  initialization rather than a completed subject calibration.
- [ ] Inspect body shape, wrist/hand proportions and marker attachment offsets.
  Evaluate observed-versus-simulated surface-marker errors, not distances from
  raw surface markers to internal skeleton joints.
- [x] Characterize the native shape-Jacobian discrepancy under articulation/root
  rotation. The wrapper now differentiates its Chumpy forward graph for shape,
  retaining native pose gradients. Real-model finite-difference checks cover
  all 16 fitted shape coefficients and root/body/hand pose parameters in
  `tests/unit/test_smplx_derivatives.py` (run in `moshpp`). Participant fit
  quality still requires separate residual and visual inspection.

## 3. Choose optimization settings that retain finger detail

- [ ] Enable finger fitting with `--optimize-fingers` after validating the
  expanded layout. Fit every native C3D frame with `--sample-step 1`.
- [ ] Compare the current 24 hand PCA components per hand with a higher-rank
  representation, up to all 45 components if supported. Check whether the
  extra freedom improves independently supported finger motion or fits noise.
- [ ] Compare staged body-then-hand refinement with joint body/hand refinement;
  check wrist continuity and whether body motion compensates for finger error.
- [ ] Compare marker weights, hand-pose prior strength and any temporal
  regularization. Establish an unsmoothed fitted baseline; measure motion
  attenuation and lag before choosing smoothing or stronger priors.
- [ ] Expose the chosen controls through reusable fitting helpers and the
  existing fitting entry point. Save all settings with each result. Higher PCA
  rank and additional refinement modes remain work to implement and validate.

## 4. Compare results and select a default

- [ ] Preserve the imported fit as a baseline and write each experiment to a
  separate derived output directory.
- [ ] Compare identical fine-motion intervals using raw markers, simulated
  markers, fitted skin/finger joints and paired Neon video.
- [ ] Report per-finger/per-marker median, p95 and maximum residuals, coverage,
  convergence and runtime. Check held-out Stage I poses where possible.
- [ ] Measure motion amplitude, timing/lag and rapid direction changes on
  observed finger tracks. Check jitter, implausible bending and penetration;
  distinguish unsupported motion from motion suppressed by optimization.
- [ ] Select and document settings based on finger-detail preservation and
  reconstruction quality, with speed as an explicit tradeoff. Sparse markers
  may leave some finger degrees of freedom unobservable.

Run legacy fitting in `moshpp`, or GPU fitting and playback in `mocap_torch`. Preserve original captures,
native timestamps/frame IDs, units, missing data and the authoritative paired
frame mapping. Optimization must not shift the motion/video alignment.
