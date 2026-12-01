# TODO: skin and finger fitting

Updated: 2026-11-29. Status: open.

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

Run fitting in `moshpp` and playback in `mocap_data`. Preserve original captures,
native timestamps/frame IDs, units, missing data and the authoritative paired
frame mapping. Optimization must not shift the motion/video alignment.
