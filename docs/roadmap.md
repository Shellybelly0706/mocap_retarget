# Open collection, fitting and calibration work

[Documentation index](README.md)

The supported `chi` workflow uses GPU PyTorch SMPL-X with trained VPoser v2,
Adam/L-BFGS and shared marker attachments. The retired CPU solver is removed.
Alignment, fitting and native playback share `mocap_torch`.

## Current evidence

The first 1126 recording has 1,801 C3D frames at 120 Hz and 450 paired Neon
frames over 14.971 seconds. New neutral-mean/IMU full fits default to
`data/1126/2process_smplx/recording_1/torch_full/smplx_fit.npz`, separately
from historical `2process_moshpp` output. The recorded GPU run took 84.1
seconds. Mapped-marker median/p95 residuals are
8.00/29.02 mm, maximum 118.04 mm. Forehead median residual is 29.33 mm.
IMU tilt agreement is median 0.116°/p95 0.212° against a constraint used in
fitting, not independently measured absolute accuracy.

The forehead is constrained to canonical X=0, 50–80% of the eye-to-crown span;
its current attachment is 59.2 mm above the eye line. Default shape coefficients
are zero, leg rotations fixed and fingers at their model mean. Fourteen custom
hand tracks remain excluded pending identification. Existing captures, fits and
historical comparison results are preserved; their low residuals alone do not
establish correct anatomical correspondence or pose.

## Marker identities and hands

- [ ] Identify custom markers by hand, finger and anatomical attachment using
  capture metadata and visual inspection; never guess from numbering.
- [ ] Validate an expanded layout with explicit finger groups and every usable
  track. Document ambiguities, exclusions, gaps and possible identity swaps.
- [ ] Evaluate full 45-axis-angle-per-hand optimization with anatomical limits,
  contact/penetration constraints and a suitable hand prior. VPoser only models
  body pose; the current optional finger path uses a basic mean-pose penalty.
- [ ] Compare joint body/hand fitting against staged refinement, checking wrist
  continuity and compensation by body motion.
- [ ] Validate the experimental source-anchored hand-PCA workflow with verified
  marker identities, deliberately held-out visible samples and natural gaps;
  calibrate gap confidence before interpreting model-only intervals.

## Head, body shape and attachments

- [ ] Measure participant head geometry, hairline/marker height and Neon worn
  extrinsics. The nominal IMU mount is not a surveyed head/module calibration.
- [ ] Validate the staged short paired wrist/elbow flip detector on additional
  takes; isolated or long wrist outliers remain untouched. Continue investigating
  forehead residuals while keeping verified head attachment regions and
  independent gravity tilt intact.
- [ ] Compare neutral mean against explicit `--fit-shape` using varied poses
  and held-out observations; validate proportions and marker offsets separately.
- [ ] Check attachment calibration robustness, marker weights, occlusions,
  convergence and sensitivity to initialization. No soft-tissue model exists.

## Temporal and accuracy validation

- [ ] Compare identical fine-motion intervals using raw/simulated surface
  markers, skin, fitted joints and paired video. Raw markers lie on the surface;
  distance to an internal joint is not a fitting residual.
- [ ] Report per-marker/per-finger residual median/p95/max, coverage, held-out
  error, runtime and convergence. Sparse markers leave some motion unobservable.
- [ ] Compare `--temporal-weight 0` with the default and stronger regularization;
  measure jitter, amplitude loss, timing lag and rapid direction changes.
- [ ] Inspect overlapping-window transitions and missing-marker intervals;
  preserve native frame IDs/timestamps and authoritative video pairing.

## Collection and synchronization

- [ ] Build a unified collection/session-export workflow around the implemented
  inspection, alignment and playback helpers.
- [ ] Measure Motive-versus-Neon clock offset/drift with independent evidence.
  Time Echo only observes Ubuntu-versus-Companion time. Current clock agreement
  remains assumed; sample timing differences are not synchronization accuracy.
- [ ] Calibrate head-camera/OptiTrack extrinsics independently of factory camera
  intrinsics and visual CAD mounting. Preserve source recordings and mapping.
