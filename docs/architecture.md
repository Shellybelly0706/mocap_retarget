# Reusable egocentric pipeline helpers

[Documentation index](README.md)

Helpers pair OptiTrack upper-body motion with Neon front-camera video and
produce optional SMPL-X reconstructions. Put `src/` on the Python path for
programmatic use; workflow scripts under `tests/` do this themselves. The single
supported environment is `mocap_torch` from root `environment.yml`.

| Package | Responsibility |
| --- | --- |
| `optitrack` | Independent ezc3d/CSV IO, virtual skeletons, capture scenes/playback |
| `markers` | Conversion, NPZ validation, quality analysis, calibration frame selection and explicit layouts |
| `smplx` | PyTorch/VPoser fitting, IMU/head constraints, fitted-parameter loading, anatomy and skinning |
| `synchronization` | Motive/Neon streams, clock domains, alignment, projection and video export |
| `recording` | Aligned-session IO, scenes, unified paired views and shared transport |
| `neon` | CAD, camera calibration, nominal IMU frames, visual mounts and heading registration |
| `avatars` | glTF/VRM decoding and visual retargeting |
| `paths.py` | Repository/data/avatar/background/Neon asset locations |

## Data and layouts

- `optitrack.c3d.load_c3d(path)` returns metric `C3DMotion`, native source frame
  numbers/rate, labels and residual-based validity. Negative residuals and
  nonfinite coordinates remain missing. ezc3d is independent of fitting code.
- `optitrack.visualization.load_capture(path)` loads C3D or CSV without opening
  a window. `visualize_capture(..., check_only=True)` validates the capture.
- `markers.conversion.convert_csv`, `markers.npz.write_npz/verify_npz` and
  `markers.analysis.analyze` normalize/inspect marker data without filling gaps.
- `markers.selection.select_stage1_candidates` selects varied high-quality
  frames for marker calibration; it does not run an optimizer.
- `markers.layout.initialize_layout` creates drafts safely. Only explicit
  reference-layout exact labels transfer; unknown vertices stay null.
- `markers.layout_io.load_c3d_labels` filters explicit Motive namespaces.
  `load_smplx_mesh` reads template NPZ geometry without unpickling model objects.
  `load_layout_indices` validates fitting assignments and finite skin offsets;
  the surface editor's stricter `layout.get_indices` requires zero offsets.

Data-only helpers keep torch, MuJoCo, OpenCV and VPoser imports lazy. Do not
restore a fitting dependency merely to read captures or initialize layouts.

## GPU marker fitting

- `smplx.torch_data.prepare_observations` preserves source rows, IDs, times,
  units and missing masks while applying explicit surface correspondences.
- `smplx.vposer.VPoserPrior` strictly loads trained upstream v2 weights and
  exposes a frozen differentiable rotation-matrix decoder. It has no random
  fallback and does not implement a fitting algorithm.
- `smplx.torch_fitting.SurfaceMarkerModel` combines the official SMPL-X layer
  with bounded triangle/barycentric attachments and marker skin offsets.
  `fit_marker_sequence` uses Adam/L-BFGS with overlapping temporal windows.
  `FitSettings` holds the saved optimizer/prior/regularization controls.
- `smplx.head_constraints` keeps crown/right attachments in their annotated
  regions and forehead attachments on exact canonical X=0 within a high
  hairline band. Neck/head refinement is regularized around VPoser.
- `smplx.imu_fitting.prepare_head_imu` verifies source CSV hash/frame IDs and
  the unchanged paired mapping, then samples native quaternions on original
  source times. Gravity constrains head pitch/roll with fixed nominal axes;
  magnetic yaw and IMU position are not fitted.
- `smplx.torch_pipeline.preflight/run_torch_fit` validate inputs and save
  provenance plus viewer-compatible NPZ. Completed outputs cannot be overwritten.
- `markers.gap_filling.propose_short_gap_positions` produces confidence-aware
  short-gap candidates without changing measured tracks.
- `smplx.hand_reconstruction` preserves a first-stage body/wrist trajectory,
  repairs only detected short paired wrist/elbow rotation flips in a separate
  layer, and projects its hand pose into the leading 24 official SMPL-X/MANO PCA
  components per hand, and fits a source-anchored correction layer with soft
  anatomy/semantic/contact terms. Unchanged-label stationary-palm runs use a
  separate fingertip-target filter and exact final-PCA hold. Raw observed,
  filtered-target, gap-candidate and model-only evidence remain distinct.
- `smplx.torch_runtime.verify_torch_environment` tests actual model/prior
  gradients and shared viewer imports on the requested device.

Defaults are neutral mean shape, fixed unobserved legs and mean fingers.
`--fit-shape` explicitly enables shape fitting. Custom hand identities remain
unresolved; finger optimization requires explicit groups and currently lacks
validated anatomy/contact constraints. The pipeline is experimental and has no
soft-tissue dynamics. Marker residuals alone do not establish pose accuracy.

## Saved motion and playback

- `smplx.fitted.load_fitted_motion` selects exact source frame IDs and validates
  C3D/CSV world registration from matching markers. It loads current and older
  compatible NPZ parameters without importing the retired solver.
- `smplx.kinematics` reconstructs transforms/pose corrections and linear blend
  skinning from saved parameters. `smplx.neutral` supports direct visual
  retargeting when no marker fit is supplied; this does not optimize shape.
- `recording.session.load_session` reads the aligned CSV/video/frame mapping.
- `recording.scene.RecordingScene` assembles neutral or fitted SMPL-X with
  Neon CAD. The SMPL-X skeleton is default, with Motive as a comparison.
  Upper-body skin/leg removal is display-only and retains saved parameters.
- `recording.player.RecordingPlayer(scene).run()` opens native MuJoCo, video
  and Player settings windows sharing a clock/frame index. `recording.viewport`
  handles mouse input independently of transport. `recording.rendering`
  exports paired previews without interactive windows.
- `neon.mount` and `neon.frame_fit` supply provisional visual mounting and
  rigid temple-arm opening. They do not measure participant extrinsics.
- `neon.imu` defines the nominal camera/module transform, samples native WXYZ
  quaternions using SLERP and validates viewer heading registration.

Synchronization helpers keep source clock domains explicit.
`synchronization.clocks.make_clock_converter` interpolates anchors in integer
nanoseconds; `synchronization.alignment.fit_affine_map` models event offset/drift.
The current timestamp crop/nearest-row workflow assumes Motive/Neon clock
agreement and does not gain clock calibration from fitting or the IMU baseline.

Run regression checks with `python -m unittest discover -s tests/unit -v`.
See the root [README](../README.md) for runnable fitting, alignment and
visualization examples, and [roadmap](roadmap.md) for remaining accuracy work.
