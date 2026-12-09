# Source-anchored staged hand reconstruction

[Documentation index](README.md)

This experimental workflow refines hands after a body, palm and wrist
trajectory has already been fitted.  It does not restore the retired MoSh++
runtime: a preserved historical MoSh++ result may be used as first-stage input,
but the supported first-stage fitter remains the repository's PyTorch SMPL-X
pipeline.

The method keeps the first-stage root, translation, shape and all body joints
outside a detected wrist-flip interval fixed. Before fitting fingers, it checks
each local wrist trajectory for two rotation jumps of at least 90 degrees no
more than 12 source frames apart. A repair is accepted only when the rotations
outside the interval agree within 45 degrees. Samples inside an accepted
interval are replaced by geodesic SO(3) interpolation; a paired elbow jump is
repaired with the same boundaries when present. Isolated large motions are
reported and left unchanged.

The original `pose_body` remains unchanged. The repaired trajectory is saved
as `staged_hand_pose_body` with a per-frame repair mask and full interval
provenance. Hand evidence is then transformed through these staged wrist
frames. The method projects the existing full hand axis angles into the leading 24 official
SMPL-X/MANO PCA components per hand. For a MoSh++ result produced with the same
24-component basis this reproduces the source pose to numerical precision.
Optimization starts with zero correction and changes only additive PCA
coefficients. A dedicated source-pose loss keeps those corrections small.

This retains correlated learned hand motion while adding a bounded anatomical
layer after PCA decoding. Marker prediction and the saved staged pose both use
the bounded rotations; the unconstrained PCA decode is saved separately for
auditing. Each anatomical limit is the shortest local SO(3) rotation relative
to the flat shaped-rest pose, not a correction relative to the already-curled
MANO mean. Equivalent axis-angle branches such as zero and a full turn are
still treated as the same pose. Non-thumb maximum limits are MCP `75`, PIP `60`
and DIP `45` degrees. Thumb CMC/MCP/IP limits are `70`, `50` and `35` degrees.
Thus the distal range is smaller than the intermediate range, which is smaller
than the proximal range.

Total-angle limits alone do not prevent a PIP or DIP from spending its allowed
rotation on sideways bending or axial twist. The shaped SMPL-X rest joints and
the explicitly identified palm-side marker therefore define flexion and palm
abduction axes. Non-thumb PIP/DIP rotations are projected to exact one-DoF
hinges. PIP keeps `5–60` degrees and DIP `3–45` degrees of absolute flexion, so
an underdetermined fit cannot cancel the MANO mean curl into visual
hyperextension. Non-thumb MCP joints keep only flexion (from `-15` to `75`
degrees) and abduction (within `20` degrees); their axial twist component is
removed. The same directional violations enter the soft anatomy loss before
the final projection.

Ten-degree-normalized soft barriers guide the latent PCA decode back inside the
same SO(3) bounds instead of relying only on clipping. The default anatomy
weight is `5.0`.

## Evidence classes

The output never rewrites the original `pose_hand` or measured marker arrays.
Every marker/frame is classified as:

1. `observed`: an original residual-valid OptiTrack sample;
2. `gap_candidate`: a short-gap proposal used with confidence-scaled low weight;
3. `model_only`: no spatial marker proposal; pose follows anatomy, temporal
   regularization and any reviewed semantic/contact evidence.

Temporal regularization is confidence-adaptive at two levels. The PCA term uses
whole-hand evidence, while a local SO(3) joint term assigns each explicitly
identified fingertip marker's evidence to that finger's MCP/PIP/DIP joints.
Thus a missing pinky remains strongly regularized even while other hand markers
are visible. This smooths the estimated pose rather than altering measured
marker trajectories. Overlapping optimization windows are cross-faded so that
their boundaries do not introduce a hand-pose jump.
`--finger-temporal-velocity-weight` and
`--finger-temporal-acceleration-weight` control the local joint terms.
`--missing-temporal-multiplier` controls the additional missing-evidence
smoothing (default `10.0`); `0` restores uniform temporal weighting.

When a reviewed action label remains unchanged, the staged wrist is also used
to identify stationary-palm runs. Translation and rotation must remain within
`1 mm` and `1 degree` of a fixed run anchor; comparing with a fixed anchor
prevents slow palm drift from accumulating as one stationary interval. In such
a run, visible `Thumb`/`Index`/`Middle`/`Ring`/`Pinky` marker targets are held at
their preceding wrist-local positions and the final hand-PCA pose is held
constant. `HandIn` and `ThumbRoot` are never filtered. A label change or palm
motion immediately starts a new anchor.

The original measured marker arrays remain unchanged. The filtered target,
replacement mask and stationary-transition mask are saved separately. Reported
raw-observation residuals still use the original marker samples; a second
filtered-target residual is included for optimization diagnostics.

Candidate confidence is an uncalibrated heuristic combining gap length,
available auxiliary count, pair rigidity and forward/backward agreement.
Model-only confidence is capped at 0.25 and decays with elapsed time from the
nearest real sample. Neither value is a probability or an accuracy guarantee.

Short-gap proposals adapt the semi-rigid auxiliary-marker and motion-dynamics
ideas from [Gomes, Guimarães and Silva (2021)](papers/README.md#automatic-gap-filling-applied-sciences-2021). Auxiliary pairs are selected from
measured samples by inter-marker distance variance.  A bidirectional
constant-acceleration Kalman prediction initializes a robust frame-wise
distance/dynamics optimization.  Only internally bounded gaps below the chosen
length are considered.  Generated samples are never reused as observations or
as auxiliary donors.

This is deliberately more conservative than filling every gap.  The paper's
published thresholds and accuracy were established on full-body markers, not
this hand layout.  Candidates remain estimates and require held-out validation.

Reviewed `pinch` labels add soft thumb-index and thumb-middle proximity.
Reviewed `open` labels weakly favor the hand-PCA mean while the source-anchor
term resists unnecessary changes. `grasp` adds a
fingertip-to-surface term only when exact-frame object surface samples are
available; missing object frames are not interpolated.

## Input validation

The hand layout must provide explicit `finger_left`/`finger_right` groups,
SMPL-X surface vertices and semantic identities.  The included
`Zixuan_1126_upper_hands_39` layout identifies its own status as
trajectory-inferred.  The workflow refuses it unless
`--allow-provisional-layout` is supplied explicitly.  That option permits an
experiment; it does not validate the assignments.

Check the current take without fitting:

```bash
python tests/reconstruct_hands.py \
  data/1126/2process_moshpp/body_and_hands/mocap/c3d/Zixuan_Skeleton/Take_2026-11-26_11.50.55_AM_stageii.npz \
  data/1126/5hand_refine/optimization_based/recording_1/pca_refined_hand/staged_hand_fit.npz \
  --allow-provisional-layout --check-only
```

Run the staged GPU refinement to a new path:

```bash
python tests/reconstruct_hands.py \
  data/1126/2process_moshpp/body_and_hands/mocap/c3d/Zixuan_Skeleton/Take_2026-11-26_11.50.55_AM_stageii.npz \
  data/1126/5hand_refine/optimization_based/recording_1/pca_refined_hand_new/staged_hand_fit.npz \
  --allow-provisional-layout --device cuda
```

To include reviewed semantics and exact-frame object samples:

```bash
python tests/reconstruct_hands.py BODY_RESULT.npz NEW_RESULT.npz \
  --allow-provisional-layout --device cuda \
  --session data/1126/3align_frame/recording_1 \
  --hand-annotations data/1126/4annotate_semantic_label/recording_1/hand_semantics.json \
  --object-surface data/1126/4annotate_semantic_label/recording_1/object_surface.npz
```

The object NPZ follows the same contract as semantic hand completion:
`surface_points` in metres and `coordinate_system="smplx_fit_world"`, with
exact `source_frame_numbers` for moving surfaces.

## Output interpretation

The derived NPZ copies the first-stage arrays unchanged and adds:

- `staged_hand_pose_body`: body pose used for playback/fitting, differing from
  `pose_body` only inside accepted short wrist-flip repairs;
- `staged_hand_wrist_flip_repair_mask`: repaired frame/hand samples;
- `staged_hand_pose_hand`: the final 90-value SMPL-X hand layer;
- `staged_hand_filtered_observed_local` and
  `staged_hand_filtered_observed_positions`: optimization targets after the
  stationary-palm fingertip rule;
- `staged_hand_stationary_transition_mask`: frame/hand transitions on which the
  final PCA hand pose is held constant;
- `staged_hand_stationary_tip_filter_mask`: exact measured fingertip samples
  replaced only in the optimization-target layer;
- `staged_hand_pca_decoded_pose_hand`: the unconstrained PCA decode retained
  for auditing anatomical projection;
- `staged_hand_source_pca_coefficients`: the source 24-component coordinates;
- `staged_hand_pca_correction`: optimized additive correction coordinates;
- `staged_hand_pca_coefficients`: source plus correction;
- `staged_hand_source_pose_projection`: the source reconstructed from the PCA
  basis for auditing projection loss;
- `staged_hand_flexion_axes`: shaped-rest flexion axes used by the finger
  projection;
- `staged_hand_abduction_axes`: shaped-rest palm axes used by the MCP
  two-DoF projection;
- observed masks/positions and gap candidates/confidence;
- model-predicted marker positions in world and wrist-local coordinates;
- per-sample evidence class and conservative confidence;
- wrist transforms, semantic labels and complete settings provenance.

Playback helpers select this layer while preserving `pose_hand`.  A later
semantic completion layer, if created, takes display precedence and likewise
does not replace either underlying pose.

Residuals on fitted markers are not independent hand-pose accuracy.  In
particular, `model_only` intervals are plausible constrained estimates rather
than recovered measurements.  Validate marker identity, attachment, held-out
error, temporal lag, contact and penetration before using the result beyond
experimental visualization.
