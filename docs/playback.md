# Synchronized playback and visualization

[Documentation index](README.md)

Run commands from the repository root in `mocap_torch`.

Load the existing result without fitting again:

```bash
python tests/visualize_recording.py data/1126/3align_frame/recording_1 \
  --smplx-result data/1126/5hand_refine/optimization_based/recording_1/pca_refined_hand_absolute_hinge/staged_hand_fit.npz
```

Playback opens one window containing side-by-side **MuJoCo** and **Neon video**
views with **Player settings** below them and one shared clock. A fitted SMPL-X
result keeps its saved native motion rate (for example 120 Hz), while the Neon
panel keeps its native aligned-video rate (approximately 30 Hz). No pose or
joint coordinate is interpolated: between two Neon updates, MuJoCo displays the
saved Motive-rate result rows whose source frames fall on that same time span.
The status line reports both current indices and source frame IDs. Left-drag
over the MuJoCo panel orbits, right-drag
pans, and the wheel zooms. Mouse camera movement works while paused or playing
and does not advance the video. Space plays/pauses, Left/Right step and Home
restarts. Closing the main window closes the player.

The SMPL-X fitted skeleton is the default. Player settings controls transport,
speed, loop, skin, raw markers, skeleton and debug axes. Legs are hidden by
default as a display-only cut; `--full-body` shows the saved lower body.
`--skeleton-source motive` selects the exported Motive comparison skeleton.
Saved fitting source IDs must cover the selected aligned motion interval;
missing poses are reported rather than silently interpolated. Raw markers and
video annotations remain on the authoritative aligned-video frames. C3D/CSV
export worlds are registered from matching marker observations with residual
checks.

For a new fit followed immediately by playback:

```bash
python tests/visualize_recording.py data/1126/3align_frame/recording_1 \
  --fit-smplx --fit-device cuda \
  --fit-output data/1126/2process_smplx/recording_1/gpu_player_fit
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

## Soft semantic hand completion

After manual annotation and offline cleanup, apply bounded soft constraints:

```bash
python tests/apply_hand_semantics.py CLEANED.npz \
  --session data/1126/3align_frame/recording_1 \
  --hand-annotations data/1126/4annotate_semantic_label/recording_1/hand_semantics.json \
  --object-surface data/1126/4annotate_semantic_label/recording_1/object_surface.npz \
  --output data/1126/5hand_refine/rule_based/recording_1/CLEANED_semanticclose.npz
```

The object NPZ must contain `surface_points` in metres with
`coordinate_system="smplx_fit_world"`. A moving object also supplies exact
`source_frame_numbers`; its points have shape `(frames, samples, 3)`. A static
surface may use `(samples, 3)`. Missing frames are not interpolated. The source
NPZ, all source pose arrays, source frame IDs and marker observations remain
unchanged. The result stores a separate final hand layer, relative SO(3) delta,
labels, modification masks, blend amounts and a hash-linked report.

Pinch uses soft thumb-index and thumb-middle proximity costs. Grasp uses soft
distance from all five fingertips to the sampled object surface; if no surface
is supplied, grasp frames stay unchanged and are reported as unresolved. Both
retain a source-pose penalty and a strict blend bound below one. A 0.15-second
ease-in/ease-out remains configurable. This does not validate surface sampling
density, continuous triangle contact, anatomy, self-contact or penetration.

Results from the [source-anchored hand-PCA experiment](staged_hand_reconstruction.md)
store `staged_hand_pose_hand` without replacing the first-stage `pose_hand`.
Playback automatically selects the staged layer. If a later semantic completion
layer is also present, that final reversible display layer takes precedence.

Validate or render without opening the player:

```bash
python tests/visualize_recording.py data/1126/3align_frame/recording_1 --check-only
MUJOCO_GL=egl python tests/visualize_recording.py data/1126/3align_frame/recording_1 \
  --smplx-result data/1126/5hand_refine/optimization_based/recording_1/pca_refined_hand_absolute_hinge/staged_hand_fit.npz \
  --frame 75 --render /tmp/paired-preview.png
```

## 1210 person and tabletop interaction

The 1210 reconstruction can combine the post-processed native-rate SMPL-X
motion with the existing 90 x 60 cm table, six cups and three carrots:

```bash
python tests/visualize_1210_interaction.py
```

The same player shows the third-person MuJoCo reconstruction beside the aligned
Neon video. It preserves the saved 120 Hz SMPL-X rows and the authoritative
30 Hz video mapping. The default SMPL-X input is the optimization-based
`staged_hand_fit.npz`; playback explicitly selects `staged_hand_pose_hand`,
validates that semantic-label optimization was enabled, and overlays the
frame-aligned left/right labels on both MuJoCo and Neon views. The six
video-reviewed transfers are D to A, E to B, F to
C, followed by A to D, B to E and C to F. Each transfer uses a video-timed
vertical lift, right-hand-guided horizontal motion and vertical insertion into
the target cup. While a carrot is in a cup, its collision-settled pose and the
cup/carrot collision proxies are used. Validation scans every aligned transfer
frame for cup/table penetration.

The combined scene also adds sphere/capsule collision proxies to the fitted
SMPL-X torso, head, arms, palms and fingers (and legs in full-body mode). Human
proxies contact the table, cups and both carrot root/leaf hulls without producing
SMPL-X self-collisions. Use `--show-collisions` or the player's **Collision
proxies** checkbox to display them. Orange proxies are scene objects and cyan
proxies are SMPL-X. Playback is kinematically driven, so contacts support
distance/contact diagnostics but do not physically correct a saved pose or
trajectory that penetrates another object.

The table pose uses calibrated cup-rim PnP camera centres from aligned frames 1
and 181, registered to the fitted head-camera positions with a Z-up yaw model.
It deliberately does not use the nominal camera-to-head orientation as surveyed
extrinsics. Motive/Neon clock agreement, worn extrinsics, manual event bounds
and monocular object geometry remain explicit limitations in the generated
report under `data/1210/6scene_reconstruction/optimization_based/`.

Validate or render a synchronized frame without opening the GUI:

```bash
python tests/visualize_1210_interaction.py --check-only
MUJOCO_GL=egl python tests/visualize_1210_interaction.py \
  --show-collisions --frame 390 --render /tmp/interaction-1210.png
```
