# Synchronized playback and visualization

[Documentation index](README.md)

Run commands from the repository root in `mocap_torch`.

Load the existing result without fitting again:

```bash
python tests/visualize_recording.py data/1126/aligned/recording_1 \
  --smplx-result data/1126/reconstruction/recording_1/torch_neutral_imu_full/smplx_fit.npz
```

Playback opens one window containing side-by-side **MuJoCo** and **Neon video**
views with **Player settings** below them, sharing one clock and aligned frame
index. Left-drag over the MuJoCo panel orbits, right-drag
pans, and the wheel zooms. Mouse camera movement works while paused or playing
and does not advance the video. Space plays/pauses, Left/Right step and Home
restarts. Closing the main window closes the player.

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

## Semantic hand completion

After manual hand annotation and offline cleanup, a separate derived result can
force visibly open fingers toward an SMPL-X PCA-constrained pose during labeled
`pinch` and `grasp` frames:

```bash
python tests/apply_hand_semantics.py CLEANED.npz \
  --session data/1126/aligned/recording_1 \
  --hand-annotations data/1126/annotations/recording_1/hand_semantics.json \
  --output data/1126/cleaned/recording_1/CLEANED_semanticclose.npz
```

The source NPZ, source frame IDs and marker observations remain unchanged. The
new result stores its semantic labels, modification mask, blend amounts and a
hash-linked report. Pinch/grasp completion uses a 0.15-second smooth ease-in and
ease-out by default; use `--transition-seconds` to tune it or `0` to disable it.
Transition frames can extend just outside the labeled interval and are recorded
separately in the report. This is display completion rather than measured motion:
it does not validate object contact, self-contact, anatomy or penetration.

Validate or render without opening the player:

```bash
python tests/visualize_recording.py data/1126/aligned/recording_1 --check-only
MUJOCO_GL=egl python tests/visualize_recording.py data/1126/aligned/recording_1 \
  --smplx-result data/1126/reconstruction/recording_1/torch_neutral_imu_full/smplx_fit.npz \
  --frame 75 --render /tmp/paired-preview.png
```
