# Egocentric recording with OptiTrack and Pupil Labs Neon

This project pairs OptiTrack/Motive upper-body motion with Pupil Labs Neon
front-camera video. It provides capture inspection, timestamp-based alignment,
GPU marker-to-SMPL-X fitting and synchronized playback. A unified collection and
session-export application is still being developed.

The supported pipeline on `chi` uses **PyTorch SMPL-X + trained VPoser v2**, with
Adam and L-BFGS implemented in this repository. VPoser is a body-pose prior.
Fitting, alignment and playback share the `mocap_torch` environment.

## Setup

Run commands from the repository root:

```bash
git lfs install
git lfs pull
conda env create -f environment.yml
conda activate mocap_torch
python tests/setup_environment.py --device cuda
```

Setup verification requires the licensed `assets/avatar/smplx/SMPLX_NEUTRAL.npz`
and trained VPoser v2 weights under `data/priors/vposer/V02_05`. See the
[environment and assets guide](docs/environment.md) for downloads, required
directory structure, updates and CPU operation.

## Fit and view

For the first 1126 capture, with its aligned session already available:

```bash
python tests/fit_smplx.py --device cuda --check-only
python tests/fit_smplx.py --device cuda --mode smoke \
  --output data/1126/2process_smplx/recording_1/gpu_smoke
```

Use a fresh output directory for each run. See [GPU fitting](docs/fitting.md)
for full-take fitting, marker layouts and the head/IMU baseline, and
[data alignment](docs/alignment.md) to prepare the paired session.

View the preserved staged-hand result without fitting again:

```bash
python tests/visualize_recording.py data/1126/3align_frame/recording_1 \
  --smplx-result data/1126/5hand_refine/optimization_based/recording_1/pca_refined_hand_absolute_hinge/staged_hand_fit.npz
```

Playback opens one window with side-by-side MuJoCo and Neon views plus **Player
settings** on one shared clock. A saved fit keeps its native Motive-rate rows
while Neon keeps its aligned-video rate; neither stream is interpolated. The
fitted SMPL-X skeleton is selected and legs are hidden by default. Mouse movement
controls the 3-D camera independently of playback. See
[playback and visualization](docs/playback.md) for controls, fit-then-play and
headless previews.

For the 1210 post-processed hand result, add the reconstructed table, cups and
video-timed carrot transfers to the same synchronized player:

```bash
python tests/visualize_1210_interaction.py
```

This command uses the label-constrained
`data/1210/5hand_refine/optimization_based/staged_hand_fit.npz` layer and shows
the current left/right semantic labels over both synchronized views.

This derived interaction is camera-position-registered and visualization
oriented; its PnP, worn-extrinsic, clock and object-trajectory limitations are
recorded in the generated report. See the 1210 section in
[playback and visualization](docs/playback.md).

The player can also save manual `pinch`, `open`, `grasp`, `release` and
`uncertain` intervals for either hand against the authoritative aligned-frame
timeline. `--hand-annotations PATH` overrides the derived annotation location;
the saved JSON retains aligned, Neon and Motive frame bounds plus the alignment
checksum and the explicit unverified clock assumption.

To create a derived, conservatively cleaned copy of a fitted SMPL-X result
without changing its source NPZ, run:

```bash
python tests/clean_smplx.py SOURCE_STAGEII.npz OUTPUT_DIRECTORY
```

Cleanup records interpolated, prior-constrained and filtered joints in the
output. Completed finger motion is intended for stable visualization and must
not be treated as measured motion.

Reviewed hand semantics can add a bounded, reversible soft-constraint layer to
a cleaned pose. Pinch penalizes both thumb-index and thumb-middle separation.
Grasp requires exact-frame object-surface samples and penalizes fingertip-to-
surface distance; without those samples it is reported as unresolved. Source
pose arrays remain unchanged:

```bash
python tests/apply_hand_semantics.py CLEANED.npz \
  --session data/1126/3align_frame/recording_1 \
  --hand-annotations data/1126/4annotate_semantic_label/recording_1/hand_semantics.json \
  --object-surface data/1126/4annotate_semantic_label/recording_1/object_surface.npz \
  --output data/1126/5hand_refine/rule_based/recording_1/CLEANED_semanticclose.npz
```

The semantic layer is visualization-oriented completion, not measured finger
motion. Constraints are confidence weighted, retain a source-pose penalty and
never blend fully to the PCA proposal. Object surface sampling density,
anatomy, self-contact and penetration still require inspection.

An experimental staged workflow can repair conservatively detected short,
paired wrist flips in a separate layer and softly refine an existing hand pose
in the 24-component-per-hand SMPL-X/MANO PCA space. The source body and hand
arrays remain unchanged and the source hand remains the zero-correction baseline. Real
observations, low-weight short-gap candidates and model-only estimates remain
separate; see [staged hand reconstruction](docs/staged_hand_reconstruction.md).
When the reviewed action label is unchanged and the staged palm remains within
a fixed `1 mm`/`1 degree` anchor, fingertip target jitter is filtered in a
separate auditable layer and the final PCA hand pose is held constant.
Non-thumb MCP joints retain shaped-hand flexion and abduction only; PIP/DIP
joints are exact shaped-axis hinges, preventing sideways bending or axial twist.

The fitter remains experimental. Fourteen custom hand markers are still
unmapped, head/mount calibration needs improvement, and Motive/Neon clock
agreement is unverified. Defaults use neutral mean shape, fixed unobserved legs
and mean fingers. See the [roadmap and limitations](docs/roadmap.md).

## Documentation

The [documentation index](docs/README.md) contains environment, alignment,
fitting, playback, architecture and roadmap guides. [Research papers](docs/papers/README.md)
includes ARCTIC and OCDM papers with their sources and citations.

| Location | Purpose |
| --- | --- |
| `docs/` | Project guides and research references |
| `src/utils/` | Reusable loading, alignment, fitting, avatar and playback helpers |
| `src/neon/` | Companion/Ubuntu clock-offset monitor |
| `tests/` | Workflow entry points; regressions in `tests/unit/` |
| `assets/` | Licensed model assets, marker layouts, CAD and backgrounds |
| `data/` | Ignored recordings, private weights, aligned sessions and fits |

```bash
python -m unittest discover -s tests/unit -v
python tests/visualize_neon.py --check-only
PYTHONPATH=src python -m neon
```

See [architecture and APIs](docs/architecture.md) for programmatic use and the
[Neon monitor guide](src/neon/README.md) for recording-time clock monitoring.
Upstream SMPL-X, VPoser, Neon assets and research papers retain their respective
licenses and citation requirements.
