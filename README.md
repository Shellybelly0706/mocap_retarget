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
  --output data/1126/reconstruction/recording_1/gpu_smoke
```

Use a fresh output directory for each run. See [GPU fitting](docs/fitting.md)
for full-take fitting, marker layouts and the head/IMU baseline, and
[data alignment](docs/alignment.md) to prepare the paired session.

View the preserved full-take result without fitting again:

```bash
python tests/visualize_recording.py data/1126/aligned/recording_1 \
  --smplx-result data/1126/reconstruction/recording_1/torch_neutral_imu_full/smplx_fit.npz
```

Playback opens one window with side-by-side MuJoCo and Neon views plus **Player
settings**, all sharing one clock and frame index. The fitted SMPL-X skeleton is
selected and legs are hidden by default. Mouse movement controls the 3-D camera
independently of playback. See [playback and visualization](docs/playback.md) for
controls, fit-then-play and headless previews.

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
  --session data/1126/aligned/recording_1 \
  --hand-annotations data/1126/annotations/recording_1/hand_semantics.json \
  --object-surface data/1126/derived/recording_1/object_surface.npz \
  --output data/1126/cleaned/recording_1/CLEANED_semanticclose.npz
```

The semantic layer is visualization-oriented completion, not measured finger
motion. Constraints are confidence weighted, retain a source-pose penalty and
never blend fully to the PCA proposal. Object surface sampling density,
anatomy, self-contact and penetration still require inspection.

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
