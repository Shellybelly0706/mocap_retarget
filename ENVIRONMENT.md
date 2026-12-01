# Shared GPU fitting and playback environment

Root `environment.yml` defines the single supported `mocap_torch` environment.
It contains Python 3.10, NumPy 1.23.5, PyTorch 2.7.1+cu128, official SMPL-X,
the pinned upstream VPoser architecture, independent ezc3d IO, MuJoCo, video,
Neon and CAD tooling. Numeric versions retain the tested fitting/viewer stack.
There is no native solver build or separate Python 3.7 fitting workflow.

## Install

```bash
git lfs install
git lfs pull
conda env create -f environment.yml
conda activate mocap_torch
```

Obtain the licensed NEUTRAL SMPL-X NPZ and pretrained VPoser v2 assets as
described in [README.md](README.md#setup). The default VPoser location is
`data/priors/vposer/V02_05`; its YAML must be alongside `snapshots/*.ckpt`.
Private weights are ignored by Git. The loader selects the greatest numbered
epoch in the official archive and records its SHA-256 hash.

```bash
python tests/setup_environment.py --device cuda \
  --vposer-dir data/priors/vposer/V02_05
python -m pip check
```

Setup verifies real SMPL-X shape derivatives and trained VPoser latent gradients
on the selected device, plus viewer, video, Neon and CAD imports. It does not
compile bundled native packages or fit a recording. Missing licensed weights
are an explicit error. Data-only alignment, capture loading and clock monitoring
do not require VPoser weights.

CUDA 12.8 PyTorch wheels include their CUDA runtime; the host needs a compatible
NVIDIA driver. The tested machine uses an RTX 5070 Ti Laptop GPU (compute 12.0).
`--device cuda` never silently falls back; use `--device cpu` explicitly for
CPU operation or `--device auto` to choose according to availability. Older
CPU-only PyTorch installs do not validate the GPU pipeline.

`PYTHONNOUSERSITE=1` and an empty `PYTHONPATH` isolate this environment from
user-site packages and obsolete editable checkouts. Workflow scripts add only
the repository's `src/` directory themselves. Do not add a second environment
YAML or requirements file.

## Update an existing installation

```bash
conda env update -n mocap_torch -f environment.yml --prune
conda activate mocap_torch
python tests/setup_environment.py --device cuda
python -m pip check
```

Conda pruning does not reliably remove packages previously installed by pip.
A fresh environment created from the YAML is the clean-install reference.
The project no longer requires MoSh++, `psbody`, Chumpy, `body_visualizer`,
compiler headers or the `smpl-fast-derivatives` archive. The pinned
`human_body_prior` package remains specifically for the upstream VPoser model
architecture; fitting uses official SMPL-X, not its older BodyModel wrapper.
Saved NPZ results can be viewed without the retired solver. Historical marker
layout provenance is retained as metadata rather than imported code.

## Validate and run

```bash
python -m unittest discover -s tests/unit -v
python tests/fit_smplx.py --device cuda --check-only
python tests/visualize_recording.py data/1126/aligned/recording_1 --check-only
python tests/visualize_neon.py --check-only
```

Fitting needs source recordings and licensed assets; session checks also need
the aligned video/CSV/mapping. Regression tests exercise isolated synthetic data
and available local model assets. GPU checks and headless rendering require
access to the host GPU; normal playback requires a display with native OpenGL
and Tk. For headless rendering use `MUJOCO_GL=egl` on a supported NVIDIA host,
or an available OSMesa installation. Do not force a headless backend for normal
interactive playback.

Use `python tests/fit_smplx.py --help` and
`python tests/visualize_recording.py --help` for current options. The removed
`--backend`, `--legacy-fitting`, `--smpl-archive` and `--torch-fitting` switches
are no longer accepted; GPU verification is setup's default action.

## TAK conversion

The Linux environment reads exported CSV/C3D; it does not convert native Motive
`.tak` takes. Conversion requires a Windows Motive/NMotive installation and its
matching converter dependencies. Run a converter on a copy if it reconstructs,
solves or saves the input take, then transfer the exported CSV/C3D for processing.
