# CUDA PyTorch/VPoser test environment and the MoSh++ baseline

Run commands from the repository root. Create and verify the environment with:

```bash
conda env create -f environment.yml
conda activate mocap_torch
python tests/setup_environment.py --torch-fitting --device cuda
python -c "import olefile, numpy, pandas, scipy, h5py, matplotlib, mujoco, cv2, PIL, pupil_labs.realtime_api; print('environment OK')"
```

Use `mocap_torch` for GPU marker fitting, collection, alignment, video processing, viewing and CAD.
The existing `mocap_data` installation remains unchanged.
**Run legacy MoSh++ fitting in the separate `moshpp` tool environment with
Python 3.7**, as described below. Root `environment.yml` defines `mocap_torch`.
It pins Python 3.10, NumPy 1.23.5 and SciPy 1.10.1
for Chumpy compatibility, with matching versions of pandas, OpenCV, PyAV and
Matplotlib. MuJoCo and the Neon API share this stack.

`tests/setup_environment.py --torch-fitting` verifies the CUDA SMPL-X and
VPoser stack without building native MoSh++ components. Add
`--vposer-dir data/priors/vposer/V02_05` to verify the downloaded trained weights.
The original setup mode still builds `psbody.mesh` and scan-to-mesh when needed. The external
`psbody.smpl` solver component is installed from the bundled archive in the
separate Python 3.7 `moshpp` environment using the command below.

Update an existing installation with:

```bash
conda env update -n mocap_torch -f environment.yml --prune
conda activate mocap_torch
python tests/setup_environment.py --torch-fitting --device cuda
```

Activation disables user-site packages and clears the inherited `PYTHONPATH`
for this environment, preventing the shell's ROS Python packages from leaking
into the project. Conda restores the previous values on deactivation. Commands
that import helpers directly can still use `PYTHONPATH=src python ...`.

The environment supports:

- inspecting and extracting the OLE streams inside a `.tak` file with `olefile`;
- parsing an OptiTrack CSV and writing CSV, pickle, NPZ, or HDF5 data;
- coordinate and quaternion conversion;
- MuJoCo loading, playback, and retargeting code;
- Neon clock-offset monitoring and offline video synchronization;
- rendering model previews and exporting PNG files;
- interactive SMPL-X marker-layout editing with Matplotlib's Tk backend;
- separate native MuJoCo and Neon windows, a Tk Player settings window with
  shared playback controls, and exact timestamp-based video cropping/reencoding
  with PyAV;
- legacy MoSh++ model/prior utilities and native geometry components;
- Neon STEP-to-STL regeneration using the included CAD libraries.

The first 1126 recording can be opened with:

```bash
conda activate mocap_torch
python tests/visualize_recording.py data/1126/aligned/recording_1
```

See the root README for preprocessing, shared playback controls, optional local
`SMPLX_NEUTRAL.npz` loading, and the provisional glasses mount. The default view
loads `assets/avatar/smplx/SMPLX_NEUTRAL.npz` automatically and retains the
Motive solved skeleton for comparison. `--smplx-model` can override the model
path; without a fitted result, the avatar is a visual retargeting preview.

Validate the Neon model and run the helper checks:

```bash
python tests/visualize_neon.py --check-only
python -m unittest discover -s tests/unit -v
```

Headless rendering requires an available OpenGL backend, for example
`MUJOCO_GL=osmesa`. CAD conversion and viewing use `mocap_torch`; native legacy
fitting uses `moshpp` and produces files that the viewer can load.

## View the 1105 CSV takes in MuJoCo

Open a CSV take by its path using the OptiTrack visualization entry point:

```bash
conda run --no-capture-output -n mocap_torch \
  python tests/visualize_optitrack.py data/1105/csv/take.csv
conda run --no-capture-output -n mocap_torch \
  python tests/visualize_optitrack.py data/1105/csv/take.csv --check-only
```

Replace `take.csv` with the imported capture's filename. The same entry point
accepts C3D files. Use `--check-only` to validate a take without opening a window.
During CSV playback, Space pauses, R restarts, keys 1 through 6 toggle object
categories, and the left/right arrow keys step one frame while paused.

## PyTorch SMPL-X/VPoser fitting

Root `environment.yml` pins PyTorch `2.7.1+cu128` and `smplx==0.1.28` with the
existing pinned Human Body Prior source. No native `psbody.smpl` solver is needed
for this backend. GPU execution was checked on the RTX 5070 Ti Laptop GPU
(compute capability 12.0), including derivatives through the real SMPL-X model
and officially downloaded VPoser v2 weights. `python -m pip check` passes.

Extract the official `V02_05.zip` into `data/priors/vposer/` and run:

```bash
conda activate mocap_torch
python tests/setup_environment.py --torch-fitting --device cuda \
  --vposer-dir data/priors/vposer/V02_05
python tests/fit_smplx.py --backend torch --device cuda --check-only
python tests/fit_smplx.py --backend torch --device cuda --mode full \
  --output data/1126/reconstruction/recording_1/torch_neutral_imu_full
```

Pretrained weights stay ignored under `data/`; do not commit them. CPU is an
explicit fallback via `--device cpu`; `--device cuda` fails clearly if GPU
execution is unavailable. `auto` reports the selected device. The result is
`smplx_fit.npz`, loaded with the viewer's existing `--smplx-result` option.
The default fitter uses neutral mean shape and the native IMU gravity baseline
for head tilt. `--fit-shape` restores shape optimization and `--no-imu` disables
the tilt constraint. No new environment packages are needed for these options.
See README for marker calibration, source-row selection and current limitations.

## Legacy MoSh++ reconstruction

**MoSh++ needs its own Conda tool environment, named `moshpp`, with Python 3.7.**
The user-supplied `smpl-fast-derivatives` archive contains CPython 3.7 native
binaries. They do not run in the Python 3.10 `mocap_torch` environment.
The original package comes from the [SOMA download portal](https://soma.is.tue.mpg.de/).
The user-supplied archive is bundled unchanged at
`assets/dependencies/smpl-fast-derivatives.tar.bz2`; its checksum and ABI are
documented in `assets/dependencies/README.md`.

Create the fitting environment; these commands do not downgrade `mocap_torch`:

```bash
conda create -y -n moshpp --override-channels -c conda-forge \
  python=3.7 numpy=1.21.6 scipy=1.7.3 'pip<24.1' 'setuptools<68' 'wheel<0.42' \
  'matplotlib-base<3.6' 'scikit-learn<1.1' loguru 'omegaconf<2.4' \
  'pandas<1.4' 'h5py<3.9' 'pillow<10' pyyaml six ezc3d 'opencv<4.9' 'trimesh<4' \
  'cxx-compiler=1.7' 'boost-cpp=1.78' 'eigen=3.4' libxcrypt make git-lfs
conda env config vars set -n moshpp \
  PYTHONNOUSERSITE=1 PYTHONPATH= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
conda activate moshpp
python -m pip install --no-build-isolation \
  Cython==0.29.36 chumpy==0.70 colour==0.1.5 pyzmq==24.0.1 \
  pyglet==1.5.27 PyOpenGL==3.1.6 torch==1.13.1+cpu \
  --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps --no-build-isolation \
  'human_body_prior @ git+https://github.com/nghorbani/human_body_prior.git@f9afbbd4dac4d58270bf156b56b6f37831e9febd' \
  'body_visualizer @ git+https://github.com/nghorbani/body_visualizer.git@5d0ac4615f32563f5dbd2f09c24aee75e3ae62ff'
python tests/setup_environment.py --legacy-fitting \
  --smpl-archive assets/dependencies/smpl-fast-derivatives.tar.bz2
python -c "import psbody.smpl.fast_derivatives.smplcpp_chumpy; print('native fitting dependency OK')"
```

The setup entry point builds `psbody.mesh` and scan-to-mesh for Python 3.7,
links the bundled MoSh++ code, and installs the original licensed archive.
The installer checks the native ABI, verifies imports, preserves existing
packages and records archive/file hashes in `psbody/smpl/installation_manifest.json`.
It does not rename incompatible binaries or replace model derivatives.
Native `.so` files for Python 3.7 and 3.10 can coexist in the source tree.
The user-supplied solver archive is versioned under `assets/dependencies/`;
generated results and additional private dependencies remain ignored under `data/`.
Import success verifies runtime compatibility. The fitting wrapper uses the
Chumpy forward graph for body-shape derivatives: the supplied native shape
Jacobian disagrees with that graph under articulation/root rotation. Native
pose derivatives are retained. Stage I retains only the configured body-shape
coefficients when facial expressions are disabled; the omitted coefficients
are fixed at zero, preserving the forward geometry. Run the finite-difference
and full-versus-reduced geometry regression checks in
`moshpp` with `python -m unittest discover -s tests/unit -p test_smplx_derivatives.py -v`.
Gradient agreement does not by itself validate a fitted participant.

Check the first 1126 take without fitting:

```bash
conda activate moshpp
python tests/fit_smplx.py --backend moshpp --check-only
```

The default input is the first 1126 C3D with the imported body layout
`assets/avatar/smplx/marker_layout/Zekun_upper_25/marker_layout.json`. All 25
labels occur in the capture; 14 CustomMarker tracks are excluded. The layouts
retain their original provenance, including the 1112 head-marker calibration;
Stage I must recalibrate the new subject. Legacy hand layouts preserve their
nonzero skin offsets, which are accepted by the fitting reader without changing
the surface editor's zero-offset policy.

Preflight exits with status 2 while required
inputs are missing and saves `preflight_report.json` under
`data/1126/reconstruction/recording_1/smoke/`.

Once preflight passes, run
`python tests/fit_smplx.py --backend moshpp --mode smoke` for the first 120 source
frames at a sampling step of 4 (30 output frames). Use `--stagei-only` to inspect
shape/marker calibration first, then run without it to resume Stage II. Use
`--mode full` for the full take. The AMASS-style NPZ retains explicit source
sample rows, C3D frame numbers and relative times. Global Neon alignment is
left unchanged; the fitted sequence must subsequently be joined to its frame
mapping. For paired playback, fit with `--mode full --sample-step 1` so every
required source frame is available. Switch to `mocap_torch` and pass the saved
Stage-II NPZ to `tests/visualize_recording.py --smplx-result PATH`.
The user-supplied layout is preserved; stage I uses a working copy.
Override `--layout PATH` to select another completed layout.

## TAK to CSV limitation

`optitrack-motive-file-converter` is a C# wrapper around OptiTrack's proprietary
NMotive library. NMotive and its native Qt dependencies are Windows binaries;
they are not Python or Conda packages and do not run natively on this Linux
host. Consequently, the actual `.tak` to CSV decoding must be performed on a
Windows machine or Windows VM with the converter and its matching NMotive
dependencies.

Run the converter on a copy because its current implementation reconstructs,
solves, and saves the input take:

```powershell
Copy-Item "take.tak" "take.conversion-copy.tak"
converter.exe "take.conversion-copy.tak" "take.csv" 0
```

Move the resulting CSV back into this repository, then use the `mocap_torch`
environment for normalization, serialization, and MuJoCo retargeting.
