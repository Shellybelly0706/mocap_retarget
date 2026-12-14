# Mounted Neon reconstruction

The `chi_testing` branch processes paired Neon and OptiTrack captures of the fixed table and four tagged cubes. The player displays the real Neon video, the simulated camera, and the MuJoCo observer. A supplied fitted body or a new SMPL-X fit can accompany the scene.

## Run a recording

Use the `mocap_torch` environment and run the two commands from the repository root. A recording ID combines the capture directory and take number, such as `1210/3`.

```bash
conda activate mocap_torch
./reconstruct.sh --list
./reconstruct.sh 1210/3 --kalman-fusion
./visualize.sh 1210/3 --camera-pose kalman
```

Reconstruction writes a fresh timestamped folder under `data/1210/reconstruction/`. `--output` selects an explicit destination. The viewer selects the newest completed result for the recording and camera mode. Use `--result` to open a specific scene or `--frame` to choose a starting frame. `--no-render` skips the comparison movie. Take `1210/3` uses its recorded FE/CB cube layout by default. Supply `--target-layout` with a verified starting layout for other takes.

Use `--body-mesh` to include an aligned SMPL-X cache, or `--c3d` to fit a body from the matching capture. Adding `--hand-layout` to a C3D run fits hands with an explicit marker map. `--device` controls the fitting device. The individual alignment and fitting commands in [Mounted Neon workflow](docs/mounted_neon.md) support stage-specific runs and advanced fit settings.

## Source layout

| Stage | Responsibility |
| --- | --- |
| `src/preprocessing` | Align Motive and Neon on source timestamps, check glasses-marker geometry, sample the native IMU, and prepare AprilTag, RGB, and table-outline observations. |
| `src/reconstruction` | Recover glasses and camera motion, run the optional Kalman attitude filter, reconstruct cubes, and fit SMPL-X body and hand poses. |
| `src/postprocessing` | Measure projection error, export scene data and comparison movies, and display the synchronized player and skeleton overlays. |

`src/pipeline` connects the stages and resolves recording IDs. `src/common` contains shared geometry, calibration, paths, and file utilities.

## Interpretation

`mocap mount` displays the geometry-checked glasses poses and labelled head-marker estimates during gaps. `Kalman fusion` uses that trajectory as the orientation measurement and the Neon gyro for prediction. The player can switch between both on the same recorded frame. Cube tracks use the mounted trajectory, AprilTag and RGB evidence, and the declared starting layout. The recording lens model is applied to the simulated camera. Enable **Fingertip standoff** to see green guides from the fitted skin attachments to the modeled marker centers in the observer.

The table stays in its recorded world frame. See [camera view and projection](docs/camera_view_audit.md) for lens checks and remaining alignment error. Local results and comparisons are indexed in [reports](report/README.md).

## Dependencies and verification

Install `environment.yml` and provide AprilTag 3 with `tagStandard52h13` at `data/dependencies/apriltag/libapriltag.so` or on the library path. SMPL-X fitting uses the licensed neutral model and `data/priors/vposer/V02_05`. See [Mounted Neon workflow](docs/mounted_neon.md) for the transfer inputs.

```bash
MUJOCO_GL=egl python -m unittest discover -s tests/unit -v
```

Saved historical scene files can still be opened with the direct player entrypoint when their recording and assets are available.

```bash
MUJOCO_GL=glfw python tests/visualize_test_scene.py --result /path/to/scene
```
