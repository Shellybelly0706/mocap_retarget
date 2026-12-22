# Mocap retargeting and synchronized replay

Reconstruct paired Neon and OptiTrack recordings on their original timestamps. The camera, body and hand fitting stages are shared by the general recording pipeline and the table-and-cube demo. Scene assets supply task-specific objects.

## Reconstruct and play a recording

Use the `mocap_torch` environment from the repository root. Recording IDs combine capture date and take number.

```bash
./reconstruct.sh --list
./reconstruct.sh 1210/2
./visualize.sh 1210/2 --check-fit
./visualize.sh 1210/2
```

The four paired 1210 recordings use the reviewed Wen hand layout, the measured table, and the Kalman camera trajectory. Take 2 also loads the six cups on the shared A–F crosses and the estimated motion of three carrots. Take 4 shows a landscape A4 sheet, its turn and two estimated folds. These defaults are declared in `assets/recordings.json`.

A fresh fit finds the matching C3D from the original take name in the Motive CSV. It fits the body, refines the head against the tracked glasses, recalibrates subject shape and marker attachments, then fits hands and arms when a hand layout is available. The final mesh includes an eye-alignment report. Original frame IDs, timestamps and missing-marker masks are preserved.

- Use `--c3d PATH` for a different input location, `--hand-layout PATH` to select a marker map, or `--no-hands` for a body and head fit alone.
- `--body-mesh PATH` reuses an existing fit on the exact same timeline. `--camera-only` skips fitting. A take without a matching C3D also exports a camera-only replay and prints the reason.
- Use `--scene-asset PATH` to supply a scene descriptor. `--background table` selects the measured table by itself and `--background none` selects the recording world frame.

Reconstruction writes a fresh result under `data/<capture>/reconstruction/`. `--output` chooses a fresh destination; `--no-render` skips comparison-movie export. Playback automatically selects the latest completed result for the chosen recording and camera mode. `--result` selects a particular result, and `--frame` selects the starting frame. After editing a recording scene asset, `./visualize.sh 1210/2 --refresh-scene` rebuilds its saved comparison movie and metadata. General results and historical demo results use the same `visualize.sh` command, with the player selected from the result metadata.

The general player shows the MuJoCo observer, original Neon video and reconstructed camera view on one source-frame timeline. It supports playback, seeking, mocap/IMU/Kalman camera selection, fitted body/hand skeletons, raw marker masks and fingertip standoff review. Unmodeled props remain visible in the source video.

**Eye focus** toggles a red ring in the original Neon feed and the reconstructed first-person camera view. Both use the same measured gaze sample on the native scene-camera image. The player hides the ring during blinks, unworn intervals, missing samples and off-image gaze. The ring indicates a viewing direction. It does not measure focus distance or identify a 3-D object. New exports and `--refresh-scene` save the aligned samples in `scene/gaze.npz` and include the ring in the comparison movie.

Record the full player window, including controls and tracking status, with the original frame timing. On Linux this uses a private X display via Xvfb or Xephyr and requires `xauth`. Xephyr requires a running desktop.

```bash
MUJOCO_GL=egl ./visualize.sh 1210/2 --record-player docs/videos/1210-2-cup-carrot.mp4
```

## Verify a fitted recording

`./visualize.sh 1210/2 --check-fit` reads the saved result and checks the shared shape, attachment and hand-fitting settings against the take 3 profile. It also checks the mesh timeline, expected 10 mm fingertip standoff and glasses supervision. The report gives the median and 95th percentile of the measured marker residuals in millimetres for each hand. These measure agreement with observed markers. Grip and contact remain estimates. Registered 1210 takes also save the Kalman camera trajectory by default.

## Explicit table-and-cube demo

The fixed-table, four-cube workflow is isolated in `src/pipeline/demos/table_cubes.py`. It runs only when requested:

```bash
./reconstruct.sh 1210/3 --pipeline table-cubes-demo --kalman-fusion
./visualize.sh 1210/3 --camera-pose kalman
```

Take `1210/3` has the recorded FE/CB starting layout. Other demo takes require a verified `--target-layout`. The default recording pipeline never runs AprilTag cube initialization, fixed cube occupancy, object tracking, or table-corner accuracy scoring. See [Mounted Neon demo workflow](docs/mounted_neon.md) and [Camera projection audit](docs/camera_view_audit.md).

## Source and assets

| Location | Responsibility |
| --- | --- |
| `src/preprocessing/recording.py` | Original timestamp alignment inputs, marker geometry validation and native IMU sampling |
| `src/reconstruction/camera` | Mounted camera/glasses trajectories and optional Kalman attitude fusion |
| `src/reconstruction/smplx` | Body and hand fitting on authoritative aligned rows |
| `src/postprocessing/player/recording.py` | General synchronized recording replay |
| `src/pipeline/recording.py` | General pipeline integration |
| `src/pipeline/demos/table_cubes.py` | Explicit table-and-cube demo integration |
| `assets/avatar` | Humanoid models and marker layouts |
| `assets/objects` | Reusable props, including Zekun's estimated carrot and cup models |
| `assets/tools/apriltags` | Shared tag textures, MuJoCo materials, physical dimensions and provenance |
| `assets/scenes` | `test_scene`, `cup_carrot`, `paper_folding` and `bag_packing` |

The cup and carrot assets retain Zekun’s source commit and estimated dimensions. All four recording scenes use the measured 85 cm table registration.

## Dependencies and checks

Install `environment.yml`, provide the licensed neutral SMPL-X model and VPoser at `data/priors/vposer/V02_05`, and use CUDA when available. The cube demo additionally requires AprilTag 3 with `tagStandard52h13` at `data/dependencies/apriltag/libapriltag.so` or on the library path.

```bash
MUJOCO_GL=egl python -m unittest discover -s tests/unit -v
```

Camera coverage, marker-fit residuals and independent projection accuracy are separate quantities. General recording exports report coverage without claiming independent optical validation. Original recordings and timestamps are never rewritten.
