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

The four paired 1210 recordings use the reviewed Wen hand layout and the measured table. New reconstructions use `vision_calibration` by default. Both players and video exports use only the vision-calibrated glasses and camera. See [the design notes](tricks.md) for the assumptions and failure cases. Take 2 also loads the six cups on the shared A–F crosses and the estimated motion of three carrots. Take 4 shows a landscape A4 sheet, its turn and two estimated folds. These defaults are declared in `assets/recordings.json`.

A fresh fit finds the matching C3D from the original take name in the Motive CSV. It estimates one fixed head-to-glasses transform from reviewed glove pixels and the corresponding observed 3-D markers in the head frame. After the initial body fit, the same calibrated glasses trajectory guides both head refinement and the subsequent subject shape and marker attachment fit. Staged hands and arm refinement use the resulting body when a hand layout is available. The final mesh includes an eye-alignment report. Original frame IDs, timestamps and missing-marker masks are preserved.

- Use `--c3d PATH` for a different input location, `--hand-layout PATH` to select a marker map, or `--no-hands` for a body and head fit alone.
- `--body-mesh PATH` reuses an existing fit on the exact same timeline. A calibrated mesh must match the recomputed glasses trajectory. `--camera-only` skips fitting. A take without a matching C3D also exports a camera-only replay and prints the reason.
- Use `--scene-asset PATH` to supply a scene descriptor. `--background table` selects the measured table by itself and `--background none` selects the recording world frame.

For an interrupted run with a completed initial body, use the same command with `--resume-fit --output DIR`. First move any incomplete stage directory aside and keep the top-level `INCOMPLETE` marker. The loader requires matching inputs, model and timeline, checks the calibrated target for each saved refinement, and refuses an existing scene. It never uses partial checkpoints as completed fits.

Reconstruction writes a fresh result under `data/<capture>/reconstruction/`. `--output` chooses a fresh destination; `--no-render` skips comparison-movie export. Playback automatically selects the latest completed result with a calibrated camera for the chosen recording. `--result` selects a particular result, and `--frame` selects the starting frame. After editing a recording scene asset, `./visualize.sh 1210/2 --refresh-scene` rebuilds its saved comparison movie and metadata. General and cube demo results use the same `visualize.sh` command, with the player selected from the result metadata.

The general player shows the MuJoCo observer, original Neon video and reconstructed camera view on one source-frame timeline. It supports playback, seeking, real/sim overlay, fitted body/hand skeletons and raw markers. Unmodeled props remain visible in the source video.

**Eye focus** toggles a red ring in the original Neon feed and the reconstructed first-person camera view. Both use the same measured gaze sample on the native scene-camera image. The player hides the ring during blinks, unworn intervals, missing samples and off-image gaze. The ring indicates a viewing direction. It does not measure focus distance or identify a 3-D object. New exports and `--refresh-scene` save the aligned samples in `scene/gaze.npz` and include the ring in the comparison movie.

Record the full player window, including controls and tracking status, with the original frame timing. On Linux this uses a private X display via Xvfb or Xephyr and requires `xauth`. Xephyr requires a running desktop.

```bash
MUJOCO_GL=egl ./visualize.sh 1210/2 --record-player docs/videos/1210-2-cup-carrot.mp4
```

## Vision calibration

`vision_calibration` is the default in general, camera-only and cube reconstructions. Preprocessing uses reviewed 2-D glove points and simultaneous raw OptiTrack glove and head markers. It solves one fixed head-to-glasses transform per take. Reconstruction applies the transform to HeadTop, HeadFront and HeadSide on every valid frame. It needs no glasses markers, IMU, table or AprilTag to place the camera. Manufacturer intrinsics, distortion and CAD geometry stay fixed. Table and cube observations belong to the separate cube demo.

```bash
./reconstruct.sh 1210/5 --vision-calibration
./visualize.sh 1210/5 --camera-pose vision_calibration
```

The first command runs preprocessing independently. Full reconstruction runs it automatically. Supply reviewed pixels in `data/<capture>/vision_observations/<take>.json` or pass `--vision-observations FILE`. Existing 1210 files in `wear_observations` are discovered if the new path is absent. Missing or invalid observations stop the run. There is no automatic video-to-marker matching or silent fallback to glasses tracking.

The observation JSON contains the Neon `recording_id`, source video `video_sha256` and a `frames` list. Each item supplies a zero-based native `source_frame`, a `split` of `fit` or `check`, and `points` mapping full raw marker names to native distorted `[x, y]` pixels. Use clear, widely separated markers on several views throughout the take. At least 12 fit points over two frames and six check points on separate frames are required. The local 1210 examples use visually reviewed, projection-assisted glove correspondences. Check frames are held out of the glasses fit. Inspect the per-frame errors as a pooled median can hide drift.

The standalone command saves `vision_calibration.json` and `vision_calibration.npz` under `data/<capture>/vision_calibration/<take>/<timestamp>/`. Pass `--vision-profile DIR` to inspect a compatible standalone result. Full reconstruction writes the transform to `vision_calibration.json` in the run directory and embeds the calibration report and trajectories in the scene. The player rejects a profile that changes the fitted glasses. Refit all dependent stages after a calibration change.

Missing or degenerate head triangles leave the camera unavailable. A head edge changing by over 4 mm relative to the median of valid head samples lowers its fitting weight to 0.25. Missing samples have zero weight. No time offset is estimated.

### Real2Sim alignment on 1210/3

Per-recording `vision_calibration` reduced the median table-corner projection error by **85%**, from **42.76 px** with Kalman fusion to **6.41 px**. It improved alignment on 291 of the 294 frames where both methods could be scored. The table was excluded from the calibration fit.

For each scored frame, we averaged the four distances between the recorded and projected table corners in the 640 × 480 rectified image. The 95th percentile fell from 114.15 px to 49.72 px, so some frames still show large mismatches. This comparison covers 294 of 774 frames in one recording and measures camera alignment only. See [the calibration notes](tricks.md) for the fitting and check frames.

### Offline diagnostics

IMU and Kalman estimates remain available for numerical analysis when the input streams support them. The simulator always uses the same calibrated trajectory as the head fit. Older archives cannot re-enable a camera selector. Reconstruct results lacking vision calibration. An explicit standalone profile must match the saved glasses, camera and masks.

## Verify a fitted recording

`./visualize.sh 1210/2 --check-fit` reads the saved result and checks the shared shape, attachment and hand-fitting settings against the take 3 profile. It also checks the mesh timeline, expected 10 mm fingertip standoff and glasses supervision. For calibrated fits, it verifies that both refinements, the final fit and the scene use the same glasses trajectory and that the camera uses the nominal CAD transform. The report gives the median and 95th percentile of the measured marker residuals in millimetres for each hand. These measure agreement with observed markers. Grip and contact remain estimates. Registered 1210 takes also request the Kalman comparison by default.

## Explicit table-and-cube demo

The fixed-table, four-cube workflow is isolated in `src/pipeline/demos/table_cubes.py`. It runs only when requested:

```bash
./reconstruct.sh 1210/3 --pipeline table-cubes-demo
./visualize.sh 1210/3 --check-fit
./visualize.sh 1210/3 --camera-pose vision_calibration
```

The cube tracker uses the fixed vision-calibrated trajectory. The top-level demo table metric and `vision_calibration.heldout_table_corner_error_px` refer to the default camera. The mount, IMU and Kalman diagnostics remain separate.

Take `1210/3` has the recorded FE/CB starting layout. Other demo takes require a verified `--target-layout`. The default recording pipeline never runs AprilTag cube initialization, fixed cube occupancy, object tracking, or table-corner accuracy scoring. See [Mounted Neon demo workflow](docs/mounted_neon.md) and [Camera projection audit](docs/camera_view_audit.md).

## Source and assets

| Location | Responsibility |
| --- | --- |
| `src/preprocessing/recording.py` | Original timestamp alignment inputs, marker geometry validation and native IMU sampling |
| `src/preprocessing/vision_calibration.py` | Fixed head-local camera registration from reviewed 2-D and 3-D observations |
| `src/reconstruction/camera` | Head-driven glasses, optional native IMU and Kalman comparisons |
| `src/reconstruction/smplx` | Body and hand fitting on authoritative aligned rows |
| `src/postprocessing/player/recording.py` | General synchronized recording replay |
| [`src/retargeting`](src/retargeting/) | Planned offline motion retargeting. `sources` reads fitted poses, `mappings` defines robot goals and `solvers` generates joint trajectories. |
| [`src/deployment`](src/deployment/) | Planned hardware execution. `drivers` isolates device APIs, `safety` checks commands and state, and `runtime` runs the control loop. |
| `src/pipeline/recording.py` | General pipeline integration |
| `src/pipeline/demos/table_cubes.py` | Explicit table-and-cube demo integration |
| `assets/avatar` | Humanoid models and marker layouts |
| `assets/objects` | Reusable props, including Zekun's estimated carrot and cup models |
| `assets/tools/apriltags` | Shared tag textures, MuJoCo materials, physical dimensions and provenance |
| [`assets/scenes/robokitchen_leaphand`](assets/scenes/robokitchen_leaphand/) | Open kitchen with two Kinova arms and left and right LEAP Hands |
| `assets/scenes/trial_scenes` | `cube_placing`, `cup_carrot`, `paper_folding` and `bag_packing` |

The cup and carrot assets retain Zekun’s source commit and estimated dimensions. All four recording scenes use the measured 85 cm table registration.

Both packages are scaffolds. Reconstruction and replay run independently of them. Retargeting will use fitted hand poses as action priors and preserve their source timing and validity masks. The handoff to deployment should identify the robot, joint order, units and timing so the controller can check targets against live state before sending commands.

## Dependencies and checks

Install `environment.yml`, provide the licensed neutral SMPL-X model and VPoser at `data/priors/vposer/V02_05`, and use CUDA when available. The cube demo additionally requires AprilTag 3 with `tagStandard52h13` at `data/dependencies/apriltag/libapriltag.so` or on the library path.

```bash
MUJOCO_GL=egl python -m unittest discover -s tests/unit -v
```

Camera coverage, marker-fit residuals and independent projection accuracy are separate quantities. General recording exports report coverage without claiming independent optical validation. Original recordings and timestamps are never rewritten.
