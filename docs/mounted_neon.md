# Neon table-and-cube demo workflow

The paired December 10 data uses the layout below. Motive CSV files `2.csv` through `5.csv` correspond to Neon directories `2` through `5`. The renaming manifest in the CSV directory records the original exported filenames. The C3D for Neon 3 is the matching Motive `_001` take. `frame_alignment.csv` contains the authoritative C3D/Motive source rows and Neon source frames.

```text
data/1210/
  Neon/3/
  mocap/csv/3.csv
  mocap/c3d/
  reconstruction/
```

The default root pipeline is general camera/body/hand reconstruction. Select this demo explicitly; its cube layout and occupancy do not apply to other tasks.

```bash
./reconstruct.sh 1210/3 --pipeline table-cubes-demo
./visualize.sh 1210/3 --camera-pose vision_calibration
```

Include the reviewed glove correspondences, native Neon recording, paired CSV and C3D, and calibrated scene assets when transferring a take. Install `environment.yml`. Linux also uses `data/dependencies/apriltag/libapriltag.so` with `tagStandard52h13`. Body fitting needs the licensed `assets/avatar/smplx/SMPLX_NEUTRAL.npz` and VPoser at `data/priors/vposer/V02_05/`, including its config and checkpoint. The reviewed hand layout is `assets/avatar/smplx/marker_layout/Wen_1210_hand_review/marker_layout.json`.

## Preprocessing

Pair the original Neon and Motive timestamps. For each take, save reviewed glove observations as `data/<capture>/vision_observations/<take>.json` or pass `--vision-observations FILE`. Existing `wear_observations` files are also accepted. Use the Neon `recording_id`, the source video’s `video_sha256` and a `frames` list. Each entry has a zero-based `source_frame`, a `split` of `fit` or `check`, and `points` mapping full raw glove marker names to native distorted `[x, y]` pixels. Use at least 12 fit points across two or more frames and six check points on separate frames.

Run `./reconstruct.sh 1210/3 --vision-calibration` for calibration alone. Full reconstruction runs it automatically. The cube demo also detects AprilTags, RGB tracks and table outlines. These observations stay out of the calibration fit.

To write or reuse alignment independently, use `tests/align_recording.py` and `tests/reconstruct_mounted_neon.py`. The second command accepts `--recording`, `--session`, `--target-layout`, and `--output`. It also accepts `--kalman-fusion`, `--body-mesh`, and `--no-render`.

## Reconstruction

The `vision_calibration` camera follows the head using the fixed transform for this take. Missing or invalid head markers leave the pose unavailable. If recorded, mount markers and IMU samples support offline comparisons only, including Kalman fusion.

The target file defines the table’s 15 cm FE/CB starting positions. Cube tag IDs establish the initial assignment. Later motion is derived from image evidence. Cube side lengths are 5, 5, 7 and 7 cm. The printed patterns are 5 cm, with a 3 cm detector boundary.

For registered 1210 takes the CLI finds the matching C3D and selects the reviewed hand marker map. `--c3d` and `--hand-layout` override those inputs. The general and demo paths share the verified 1210/3 fitting sequence, including glasses-guided shape and attachment calibration. The fitter uses a measured 10 mm skin-to-marker offset. Body and hands have estimated joint and skin poses, with direct measured markers and short-gap proposals represented separately. The arm and hand models follow the same aligned frames. For independent fitting, including warm starts or glasses-based head supervision, use `tests/fit_aligned_smplx.py --help` and `tests/reconstruct_aligned_hands.py --help`.

## Post-processing

`scene/poses.npz` contains source timestamps, marker masks, camera estimates, and cube poses. `scene/original_detections.json` contains the direct tag detections, and `scene/detections.json` contains the image-augmented observations. `scene/report.json` records camera and object diagnostics plus the three stages. Unless `--no-render` was selected, `scene/mocap/comparison.mp4` shows the synchronized real, simulated, and overlaid views.

Replay and exported video use **vision_calibration** exclusively. IMU and Kalman estimates are offline diagnostics. The observer displays fitted skeletons and the glasses mesh. The simulated sensor image uses the matched lens model. [Camera view and projection audit](camera_view_audit.md)
