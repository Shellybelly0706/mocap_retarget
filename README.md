# OptiTrack + Neon: Egocentric data collection system

Collect synchronized first-person video and upper-body motion during tabletop tasks. Pupil Labs Neon records the wearer’s view. OptiTrack Motive tracks the head, body and hands.

Each paired take can be reconstructed as a MuJoCo scene with the tracked glasses, camera, and objects. Optional SMPL-X fitting adds body and hand motion. The player shows the recorded and simulated views side by side so you can check how well the scene reproduces the capture.

**Current test scene.** A fixed, calibrated table holds four AprilTagged cubes. One red and one blue cube measure 5 cm, and one red and one blue measure 7 cm. The cubes start at measured positions, and a separate tag marks the table corner.

> ## Internal use only
>
> ### Please keep this code strictly internal for now. Access is limited to the Chi/Zekun, Xuedong, and Wen groups.

## Acknowledgments

Thank you to **Xuedong Zhang** for providing the OptiTrack system, capture room, and mocap suits. We also thank **Wen Wang** for providing the Neon glasses and **Zekun** for exploring the motion capture and data processing pipeline.

## Table of contents

- [1. Environment setup](#1-environment-setup)
- [2. Pre-recording preparation](#2-pre-recording-preparation)
  - [2.1 Hardware preparation](#21-hardware-preparation)
  - [2.2 Software preparation (TBD @Zekun)](#22-software-preparation-tbd-zekun)
- [3. Recording procedure (TBD @Zekun)](#3-recording-procedure-tbd-zekun)
- [4. Data processing and reconstruction](#4-data-processing-and-reconstruction)
  - [4.1 Preprocessing](#41-preprocessing)
  - [4.2 Reconstruction](#42-reconstruction)
  - [4.3 Postprocessing](#43-postprocessing)
- [5. Visualization](#5-visualization)
- [6. Extension guidelines](#6-extension-guidelines)

## 1. Environment setup

Run these commands from the repository root with Conda installed. The [environment file](environment.yml) specifies the Python dependencies and FFmpeg.

```bash
conda env create -f environment.yml
conda activate mocap_torch
```

- **AprilTag detection** requires AprilTag 3 with the `tagStandard52h13` family. Download `mocap_retarget-dependencies-linux-x86_64.zip` and extract it at the repository root. The library goes at `data/dependencies/apriltag/libapriltag.so`. You can also use an installed AprilTag 3 library on the system library path. [Dependency ZIP on Google Drive](https://drive.google.com/drive/folders/1y_P61GfEolmVSwkqgJVFjz3eEyD6uy57?usp=sharing)
- **SMPL-X fitting** requires the neutral SMPL-X NPZ model and VPoser v2.0 (`V02_05`). Place the neutral model at `assets/avatar/smplx/SMPLX_NEUTRAL.npz` and extract the VPoser config and checkpoints under `data/priors/vposer/V02_05/`. Get both from the [official SMPL-X download portal](https://smpl-x.is.tue.mpg.de/download.php).

Raw recordings, generated results, and local dependencies under `data/` are ignored by Git. To reproduce a run on another computer, copy the paired raw inputs and any dependencies under `data/` used by that run. Bring the matching C3D for a fresh fit or the aligned mesh cache to reuse an existing fit.

## 2. Pre-recording preparation

### 2.1 Hardware preparation

**Upper-body mocap suit for OptiTrack Motive.** Fit the suit and attach the reflective markers for the capture's upper-body layout. If fitting hands, use the participant's reviewed glove marker identities and the measured 10 mm skin-to-marker-centre standoff, including fingertips. See the [reviewed 1210 hand layout](assets/avatar/smplx/marker_layout/Wen_1210_hand_review/marker_layout.json).

<img src="https://d1el4w3mxq0t7x.cloudfront.net/motion-capture-suit-pricing.webp" alt="OptiTrack motion capture suit showing the upper-body garment" width="300">

*Reference photo from [OptiTrack](https://www.optitrack.com/accessories/motion-capture-suit).*

**Pupil Labs Neon glasses.** Install the Neon module in the frame and check the scene camera preview. Keep the glasses in place throughout the take. No external OptiTrack marker mount is required.

| Assembled Neon glasses | Neon module |
| :---: | :---: |
| <img src="https://framerusercontent.com/images/aJqgFVcxOo5qMzyMB0UXLmCME.png?scale-down-to=1024" alt="Neon glasses with the scene camera installed at the bridge" width="370"> | <img src="https://framerusercontent.com/images/wADcYepGH1158hyKTCJjssoWE.png?scale-down-to=512" alt="Neon module with the central scene camera and two eye cameras" width="165"> |

*Images from Pupil Labs’ [Neon specifications](https://pupil-labs.com/products/neon/specs) and [hardware guide](https://pupil-labs.com/products/neon/hardware).*

**Table and cubes.** Align the table with the floor-tape marks for the saved calibration. Place the cubes in the measured starting layout for the take. Check that the fixed table tag (ID 4) and all four cube tags (IDs 0–3) are visible in the Neon preview at the start. See the [test scene dimensions and tag placements](assets/background/test_scene/README.md) and the [1210/3 starting layout](assets/scenes/test_scene/neon3_targets.json).

### 2.2 Software preparation (TBD @Zekun)

1. Load the calibrated OptiTrack setup in Motive and verify the world frame used by the saved table pose. Check the head markers (`HeadTop`, `HeadFront`, `HeadSide`) and glove marker labels while the wearer moves through the expected range.
2. Check that the Motive and Neon recording clocks agree and note the timezone of the Motive computer. The processing command reads Motive capture times as `Europe/Berlin` by default. See [timestamp alignment](docs/alignment.md).
3. Check that Neon saves the scene video, timestamps, and factory calibration. The IMU is optional for offline comparisons.

## 3. Recording procedure (TBD @Zekun)

1. Start the Neon and Motive recordings before the task. Begin with the cubes resting at their declared positions and the table and tags in the scene camera's view.
2. Record the task on both systems. Stop both after the task and log the Neon take number and its matching Motive take name.
3. Copy the full native Neon recording directory. Export the matching Motive take as CSV with its original timing metadata, marker labels, and missing samples. Include the raw head and glove marker columns. For a fresh SMPL-X fit, export the matching C3D too.

Use the same take number for the Neon folder and the Motive CSV filename. For `1210/3`, the raw inputs are arranged as follows. Keep the original Motive filename in your take log when naming the CSV copy.

```text
data/1210/
├── Neon/3/          # Full native Neon recording
├── vision_observations/3.json  # Reviewed glove marker pixels for this take
└── mocap/
    ├── csv/3.csv    # Matching Motive CSV
    └── c3d/         # Matching C3D if fitting SMPL-X
```

## 4. Data processing and reconstruction

**Run reconstruction**

Each take needs [reviewed glove points](docs/mounted_neon.md#preprocessing). The default `vision_calibration` estimates one fixed head-to-glasses transform per take and keeps the factory camera parameters unchanged. Run the four-cube example with the demo pipeline.

```bash
./reconstruct.sh --list
./reconstruct.sh 1210/3 --pipeline table-cubes-demo
```

For other tasks, run `./reconstruct.sh <capture>/<take>` without the demo flag. For another four-cube take, supply `--target-layout path/to/layout.json`. Registered takes use the matching C3D and hand layout when available. To specify them explicitly, run

```bash
./reconstruct.sh 1210/3 --pipeline table-cubes-demo \
  --c3d "data/1210/mocap/c3d/Table_Take 2026-12-04 01.48.35 PM_001.c3d" \
  --hand-layout assets/avatar/smplx/marker_layout/Wen_1210_hand_review/marker_layout.json
```

Use `--body-mesh` to reuse a fitted SMPL-X cache on the same aligned frames and vision calibration. Use `--device` to select the fitting device. Set `--timezone` if Motive used a different local timezone.

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    nodeSpacing: 22
    rankSpacing: 30
    padding: 10
---
flowchart TB
    accTitle: OptiTrack and Neon reconstruction pipeline
    accDescr: Reviewed glove points calibrate the glasses to the head once per take. Head markers drive the camera used for cube tracking, SMPL-X fitting and playback.

    neon["Neon video<br/>Lens calibration"]
    motive["Motive marker CSV"]

    subgraph prep["1. Preprocessing"]
        align["Timestamp alignment"]
        glove["Reviewed glove pixels<br/>and tracked 3D points"]
        vision["Per-take vision calibration"]
        image["AprilTags, RGB tracks<br/>and table corners"]
        align --> glove
        glove --> vision
        align --> image
    end

    subgraph recon["2. Reconstruction"]
        camera["Head markers drive<br/>glasses and camera pose"]
        cubes["Cube tracking<br/>from declared start poses"]
        smplx["SMPL-X body and hands<br/>Fit or cache (optional)"]
        camera --> cubes
        camera -.-> smplx
    end

    subgraph post["3. Postprocessing"]
        scene["Projection checks<br/>and scene export"]
        video["Comparison video<br/>(optional)"]
        player["Synchronized playback<br/>in MuJoCo"]
        scene -.-> video
        scene --> player
    end

    neon --> align
    motive --> align
    align -.-> smplx
    vision --> camera
    image -->|Tag corners| cubes
    image -->|Table corners| scene
    camera --> scene
    cubes --> scene
    smplx -.-> scene
```

### 4.1 Preprocessing

- **Timestamp alignment** pairs each native Neon video frame with the nearest Motive sample in the shared time interval. [src/preprocessing/alignment/recording.py](src/preprocessing/alignment/recording.py)
- **Vision calibration** fits a fixed head-to-glasses transform from the reviewed glove pixels and matching 3D markers, then checks it on separate frames. [Calibration code](src/preprocessing/vision_calibration.py)
- **AprilTag detection and RGB tracking** decode tags and use image patches to supplement tag observations across frames. [src/preprocessing/neon/apriltag.py](src/preprocessing/neon/apriltag.py), [src/preprocessing/neon/rgb_tag_tracking.py](src/preprocessing/neon/rgb_tag_tracking.py)
- **Table-outline detection** extracts tabletop corners from the recorded images for later projection checks. [src/preprocessing/neon/table_outline.py](src/preprocessing/neon/table_outline.py)

### 4.2 Reconstruction

- **Glasses and camera pose** follow the three head markers using the saved transform. The same trajectory guides the SMPL-X head fit, cube tracking and playback. [Camera trajectories](src/reconstruction/camera/trajectories.py)
- **Cube tracking** estimates poses from AprilTag and RGB evidence and tracks motion from the declared starting layout using the calibrated camera trajectory. [src/reconstruction/objects/cube_pose.py](src/reconstruction/objects/cube_pose.py), [src/reconstruction/objects/tracking.py](src/reconstruction/objects/tracking.py)
- **SMPL-X body and hand fitting** uses aligned C3D markers and the reviewed hand layout with a 10 mm marker standoff, including fingertips. [src/reconstruction/smplx/aligned.py](src/reconstruction/smplx/aligned.py), [src/reconstruction/smplx/aligned_hands.py](src/reconstruction/smplx/aligned_hands.py)

### 4.3 Postprocessing

- **Projection checks and scene export** compare projected table corners with the recorded outline and save poses, detections, and diagnostics. [src/postprocessing/scene.py](src/postprocessing/scene.py)
- **Comparison video** renders synchronized recorded, simulated, and overlaid views using the recording's lens model. [src/postprocessing/rendering/comparison.py](src/postprocessing/rendering/comparison.py)
- **Interactive playback** shows the recorded and simulated camera views alongside the MuJoCo observer. [src/postprocessing/player/scene.py](src/postprocessing/player/scene.py)

Each run writes a timestamped folder under `data/<capture>/reconstruction/`. Use `--output` to choose a new directory or `--no-render` to skip comparison video.

**Example output layout for `1210/3`**

```text
data/1210/reconstruction/neon_3_<timestamp>/
├── processing.json                 # Run summary
├── vision_calibration.json         # Per-take transform and checks
├── aligned/
│   ├── alignment.json               # Time interval and source metadata
│   ├── frame_alignment.csv          # Neon frames paired with Motive rows
│   ├── front_camera_aligned.mp4     # Aligned video clip
│   └── mocap_aligned.csv            # Motive samples on the Neon timeline
└── scene/
    ├── poses.npz                    # Camera, glasses, and cube trajectories
    ├── original_detections.json     # Direct AprilTag detections
    ├── detections.json              # Observations augmented by RGB tracking
    ├── report.json                  # Coverage and projection diagnostics
    └── mocap/
        └── comparison.mp4           # Real, simulated, and overlaid views
```

A fresh SMPL-X fit also adds `body/` to the run folder. A fit with `--hand-layout` adds `hands/` for the final body and hand cache.

The recording selector is in [src/pipeline/cli.py](src/pipeline/cli.py), and the three-stage runner is in [src/pipeline/demos/table_cubes.py](src/pipeline/demos/table_cubes.py). Shared camera calibration and projection code live in [src/common/camera/calibration.py](src/common/camera/calibration.py) and [src/common/camera/projection.py](src/common/camera/projection.py).

See the [Neon demo workflow](docs/mounted_neon.md) for individual stage commands and output files.

## 5. Visualization

```bash
./visualize.sh 1210/3
```

The player opens the newest completed run with `vision_calibration`. Reconstruct older runs before playback. Use `--result` to select a run and `--frame` to start at a zero-based replay frame.

![Reconstruction player showing the MuJoCo observer, recorded Neon video, and simulated camera on one playback timeline](docs/reconstruction-player.png)

*Earlier player layout for `1210/3`. Camera selection and fingertip guides have since been removed.*

- **MuJoCo observer** shows the reconstructed scene, including fitted body and hand overlays when present.
- **Neon front camera** shows the recorded RGB video.
- **Simulated Neon camera** uses the recording's lens model. Enable **Real/sim overlay** to compare the two camera views on the same frame.

The exported comparison is at `scene/mocap/comparison.mp4` and diagnostics are in `scene/report.json`. See the [historical camera view and projection audit](docs/camera_view_audit.md).

## 6. Extension guidelines

> ### If you want to extend this project, create your own branch from `main` or fork the repository before making changes.

- **Add a recording.** Use the [recording directory layout](#3-recording-procedure-tbd-zekun), keep the original exports, and review glove points for calibration. Only the cube demo needs a measured starting layout. Use the [1210/3 layout](assets/scenes/test_scene/neon3_targets.json) as an example.
- **Change the test scene.** Update the scene geometry, tag IDs and dimensions, and starting poses together. Changes to the number or IDs of objects also require checking the cube tracker and player, which currently expect four cubes. [Test scene assets](assets/background/test_scene/README.md)
- **Add a sensor or image observation in preprocessing.** Align new observations to the existing Neon frame timeline. Preserve source timestamps, marker labels, raw measurements, and missing-data masks. [Preprocessing entry point](src/preprocessing/scene.py)
- **Add a pose estimate in reconstruction.** Use the same aligned frames and save the estimate with its source and validity flags. Use the vision-calibrated camera trajectory and the recording's factory intrinsics as the fixed references for cube tracking. [Reconstruction entry point](src/reconstruction/scene.py)
- **Add diagnostics or views in postprocessing.** Read saved estimates on the shared source-frame timeline. Compare the same frames in the same pixel space, and report observation coverage separately from reprojection error. [Scene export](src/postprocessing/scene.py), [Player](src/postprocessing/player/scene.py)

Run the relevant checks in [tests/unit](tests/unit), then reconstruct `1210/3` from raw inputs into a fresh output directory and review that run with the player. See the [pipeline conventions](tricks.md) for the calibration and replay rules.
