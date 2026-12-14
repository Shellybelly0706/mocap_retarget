# OptiTrack + Neon: Egocentric data collection system

Collect synchronized first-person video, IMU data, and upper-body motion during tabletop tasks. Pupil Labs Neon records what the wearer sees, and OptiTrack Motive tracks the wearer and the marker mount on the glasses.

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

**Pupil Labs Neon glasses.** Secure the hand-measured mount and check that all three marker balls are installed (CAD IDs 1, 2, and 4). See the [Neon marker assembly](assets/neon/README_neon_with_markers.md).

![Render of the Neon glasses with the three-marker mount and two close-up views](assets/neon/neon_with_markers_preview.png)

**Table and cubes.** Align the table with the floor-tape marks for the saved calibration. Place the cubes in the measured starting layout for the take. Check that the fixed table tag (ID 4) and all four cube tags (IDs 0–3) are visible in the Neon preview at the start. See the [test scene dimensions and tag placements](assets/background/test_scene/README.md) and the [1210/3 starting layout](assets/background/test_scene/neon3_targets.json).

### 2.2 Software preparation (TBD @Zekun)

1. Load the calibrated OptiTrack setup in Motive and verify the world frame used by the saved table pose. Check the glasses and head marker labels while the wearer moves through the expected range.
2. Check that the Motive and Neon recording clocks agree and note the timezone of the Motive computer. The processing command reads Motive capture times as `Europe/Berlin` by default. See [timestamp alignment](docs/alignment.md).
3. Complete the Neon figure-eight heading calibration before the measured task. Check that the native Neon recording will include scene video, timestamps, calibration, and IMU data.

## 3. Recording procedure (TBD @Zekun)

1. Start the Neon and Motive recordings before the task. Begin with the cubes resting at their declared positions and the table and tags in the scene camera's view.
2. Record the task on both systems. Stop both after the task and log the Neon take number and its matching Motive take name.
3. Copy the full native Neon recording directory. Export the matching Motive take as CSV with its original timing metadata, marker labels, and missing samples. Include the measured marker and rigid-body marker columns. For a fresh SMPL-X fit, export the matching C3D too.

Use the same take number for the Neon folder and the Motive CSV filename. For `1210/3`, the raw inputs are arranged as follows. Keep the original Motive filename in your take log when naming the CSV copy.

```text
data/1210/
├── Neon/3/          # Full native Neon recording
└── mocap/
    ├── csv/3.csv    # Matching Motive CSV
    └── c3d/         # Matching C3D if fitting SMPL-X
```

## 4. Data processing and reconstruction

**Run reconstruction**

List the paired takes and reconstruct the example. Kalman fusion runs automatically and saves the fused camera and glasses trajectories.

```bash
./reconstruct.sh --list
./reconstruct.sh 1210/3
```

The example uses its checked-in starting layout. For another take, provide its verified layout with `--target-layout path/to/layout.json`. To fit the body and hands from the raw C3D for `1210/3`, use this command in place of the basic run.

```bash
./reconstruct.sh 1210/3 \
  --c3d "data/1210/mocap/c3d/Table_Take 2026-12-04 01.48.35 PM_001.c3d" \
  --hand-layout assets/avatar/smplx/marker_layout/Wen_1210_hand_review/marker_layout.json
```

Use `--body-mesh` to reuse a fitted SMPL-X cache on the same aligned frames. Use `--device` to select the fitting device. Set `--timezone` if Motive used a different local timezone.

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
    accDescr: Paired Neon and Motive recordings are aligned and validated. Mounted camera pose and image evidence feed cube tracking. Kalman fusion refines camera orientation for playback, and optional SMPL-X fitting adds body and hand motion.

    neon["Neon video and IMU<br/>Lens calibration"]
    motive["Motive marker CSV"]

    subgraph prep["1. Preprocessing"]
        align["Timestamp alignment"]
        imu["Native IMU samples"]
        mount["Validate glasses markers"]
        image["AprilTags, RGB tracks<br/>and table corners"]
        align --> imu
        align --> mount
        align --> image
    end

    subgraph recon["2. Reconstruction"]
        camera["Glasses and camera pose<br/>Head-marker gap estimates"]
        kalman["Kalman orientation fusion"]
        cubes["Cube tracking<br/>from declared start poses"]
        smplx["SMPL-X body and hands<br/>Fit or cache (optional)"]
        camera --> cubes
        camera --> kalman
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
    imu --> kalman
    mount --> camera
    image -->|Tag corners| cubes
    image -->|Table corners| scene
    kalman --> scene
    camera --> scene
    cubes --> scene
    smplx -.-> scene
```

### 4.1 Preprocessing

- **Timestamp alignment** pairs each native Neon video frame with the nearest Motive sample in the shared time interval. [src/preprocessing/alignment/recording.py](src/preprocessing/alignment/recording.py)
- **Glasses-marker validation** checks the observed three-marker triangle against the measured mount geometry and flags missing or rejected frames. [src/preprocessing/markers/mount.py](src/preprocessing/markers/mount.py)
- **Neon IMU sampling** reads native orientations and puts gyro increments on the aligned timeline for Kalman fusion. [src/preprocessing/neon/imu.py](src/preprocessing/neon/imu.py)
- **AprilTag detection and RGB tracking** decode tags and use image patches to supplement tag observations across frames. [src/preprocessing/neon/apriltag.py](src/preprocessing/neon/apriltag.py), [src/preprocessing/neon/rgb_tag_tracking.py](src/preprocessing/neon/rgb_tag_tracking.py)
- **Table-outline detection** extracts tabletop corners from the recorded images for later projection checks. [src/preprocessing/neon/table_outline.py](src/preprocessing/neon/table_outline.py)

### 4.2 Reconstruction

- **Mounted glasses and camera pose** uses the geometry-checked OptiTrack mount as the reference and estimates gaps from head-marker motion. [src/reconstruction/camera/mounted.py](src/reconstruction/camera/mounted.py), [src/reconstruction/camera/head_motion.py](src/reconstruction/camera/head_motion.py)
- **Kalman fusion** uses Neon gyro data to refine the orientation of the mounted trajectory for playback. [src/reconstruction/camera/attitude_filter.py](src/reconstruction/camera/attitude_filter.py)
- **Cube tracking** estimates poses from AprilTag and RGB evidence and tracks motion from the declared starting layout using the OptiTrack camera trajectory. [src/reconstruction/objects/cube_pose.py](src/reconstruction/objects/cube_pose.py), [src/reconstruction/objects/tracking.py](src/reconstruction/objects/tracking.py)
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

The recording selector is in [src/pipeline/cli.py](src/pipeline/cli.py), and the three-stage runner is in [src/pipeline/scene.py](src/pipeline/scene.py). Shared camera calibration and projection code live in [src/common/camera/calibration.py](src/common/camera/calibration.py) and [src/common/camera/projection.py](src/common/camera/projection.py).

See the [mounted Neon workflow](docs/mounted_neon.md) for individual stage commands and output files.

## 5. Visualization

```bash
./visualize.sh 1210/3
```

The player opens the newest completed run for the take and starts in Kalman fusion mode when the fused trajectory is available. Use `--result` to select a run explicitly and `--frame` to start at a specific zero-based replay frame. Use `--camera-pose mocap` to start with the geometry-checked mounted trajectory.

![Reconstruction player showing the MuJoCo observer, recorded Neon video, and simulated camera on one playback timeline](docs/reconstruction-player.png)

*Take `1210/3` in Kalman fusion mode.*

- **MuJoCo observer** shows the reconstructed scene, including fitted body and hand overlays when present.
- **Neon front camera** shows the recorded RGB video.
- **Simulated Neon camera** uses the recording's lens model. Enable **Real/sim overlay** to compare the two camera views on the same frame.
- **Fingertip standoff** draws the fitted skin-to-marker guides when the run includes fitted hands.

The exported comparison is at `scene/mocap/comparison.mp4` and diagnostics are in `scene/report.json`. See the [camera view and projection audit](docs/camera_view_audit.md).

## 6. Extension guidelines

> ### If you want to extend this project, create your own branch from `main` or fork the repository before making changes.

- **Add a recording.** Use the [recording directory layout](#3-recording-procedure-tbd-zekun), keep the original exports, and supply a measured starting layout with `--target-layout`. Use the [1210/3 layout](assets/background/test_scene/neon3_targets.json) as an example.
- **Change the test scene.** Update the scene geometry, tag IDs and dimensions, and starting poses together. Changes to the number or IDs of objects also require checking the cube tracker and player, which currently expect four cubes. [Test scene assets](assets/background/test_scene/README.md)
- **Add a sensor or image observation in preprocessing.** Align new observations to the existing Neon frame timeline. Preserve source timestamps, marker labels, raw measurements, and missing-data masks. [Preprocessing entry point](src/preprocessing/scene.py)
- **Add a pose estimate in reconstruction.** Use the same aligned frames and save the estimate with its source and validity flags. Use the geometry-checked OptiTrack trajectory and the recording's factory intrinsics as the fixed references for cube tracking. [Reconstruction entry point](src/reconstruction/scene.py)
- **Add diagnostics or views in postprocessing.** Read saved estimates on the shared source-frame timeline. Compare the same frames in the same pixel space, and report observation coverage separately from reprojection error. [Scene export](src/postprocessing/scene.py), [Player](src/postprocessing/player/scene.py)

Run the relevant checks in [tests/unit](tests/unit), then reconstruct `1210/3` from raw inputs into a fresh output directory and review that run with the player. See the [pipeline conventions](tricks.md) for the calibration and replay rules.
