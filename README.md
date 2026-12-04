# chi_testing — table, cubes and Neon camera reconstruction

The full project is preserved on `chi` (pushed through `c4a627c`). This branch
isolates the table scene and camera experiment; body fitting and avatar pipelines
are removed. Original recordings and local licensed assets are preserved.

Use the existing `mocap_torch` environment. AprilTag 3 with tagStandard52h13 must be
available at `data/dependencies/apriltag/libapriltag.so` or on the library path.

```bash
conda activate mocap_torch
MUJOCO_GL=egl python tests/real2sim.py --take all --output data/1204/chi_testing/new_run
python tests/visualize_test_scene.py --result data/1204/chi_testing/new_run/take_2
python -m unittest discover -s tests/unit -v
```

The `all` selector runs Neon/1 and Neon/2 against their existing global-timestamp
preprocessed sessions, plus the standalone `data/1204/Reconstruct` recording.
Fresh output directories are required. See [global-time preprocessing](docs/alignment.md).

Each output has native-source poses, initial registration, detections, source
hashes, a real/sim/overlay movie and `imu_analysis.json/png`. The `visual/` folder
contains a separate video-estimated camera diagnostic for the backward analysis.
Its full camera rotation is explicit and never substitutes into the native-IMU
path. Later table tags do not update either path's camera pose; RGB table outline
and texture are the visual diagnostic inputs.

The player shares one source-frame clock across the observer, real camera,
simulated camera and Player settings. Raw head markers start visible. Select
`imu` or `visual diagnostic` explicitly; first-person pixels use the recording's
rational distortion. Observer orbit changes only the observer view. The Neon
CAD glasses mesh is visible by default in the observer view and follows the
selected camera pose through the fixed CAD optical reference. Toggle `Glasses
mesh` to hide it; it does not appear in the simulated sensor image.

The table is fixed at the recorded baseline world pose. Cube edges are 5/5/7/7cm; all four prints are nominal 5cm.
Large-cube prints are centred on the 7cm white tops. Independent perspective-
normalized RGB face ratios support this clarification; PnP uses 3cm detector
boundaries, and rendering uses 5cm print extents. Smoothing, support and holds are labelled estimates. These
outputs are experiments: inspect validation status and tracking coverage before
claiming accurate reconstruction or IMU drift.

Latest local results: [validated tag scale and corrected three-take report](report/2026-12-04_22-54-00_CET/README.md).
Independent RGB ratios support 5cm centred prints on 7cm cube tops; the new report
includes the measurements, corrected movies and controlled before/after metrics.
The [earlier camera/IMU analysis](report/2026-12-04_22-43-32_CET/README.md) remains
applicable to orientation; its large-cube print assumption is superseded.

Validate print size directly from RGB without a reconstructed camera pose:

```bash
python tests/validate_cube_tag_scale.py \
  --result data/1204/chi_testing/centered_5cm_tags_v1/take_1 \
  --result data/1204/chi_testing/centered_5cm_tags_v1/take_2 \
  --result data/1204/chi_testing/centered_5cm_tags_v1/take_reconstruct \
  --output report/NEW_TIMESTAMP/tag_scale_validation
```

Replay enables **Smooth motion** by default. It applies timestamp-aware position
and shortest-path rotation filtering to the visual camera and cubes. A large
pose jump needs consecutive confirmation; cubes without a reliable, fully visible
tag hold their last filtered world pose and ease back on reacquisition. Weak or edge-clipped detections are held. In the original reconstruction, poses
with >3cm support corrections are also held; RGB-fused results preserve reliable
image updates and report those corrections as depth uncertainty instead.
Lifts and tilts remain allowed; the oriented cube stays above the table plane.

This is a display estimate with a small motion lag, not an accuracy correction.
Source poses and frame timestamps are unchanged. Turn Smooth motion off for the
original reconstruction and precise overlay diagnostics; also disable Contact physics when available. Native-IMU mode keeps
native camera rotation exactly; only its position and cube motion are smoothed.

## Tag/RGB fusion replay

For take 2, the stale-hold failures at row 747 and the ending are addressed in
`data/1204/chi_testing/rgb_fusion_v1/take_2`. Tag IDs seed RGB patch tracking between
successful decodes; the player reports TAG/RGB/missing counts. Missing cubes retain
a fixed accepted world target while the display finishes easing toward it. Short
intervening gaps no longer erase reacquisition confirmation. Camera/world pose
uncertainty remains separate; this is not a full-object detector under occlusion.

```bash
python tests/fuse_test_scene.py \
  --result data/1204/chi_testing/centered_5cm_tags_v1/take_2 \
  --output data/1204/chi_testing/NEW_FUSION/take_2
MUJOCO_GL=glfw python tests/visualize_test_scene.py \
  --result data/1204/chi_testing/rgb_fusion_v1/take_2 \
  --camera-pose visual --frame 747
```

[Exact frame and ending comparisons](report/2026-12-04_23-46-00_CET/README.md).

## Contact-constrained resting cubes

Take 2's current replay is `data/1204/chi_testing/contact_v5/take_2`. It adds a
**Contact physics** toggle, enabled by default for results with contact caches.
Untouched/resting intervals have a single upright tabletop pose, fit offline
from tag/RGB observations and preferably full-table camera anchors. Handling
allows lifts/tilts; inferred release uses gravity/contact settling with a fitted
placement constraint. Missing held objects remain explicitly uncertain.

```bash
python tests/prepare_contact_replay.py \
  --result data/1204/chi_testing/rgb_fusion_v1/take_2 \
  --output data/1204/chi_testing/NEW_CONTACT/take_2
MUJOCO_GL=glfw python tests/visualize_test_scene.py \
  --result data/1204/chi_testing/contact_v5/take_2 \
  --camera-pose visual --frame 400
```

This is an offline contact prior, not measured forces or an online estimator.
The glove/skin proximity rule is specific to these recordings. Resting gap and
motion are zero by construction; camera drift and some image misalignment remain.
Native IMU replay and source timestamps/poses are unchanged. Turn both Contact
physics and Smooth motion off to inspect original poses. All 28 regression checks
pass, including GUI visibility; the actual player toggle and three windows were
also checked. Generated recordings and reports remain local under existing ignore
rules; code and instructions are versioned.

[Contact comparison and limitations](report/2026-12-05_00-12-39_CET/README.md).
