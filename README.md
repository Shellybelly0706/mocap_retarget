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
rational distortion. Observer orbit changes only the observer view.

The table is fixed at the recorded baseline world pose. Cube print dimensions use
the user's 5/7cm specification; the old inferred all-5cm pattern scale is discarded
for this experiment. Smoothing, support and holds are labelled estimates. These
outputs are experiments: inspect validation status and tracking coverage before
claiming accurate reconstruction or IMU drift.

Latest local results: [three-take report](report/2026-12-04_22-43-32_CET/README.md).
The full report contains failure status, visual-reference confidence, raw-marker
checks and an explicit alternative cube print-size comparison.
