# Mocap recording reconstruction on chi

Read `README.md` and `tricks.md` before changing the pipeline. Use the `mocap_torch` environment.

- `src/preprocessing` owns timestamp alignment, marker validation and sensor input preparation.
- `src/reconstruction` owns camera/IMU fusion and SMPL-X body/hand fitting. Task-specific object reconstruction is optional.
- `src/postprocessing` owns analysis, export and synchronized playback. `src/pipeline/recording.py` is the general integration layer.
- The fixed-table/four-cube workflow belongs to `src/pipeline/demos/table_cubes.py`. Require `--pipeline table-cubes-demo`; never apply its cube occupancy, image tracking or table validation to other tasks.
- Implement replay and fitting changes in repository code and scene assets. Keep new workflows reproducible through the local entrypoints.
- Use the verified 1210/3 shape and marker-attachment refinement, glasses supervision, and staged hand fitting for registered recordings. Check fit settings and residuals with `./visualize.sh <capture>/<take> --check-fit`.
- Use `./reconstruct.sh <capture>/<take>` and `./visualize.sh <capture>/<take>`. Both general and demo results must remain playable.
- Humanoid assets belong in `assets/avatar`, reusable props in `assets/objects`, and assembled environments in `assets/scenes`. The four recording scenes are `test_scene`, `cup_carrot`, `paper_folding` and `bag_packing`.

Preserve original data, timestamps, IDs and missing masks. Never estimate or silently apply a time lag. The original geometry-checked mocap camera is the reference. Keep its file arrays, camera/IMU transform, recording intrinsics and rational8 distortion exact. Kalman estimates remain separate. Body/hand fitting uses the same authoritative aligned rows.

When the measured table is present, preserve its fixed world pose and dimensions. General playback can explicitly include it as static context. Only the cube demo assumes the 5/5/7/7 cm cube bodies, 5 cm prints and 3 cm detector boundaries. Cube motion uses image evidence. Image homographies cannot change camera poses. Preserve direct detections, raw PnP and observation uncertainty.

Write new derived results to ignored `data/` and local comparative snapshots to timestamped `report/` directories. Verify relevant unit checks and fresh raw-input runs. Report coverage and independent projection failures separately from in-sample marker-fit error. Imported object shapes and motion estimates must retain their provenance and uncertainty.
