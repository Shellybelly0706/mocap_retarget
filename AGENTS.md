# Mocap recording reconstruction on chi

Read `README.md` and `tricks.md` before changing the pipeline. Use the `mocap_torch` environment.

- `src/preprocessing` owns timestamp alignment, marker validation and sensor input preparation.
- `src/reconstruction` owns camera/IMU fusion and SMPL-X body/hand fitting. Task-specific object reconstruction is optional.
- `src/postprocessing` owns analysis, export and synchronized playback. `src/pipeline/recording.py` is the general integration layer.
- The fixed-table/four-cube workflow belongs to `src/pipeline/demos/table_cubes.py`. Require `--pipeline table-cubes-demo`; never apply its cube occupancy, image tracking or table validation to other tasks.
- Implement replay and fitting changes in repository code and scene assets. Keep new workflows reproducible through the local entrypoints.
- Use the verified 1210/3 shape and marker-attachment refinement, glasses supervision, and staged hand fitting for registered recordings. Check fit settings and residuals with `./visualize.sh <capture>/<take> --check-fit`.
- Use `./reconstruct.sh <capture>/<take>` and `./visualize.sh <capture>/<take>`. Both general and demo results must remain playable.
- Humanoid assets belong in `assets/avatar`, reusable props in `assets/objects`, and assembled environments in `assets/scenes`. The four recording scenes under `assets/scenes/trial_scenes` are `cube_placing`, `cup_carrot`, `paper_folding` and `bag_packing`.

Preserve original data, timestamps, IDs and missing masks. Never estimate or silently apply a time lag. The only simulator camera is `vision_calibration`. Retain the original geometry-checked mocap camera as diagnostic data when available. Keep its file arrays, camera/IMU transform, recording intrinsics and rational8 distortion exact. Kalman estimates remain separate. Body/hand fitting uses the same authoritative aligned rows.

When the measured table is present, preserve its fixed world pose and dimensions. General playback can explicitly include it as static context. Only the cube demo assumes the 5/5/7/7 cm cube bodies, 5 cm prints and 3 cm detector boundaries. Cube motion uses image evidence. Image homographies cannot change camera poses. Preserve direct detections, raw PnP and observation uncertainty.

Write new derived results to ignored `data/` and local comparative snapshots to timestamped `report/` directories. Verify relevant unit checks and fresh raw-input runs. Report coverage and independent projection failures separately from in-sample marker-fit error. Imported object shapes and motion estimates must retain their provenance and uncertainty.

## Baseline for paired body reconstructions

Read the design rationale and failure examples in [tricks.md](tricks.md). Keep this order in both the general and table-cubes pipelines.

1. Align native timestamps. Use `vision_calibration` on each take. Fit one fixed head-to-glasses transform from reviewed native glove pixels and simultaneous raw glove XYZ in the measured head frame. Check separate frames. Keep CAD and manufacturer parameters unchanged. Reject missing vision calibration in replay, body reuse, SMPL-X head supervision and cube tracking. Reconstruct older scenes before review. Glasses markers and IMU are optional comparison inputs. The raw mount is not a player camera.
2. Fit the initial SMPL-X body. Refine the head against `calibrated_glasses`, then refine shape and marker attachments with the same trajectory. Fit hands and refine arms from that result. A camera-mode change alone leaves the fitted head stale.
3. Embed the calibrated glasses, matching camera and masks in the scene. Bind both players and video exports to this saved calibration. Keep mount, IMU and Kalman comparisons offline. Never expose them as replay modes or fallbacks, including for old archives. When calibration changes, rerun the dependent fits and exports.
4. Run `./visualize.sh <capture>/<take> --check-fit` and review **Real/sim overlay** on matched source frames. Check trajectory identity across both refinements, final mesh and replay. Report independent projection failures separately. Hand poses are action priors. Keep the 10 mm marker standoff in fitting and numerical checks only. Omit the player overlay and toggle. It does not establish contact.

For 1210 use the registered general scenes for takes 2, 4 and 5. Use `./reconstruct.sh 1210/3 --pipeline table-cubes-demo` for the cube demo. Reviewed glove observations are discovered in `vision_observations` or legacy `wear_observations` under the capture. Use `--vision-observations FILE` to override. Update `tricks.md` when a design choice changes, including its reasoning, assumptions and checks.
