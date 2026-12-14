# Mounted Neon scene on chi_testing

Read `README.md` and `tricks.md` before changing the pipeline. The branch processes paired OptiTrack and Neon captures of the fixed table with four tagged cubes. Use the `mocap_torch` environment.

- `src/preprocessing` owns timestamp alignment, marker and image observation validation, and sensor input preparation.
- `src/reconstruction` owns camera and object pose estimation, sensor fusion, and SMPL-X body and hand fitting.
- `src/postprocessing` owns analysis, export, and visualization. `src/pipeline` is the integration layer. `src/common` supplies utilities shared across stages.
- Use `./reconstruct.sh <capture>/<take>` for a raw run and `./visualize.sh <capture>/<take>` for playback. Keep stage-specific regression checks in `tests/unit`.

Preserve original data, timestamps, IDs, and missing masks. Never estimate or silently apply a time lag. The original geometry-checked mocap camera is the reference. Keep its file arrays, camera/IMU transform, recording intrinsics and rational8 distortion exact. Kalman estimates are saved as a separate review mode. Body/hand fitting uses the same authoritative aligned rows.

Keep the fixed table pose, the 5/5/7/7 cm cube bodies, 5 cm prints and 3 cm detector boundaries. Cube motion uses image evidence. Image homographies classify object motion and cannot change the camera pose. Preserve direct detections, raw PnP, and observation uncertainty.

Write new derived scenes to ignored `data/` and local comparative snapshots to timestamped `report/` directories. Verify changes with relevant unit checks and a fresh raw-input run. Report projection failures and coverage separately from in-sample rigid-fit error.
