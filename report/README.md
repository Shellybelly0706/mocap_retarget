# Local comparison reports

Run reports are saved with each reconstruction in `scene/report.json`, alongside the source-aligned poses and optional comparison movie. For the expected format and root commands, see the [mounted Neon workflow](../docs/mounted_neon.md).

- [Camera raster validation](2026-12-14_12-56-28_CET_camera_raster_validation/README.md) records the verified lens and renderer mapping and the remaining real/sim projection error.
- [Neon 3 IMU and OptiTrack overlap](2026-12-14_13-05-57_CET_neon3_imu_mocap_overlap/neon3-imu-mocap-overlap.png) compares the original orientation estimates.
- [Neon 3 Kalman comparison](2026-12-14_13-42-00_CET_neon3_kalman/neon3-kalman-imu-mocap-overlap.png) plots the current Kalman, OptiTrack + head, and native IMU tracks.

The timestamped snapshots are local generated files. Repository instructions and reproducible commands live in `docs/`.
