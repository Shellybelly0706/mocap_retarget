# Project documentation

This project pairs OptiTrack/Motive upper-body motion with Pupil Labs Neon
front-camera video. The supported fitting workflow on `chi` uses GPU PyTorch
SMPL-X, a trained VPoser v2 body prior, Adam and L-BFGS in `mocap_torch`.

Start with the [project README](../README.md) for a quick setup and playback
command. Run all guide commands from the repository root unless stated otherwise.

| Guide | What it covers |
| --- | --- |
| [Environment and assets](environment.md) | Installation, licensed models/weights, CUDA verification and updates |
| [Data and alignment](alignment.md) | Recording folders, timestamps, paired-session exports and clock assumptions |
| [GPU fitting](fitting.md) | Preflight, smoke/full runs, surface layouts, neutral shape, head/IMU constraints and current evidence |
| [Hand reconstruction limitations](hand_reconstruction_limitations.md) | Evidence-based diagnosis of the current hand result and its observation limits |
| [Staged hand reconstruction](staged_hand_reconstruction.md) | Source-anchored 24-component hand-PCA refinement, short-gap evidence and confidence-preserving output |
| [Playback](playback.md) | Native MuJoCo/video windows, Player settings, saved results and previews |
| [Architecture and APIs](architecture.md) | Reusable modules, responsibilities and programmatic entry points |
| [Roadmap and limitations](roadmap.md) | Unmapped hands, calibration, temporal accuracy and collection work |
| [Research papers](papers/README.md) | ARCTIC and OCDM PDFs, sources and citations |

## Reference assets and tools

- [SMPL-X models and marker layouts](../assets/avatar/smplx/README.md).
- [1126 head-marker placement](../assets/avatar/smplx/marker_layout/Zixuan_upper_25/README.md).
- [Neon CAD, camera and IMU reference](../assets/neon/README.md).
- [Neon clock-offset monitor](../src/neon/README.md).
- [Scene backgrounds](../assets/background/README.md).

The fitter remains experimental. Fourteen custom hand markers are unidentified,
head/mount calibration needs improvement, and Motive/Neon clock agreement remains
unverified. Consult the fitting guide and roadmap before interpreting residuals
as motion accuracy.

Keep detailed project guides here and link them from this index. Keep brief
asset-specific provenance beside the assets, and repository instructions in
root `AGENTS.md`. Update relevant guides whenever workflow behavior changes.
