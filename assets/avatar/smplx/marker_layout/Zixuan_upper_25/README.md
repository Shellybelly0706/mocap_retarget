# 1126 upper-body layout with verified head placement

The 22 non-head assignments are copied unchanged from `Zekun_upper_25`.
The user confirmed on 2026-12-01 that HeadTop is on the crown, HeadSide is
on the anatomical right side of the scalp, and HeadFront is centered on
the forehead at the hairline, on the sagittal midline.

Head vertices are neutral-model initialization points derived from those
regions, not manually measured subject positions. The PyTorch fitter restricts
calibration to the corresponding scalp regions and projects HeadFront onto
the exact canonical X=0 mesh intersection. Shape calibration penalizes lateral
deviation; the final projection uses the calibrated shape before it is frozen.
Hairline height remains estimated from the marker observations within a high
forehead band (50–80% of the eye-to-crown span) because SMPL-X does not contain a measured hairline landmark.

These priors apply to the 1126 recording. The older layout remains unchanged.
The 14 custom hand markers are still excluded; no identities are inferred.

The native Neon IMU gravity reference now supplies the default head pitch/roll
baseline, using nominal worn axes without learning a tilt offset from the fitted
head. The body uses fixed neutral mean shape unless `--fit-shape` is requested.
