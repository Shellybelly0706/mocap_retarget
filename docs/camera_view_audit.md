# Camera view mismatch audit — 14 December 2026

The recorded and simulated views still disagree. The downloaded camera
parameters are identical to the native recording, and rendering conventions
explain less than a pixel of error. The hand-measured marker mount is treated as fixed and authoritative. This
audit does not establish a faulty mount or a physically accurate camera model. **No camera, intrinsic, table, time or body correction was applied.**

## Checked against the actual Neon 3 stream

| Check | Result |
| --- | --- |
| Recording and calibration module serial | 370641 |
| Downloaded camera matrix vs `calibration.bin` | Exactly equal |
| Downloaded eight distortion coefficients vs binary | Exactly equal |
| Native resolution | 1600 × 1200, matching the decoded video |
| Lens model | OpenCV rational8, not the four-coefficient fisheye model |
| Manufacturer scene-to-IMU transform | Matches published −102° X rotation and (0, −1.3, −6.62) mm translation |
| Manufacturer IMU transform drives mounted-camera mode | No; it is used for the separate IMU baseline |
| Earlier analytic frustum/OpenCV check, 12 source poses | Maximum 0.595 px at 640 × 480; software consistency only |
| Actual rendered fiducials plus distortion, 315 cases | Maximum 0.72 px after raster mapping correction; no missing tested points |
| Exact mathematical rectification/distortion round trip | Numerical precision |
| Authoritative source frame timestamps vs native video `.time` | Exact match |

The analytic subpixel result compares two implementations using the same
assumed camera parameters. **It does not compare the simulation with physical
camera ground truth and does not prove the lens calibration is accurate.**

The follow-up test renders actual luminous 3D fiducials with the production
MuJoCo camera, applies the production distortion warp, and measures their image
centroids. It covers 35 positions, three depths and three camera poses (315
rendered cases). The previous mapping had up to 1.47 px error at 640 × 480. Using
the compiled raster camera matrix, including pixel centres and square-pixel
focal geometry, reduces the maximum to 0.72 px. Recording intrinsics, distortion
coefficients and all camera poses remain unchanged. The source K is supplied to
the output warp, and skeleton overlays use the same pixel-centre convention.
This fix is used by normal playback and comparison exports.
A fresh 774-frame raw pipeline run completed at `neon_3_pipeline_v21_raster`.
All 55 saved source/pose/object arrays exactly match the preceding v20 run.
Four camera-model checks, seventeen related pipeline/player checks and a
twelve-frame actual-player inspection passed.

The renderer applies the OpenCV-to-OpenGL axis conversion. Observer orbit changes
only the independent observer camera. Very extreme corner pixels have unstable
calibration inverses or fall outside the rectified render canvas; those remain
unsupported rather than receiving invented rays. The rendered-grid test avoids
these extreme corners and is not a claim of full-sensor physical accuracy.

## Wide angle, fisheye and the supplied lens model

Neon uses a wide-angle lens. A bare pinhole rendering is insufficient. However,
Pupil Labs explicitly documents its calibration as
`[k1, k2, p1, p2, k3, k4, k5, k6]` and uses `cv2.undistort`. This is the OpenCV
eight-coefficient rational radial/tangential model. The pipeline renders pinhole
rays and applies this nonlinear model afterward. These coefficients must not be
reused or truncated into OpenCV's separate four-coefficient fisheye model.

An independent straight-edge check uses real RGB edge samples, without camera
poses or mocap/world coordinates. Factory distortion reduces line-fit RMS on
four table-edge examples from 2.23/2.07/2.53/1.04 native pixels to
0.38/0.35/0.43/0.36 pixels; a wall-edge example improves from 11.48 to 1.40 pixels.
Half-strength and 1.5-strength coefficient probes performed worse on all five
examples. This supports the basic distortion behaviour. It is not a complete
intrinsic calibration or a validation of focal length, optical pose or timing.

## The image disagreement remains before hand fitting

The fixed table tag supplies a separate image check. This audit uses original
AprilTag decodes, not inferred cube tracks or fitted body geometry. Tag4's 5 cm
full print has a 3 cm detector boundary.

| Original-decoded tag check | Native-pixel median | p95 | Frames |
| --- | ---: | ---: | ---: |
| All accepted tag observations | 81.54 | 173.63 | 320 |
| Full measured mount-marker tracking and tag area > 900 px² | 79.48 | 94.55 | 261 |
| Later, low-angular-speed subset of the above | 79.40 | 85.14 | 49 |
| Diagnostic projection with distortion disabled | 143.02 | 292.13 | 320 |

79.4 native pixels is about 31.8 pixels on the 640-wide review canvas. The error
persists in low-motion frames. The measured display projection error is too small to explain that discrepancy.
Low angular speed alone does not exclude camera translation or every timing error. Disabling distortion makes this check
worse; that does not independently prove factory lens accuracy.

Small planar-tag PnP estimates differ from the designated mocap camera by a
median 7.28° in the full-tracking/large-tag subset (p95 8.99°). These are diagnostic
estimates with planar-pose ambiguity and table-reference uncertainty. They are
not replacement camera poses or ground truth.

Raw hand markers also project away from visible balls in example frames. Thus
the hand overlay problem includes an upstream world-to-image disagreement; it
cannot be attributed entirely to SMPL-X's hand approximation. Image association
must be bounded around raw-marker projections and reject unsupported candidates.
The broad contour/blob probe was not accepted as a hand reconstruction.

## Which transform remains uncertain

The current mounted-camera path is:

```text
raw/Motive-reconstructed mount markers
    -> rigid CAD mount pose in Motive world
    -> fixed CAD lens-opening camera reference
    -> recording intrinsics + rational8 distortion
    -> native RGB pixels
```

`assets/neon/geometry.json` explicitly identifies its optical origin as a CAD
lens-opening centre, with no measured optical-centre-to-CAD calibration. The
hand-measured marker geometry remains fixed. A low three-marker rigid-fit
residual verifies agreement with that marker triangle; it does not by itself
validate the complete world-to-RGB projection model.

The binary's scene extrinsic is identity because its scene camera defines that
internal reference. It does not supply a transformation from the custom mocap
marker mount to the optical camera. The user's measured marker mount is authoritative; this observation about the
binary reference is not evidence that the measured mount is wrong.

The table's December 4 reference and any remaining clock disagreement still
need independent checks. Floor tape preserves physical placement but does not
alone certify an unchanged mocap world calibration. However, a table-reference
error cannot itself explain raw hand-marker/RGB disagreement when both the hand
and camera use the same capture world.

A motion-only timing diagnostic has its best correlation at approximately one
frame (−33 ms), 0.712 versus 0.691 at zero shift. This weak peak is not a validated
clock correction and was not applied. None of the audit changes source time.

The remaining discrepancy needs further checks of optical-frame interpretation,
source alignment and physical camera calibration against the fixed measured
mount. This audit does not establish a unique cause. It does not justify fitting
the mount, replacing the mocap trajectory, or claiming the lens is definitely
correct. Any later calibration candidate needs independent evaluation.

## Reproduce

Run inside `mocap_retarget` with `mocap_torch` and a fresh output directory:

```bash
MUJOCO_GL=egl python tests/audit_mounted_camera.py \
  --result data/1210/reconstruction/neon_3_pipeline_v20_verified/scene \
  --output data/1210/reconstruction/NEW_CAMERA_AUDIT
```

The completed run is `data/1210/reconstruction/neon_3_camera_audit_v2_raster`. It records
calibration comparisons, full-sensor rendering checks, original tag observations,
motion diagnostics and source hashes. Source files are hashed before and after;
the designated camera matrices and all reconstruction files remain unchanged.

References: [Pupil Labs camera projection](https://pupil-labs.github.io/pl-camera/latest/),
[Neon distortion model and undistortion](https://docs.pupil-labs.com/alpha-lab/undistort/),
[manufacturer IMU transform](https://docs.pupil-labs.com/alpha-lab/imu-transformations/),
[custom mocap mount calibration](https://github.com/pupil-labs/neon_mocap_localization/),
[MuJoCo camera frustum](https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjvglcamera).
