# Camera view mismatch audit — 14 December 2026

The recorded and simulated views still disagree. The downloaded camera
parameters are identical to the native recording, and rendering conventions
explain less than a pixel of error. The fixed marker-mount-to-optical-camera
reference is a stronger suspect, but its physical error is not proven by this
audit alone. **No camera, intrinsic, table, time or body correction was applied.**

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
| Compiled MuJoCo projection vs OpenCV, full-sensor ray grid, 12 source poses | Maximum 0.595 px on the 640 × 480 raw pixel canvas |
| Exact mathematical rectification/distortion round trip | Numerical precision |
| Authoritative source frame timestamps vs native video `.time` | Exact match |

Classic MuJoCo's square-pixel rendering leaves a small difference when the
rectified fx/fy differ. It is far too small to explain the observed displacement.
The renderer applies the expected OpenCV-to-OpenGL axis conversion, and the same
per-recording lens model is applied to the comparison. Observer orbit changes
only the independent observer camera.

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
persists in low-motion frames. A small display projection error or a slight lag
cannot explain that entire discrepancy. Disabling distortion makes this check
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
physical marker holder's attachment to the glasses is also represented by CAD
placement. A low three-marker rigid-fit residual only verifies the marker
triangle; it cannot validate this optical reference or the real clamp attachment.

The binary's scene extrinsic is identity because its scene camera defines that
internal reference. It does not supply a transformation from the custom mocap
marker mount to the optical camera. No measured transform for that physical
mount was found in the local project or Downloads assets.

The table's December 4 reference and any remaining clock disagreement still
need independent checks. Floor tape preserves physical placement but does not
alone certify an unchanged mocap world calibration. However, a table-reference
error cannot itself explain raw hand-marker/RGB disagreement when both the hand
and camera use the same capture world.

A motion-only timing diagnostic has its best correlation at approximately one
frame (−33 ms), 0.712 versus 0.691 at zero shift. This weak peak is not a validated
clock correction and was not applied. None of the audit changes source time.

To resolve the optical reference confidently, use a measured marker-to-camera
transform or a dedicated tracked-target calibration capture for this physical
mount, with an independent evaluation interval. Pupil Labs documents this
custom-mount workflow. A visually fitted correction must remain a separate
candidate until validated and explicitly adopted.

## Reproduce

Run inside `mocap_retarget` with `mocap_torch` and a fresh output directory:

```bash
MUJOCO_GL=egl python tests/audit_mounted_camera.py \
  --result data/1210/reconstruction/neon_3_pipeline_v20_verified/scene \
  --output data/1210/reconstruction/NEW_CAMERA_AUDIT
```

The completed run is `data/1210/reconstruction/neon_3_camera_audit_v1`. It records
calibration comparisons, full-sensor rendering checks, original tag observations,
motion diagnostics and source hashes. Source files are hashed before and after;
the designated camera matrices and all reconstruction files remain unchanged.

References: [Pupil Labs camera projection](https://pupil-labs.github.io/pl-camera/latest/),
[manufacturer IMU transform](https://docs.pupil-labs.com/alpha-lab/imu-transformations/),
[custom mocap mount calibration](https://github.com/pupil-labs/neon_mocap_localization/),
[MuJoCo camera frustum](https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjvglcamera).
