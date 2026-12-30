# Pipeline conventions

- Use original Neon timestamps and Motive source rows. Preserve missing masks, labels and source IDs, and check alignment hashes before reconstructing.
- Validate the measured glasses triangle before treating the Motive pose as supported. Head-marker bridges and Kalman results remain identified as estimates. The head-driven calibrated camera and factory intrinsics are fixed inputs to cube reconstruction.
- Keep the measured table frame when explicitly present. Apply the following cube assumptions only inside the table-cubes-demo pipeline. The two large cubes are 7 cm wide and their centered prints measure 5 cm. `tagStandard52h13` uses a 3 cm detector boundary. Initialize the cubes with the declared layout, then follow image evidence and record uncertain or held poses.
- Export derived data to a fresh directory. Compare matched frames in the same pixel space. Record both observation coverage and reprojection error. Keep recording imagery in ignored local report folders.
- Use the embedded player to compare saved estimates on one source-frame timeline. Displayed skeletons are fitted body and hand poses. The simulated camera and glasses always follow the saved vision calibration.

## Standard reconstruction and review • 2026-12-30

Use this baseline for paired recordings with a body fit. The general and cube pipelines share the same calibration and human fitting stages. [README.md](README.md) lists the commands. [AGENTS.md](AGENTS.md) summarizes the rules for future changes.

| Step | Evidence to keep | Decision and reason |
| --- | --- | --- |
| Align | Original CSV, C3D, video, `.time`, IMU, masks, source IDs and `frame_alignment.csv` | Pair on global time. Recorder starts can differ and the wearer may already be moving. |
| Register | Reviewed glove points, separate check frames, head geometry and the fixed transform for this take | Each wearer and each reseating can change the fit. Estimate once per take and freeze it. |
| Fit | Initial body, glasses-guided head, subject shape and marker attachments, staged hands and arm refinement | The initial body supplies anatomy. Both refinements need the **same calibrated glasses trajectory**. |
| Export | Fitted mesh, calibrated glasses and camera, source trajectories, masks, reports and comparison | Save the calibration with the scene so later preprocessing cannot silently move the glasses away from the face. |
| Review | Source-frame overlay, coverage, fit checks and any independent landmarks | Quantify agreement in the real camera view. Keep accuracy claims tied to the evidence used. |

### Time, coordinates and marker identity

Use the native Neon video timestamp in UTC nanoseconds. Convert Motive Capture Start Time using the capture timezone (Europe/Berlin for 1210), add source row time and choose the nearest native row in the overlap. Preserve each selected ID, unit and gap. Read C3D on those rows and verify a single rigid C3D-to-CSV world registration against common observed labels. IMU sampling uses the same video times. Never estimate or apply a motion lag. Small nearest-row differences cannot certify clock agreement.

An aligned row index, a native Neon frame ID and a Motive source row have different meanings. Validate random-access video seeks against native presentation times or decode sequentially. Overlay only matching pixels at the same resolution, either both raw-distorted or both rectified. Keep actual marker XYZ and validity masks unchanged even when a derived association is corrected.

### What gets calibrated

Use metres and column vectors. `T_A_from_B` takes a point in B into A. `H` is the tracked head-marker frame, `G` the Neon CAD glasses frame, `C` the OpenCV scene camera and `W` the Motive world. The fitted SMPL-X head joint has its own origin.

```text
T_W_from_G(t) = T_W_from_H(t) @ T_H_from_G
T_W_from_C(t) = T_W_from_G(t) @ T_G_from_C
```

1. Build `H` at HeadTop with +X toward HeadFront and HeadSide in the positive-Y half-plane. Recompute this world pose each frame. Reject missing, degenerate or severely distorted triangles.
2. Use the reviewed raw glove XYZ and the matching distorted native pixels from several selected frames. Convert each XYZ into the head frame at that timestamp. Even when the hand moves, this supplies correspondences for a single camera expressed in H. Initialize with SQPnP. Use a robust reprojection loss with a scale of 6 native pixels on the fit split. Reject implausible geometry, points behind the camera and failed held-out checks. See `src/preprocessing/vision_calibration.py`.
3. Convert the solved camera to the glasses using `T_H_from_G = T_H_from_C @ inverse(T_G_from_C)`. Freeze that transform. The head markers alone track motion without determining where the optical centre sits. The glove observations constrain this unknown offset and orientation without any table or tag. No optical parameters or timestamps change.
4. Save `calibrated_glasses` and `calibrated_camera`. Compare head edge lengths with the median over valid triangles throughout the take. Flag deviations above 4 mm and reduce head weight to 0.25. Invalid triangles have no target and zero weight. Existing `wear_*` array names remain for archive compatibility. Registration rows identify the reviewed fit views. IMU reference rows are separate. Missing vision calibration must stop replay, head fitting and object tracking. Never substitute the mount trajectory.

### Why use a fixed visual registration

1210/3 used source frames 512 and 883 for fitting and 542, 601 and 777 for checking. We scored 294 of 774 frames with a detected table outline at 640 × 480. The median four-corner error fell from 42.76 px with Kalman to 6.41 px with `vision_calibration` (85% lower). The calibrated camera improved 291 of those frames. P95 fell from 114.15 px to 49.72 px.

For comparison, median error was 16.88 px when IMU drove orientation after glove calibration, 11.00 px for a rigid solve using Tag 4 alone and 17.58 px for Tag 4 with IMU orientation. The glove solution uses neither table nor glasses markers. This test favors a rigid head transform for table projection on this take. It does not establish accuracy on all tasks. Hand pixel errors and table errors use different image sizes. The reviewed points use projection-assisted identities, so inspect mismatches and keep a separate check split. The workflow does not automatically label new videos.

Rigidity within a take is an assumption. Changes in head-marker spacing can arise from marker movement, tracking or association errors. The frame can also move rigidly relative to the skull. These observations alone cannot establish that the glasses slipped. A CAD or mounting bias shared by all observations can survive a perfect head-local fit. Consistent camera error needs independent image evidence to diagnose.

### Offline IMU and Kalman diagnostics

Check all timestamps before selecting the earliest 30 reliable direct observations for the native IMU world rotation. Save the selected rows and corresponding source IDs. Exclude exactly those rows from IMU versus mocap summary statistics. The translation still comes from the mounted reference. If reference streams are missing, omit those diagnostics. They cannot change the primary trajectory.

The Kalman filter starts from the first accepted direct pose. Apply inverse gyro increments in reverse order to the prefix, then keep one copy of the anchor and a forward pass for the remainder. For rejected observations estimate the lever arm from all trusted direct mounts in head coordinates and use the head estimate with lower weight. A single global correction extrapolated from the boundary can create large translation errors as the wearer moves. Preserve the original mocap and its original cube observations independently. On 1210/3, the first 29 direct samples within the opening 30 rows fail the head-local check. The first accepted sample is Neon 286. Use measured gates for every take, never a hard-coded startup duration.

### What a successful image test actually demonstrates

The tracked head triangle is a sensor input. The SMPL-X head is an output. Freeze the glasses in world space before fitting either the head or subject shape. The camera projection of a fixed table corner depends only on the world table pose, the world camera pose and the lens. Fitting the face cannot move that corner.

Two tests used different quantities in December 2026. **Head registration** estimated `T_H_from_G` from markers. The optional **image rotation** changed the orientation in `T_G_from_C` using reviewed raw glove correspondences. Both produced identical `T_W_from_G` arrays and camera centres on 1210. Image rotation gave the larger improvement in the table projection experiment. Do not attribute that gain to the marker-only baseline or confuse the projected error of a small table tag with the error of the full table outline.

The earlier mount-initialized method fitted one rigid correction in the nominal glasses frame. It used a 4 mm translation prior per loss scale. The default vision solve has no mount initialization or mount-relative translation prior. On 1210/3 the fit uses glove observations at native frames 512 and 883. Frames 542, 601 and 777 check the fit. Table corners play no role in the solve. The resulting world glasses supervise both anatomical refinements. A subsequent change to these targets requires another fit. The earlier camera-only ray correction is historical.

### Why the head follows the glasses

`body` supplies initial shape and pose. In `body_glasses`, transform the calibrated **glasses** pose into the fit frame and constrain head axes, nasal bridge and eye position. Using the optical camera centre here would add the camera-to-frame offset. Use the same targets in `body_shape` while refining shape and skin-marker attachments. A later unconstrained shape pass can undo head alignment. Fit hands from that refined result and refine arms and wrists. Keep the final head on the same timeline. The body cannot move the calibrated camera.

The brow reference, nominal 14 mm forward clearance at the nose and anatomical eye targets are model assumptions. The eye midpoint residual measures agreement with a fitted constraint. The gaze ring marks a viewing direction. Neither establishes optical calibration or contact. For 1210 the 10 mm standoff predicts a marker centre along a skin normal. Never shift measured XYZ by that distance or use it as a contact threshold. Keep short-gap estimates, wrist associations and the explicit hand map distinguishable from direct observations. The reconstructed action can serve as a prior even where individual fingertips are uncertain.

### Scene scope and review

- Use the registered general scenes for `1210/2` (cups and carrots), `1210/4` (paper) and `1210/5` (bag). Asset motion, annotations and imposed folds remain estimates. Check `assets/recordings.json` before transferring a layout to a new wearer. The unpaired Neon take `1210/1` has no corresponding Motive CSV.
- Only `1210/3 --pipeline table-cubes-demo --kalman-fusion` uses the fixed four-cube assumptions here. Keep the measured table in its registered world pose. Distinguish physical edge, full print and detector boundary. Preserve decoded IDs, RGB tracking, raw PnP, holds and uncertainty separately. Image evidence may update object tracks. It cannot move the reference camera or the table. An occluded hold supplies no evidence of stationary motion. Hand proximity cannot establish a grasp.
- New fits automatically load the reviewed glove observations. `--vision-calibration` runs the estimator independently for inspection. Changing the calibration requires refitting the head, shape, hands and exports. Refreshing the scene cannot refit anatomy. An explicit profile must match the embedded trajectory and masks. Reconstruct older scenes without vision calibration. The player and exported movies use only `vision_calibration`. Switching camera trajectories would separate the displayed glasses from the fitted head. Keep sensor comparisons in offline reports. The 10 mm fingertip offset remains part of fitting and numerical verification only.
- Run `./visualize.sh 1210/3 --check-fit` and `./visualize.sh 1210/3 --camera-pose vision_calibration`. Select **Real/sim overlay**. Compare real and simulated views at the same native frames. Include turns, dropouts, close interactions and the end. First inspect static world landmarks, then observed hand markers, then the fitted mesh. A common shift of multiple landmarks suggests a camera or world registration issue. An isolated projecting marker warrants checking its raw 3-D neighbours, visibility and identity before changing the camera.
- Example for regression review on `1210/5`, aligned rows 1318, 1503 and 1665 correspond to Neon frames 1517, 1702 and 1864. At 1665 the point labelled 10 projects over an object. Its track was missing at 1664. Occlusion or reassignment is plausible and the true identity is unresolved. Exclude ambiguous correspondences from independent calibration evidence. Never snap them to an expected fingertip in the raw data.
- Report validation coverage and residual distributions separately. The demo scores the four-corner mean error per valid rectified frame, then summarizes across frames. Report how many frames were measured and their errors without assigning a pass or fail from a fixed pixel threshold. A low fitting loss or a visually smoother overlay cannot certify real2sim accuracy. Report failures even when every fit check passes.

### Historical design notes

The older design records remain available with `git show c4a627c:tricks.md` (1204 capture, coordinate conventions and audit) and `git show f9ccc25:tricks.md` (mounted glasses, tag/RGB fusion, holds and replay). The earlier initial-window IMU registration, visual diagnostics and contact-based object experiments each have their own scope. Use the current screened per-take registration for new paired human fits. Preserve original observations when testing an alternative.
