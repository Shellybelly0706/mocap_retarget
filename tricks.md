# Test scene rules for chi_testing

## Preprocessing
> Preserve raw recordings and use global timestamps for every paired take.

Run tests/align_recording.py before calibration. Neon .time UTC is canonical;
Motive Capture Start Time (Europe/Berlin converted to UTC) + original row Time
provides mocap global time. Use nearest native rows, preserve source identities,
missing values and the authoritative frame_alignment.csv. Motion lag diagnostics
do not replace this mapping. Never equate recorder starts.

## Initial registration
> Estimate one world registration from the initial table tag observations.

Use the recording's camera calibration and full rational distortion, both IPPE
candidates, refined reprojection, physical above-table camera and known tag4
orientation. Pair each image with its native IMU quaternion by timestamp; head
motion during initialization is allowed. Freeze the resulting world rotation.
Fixed camera/IMU geometry is manufacturer nominal, not a measured worn mount.
Later tag4 detections are display-only. Paired translation comes from raw marker
XYZ and constant initial marker offsets. Neon-only translation needs vision.

## Backward diagnostic, separately authorized
> Estimate camera pose from RGB and the fixed table, then infer IMU pose.

Use table outline geometry and conservative plane feature tracking. Convert by
the fixed camera/IMU transform and compare rotation over time against native IMU.
A changing difference indicates inconsistency but does not establish a hardware
fault or magnetic cause. Table-fit residual is not independent accuracy. Keep
visual and native-IMU result arrays and replay choices explicitly distinct.

## Objects
> There are always four physical cubes: IDs 0/1/2/3 are small red/blue, large red/blue.

Cube edges are 5/5/7/7cm; all full printed patterns are nominal 5cm. The large
cubes have centred prints and 1cm white face margin on each side. Validate scale
from perspective-normalized RGB face/print ratios, independently of camera pose
or a tabletop support correction. tagStandard52h13 detector boundary is 6/10
of the full print, hence 3cm for every cube. Table tag4 is a 5cm print. Keep raw PnP separately;
resolve tagged-face-down solutions, allow lifted/tilted cubes, record holds and
support corrections. No unseen motion is measured by a hold. Full physics/contact
reconstruction and hidden motion remain uncertain.

## Comparison and replay
> Render at the recorded camera pose and lens model, aligned with the real frame.

Use raw-distorted versus raw-distorted or rectified versus rectified. Keep view
sizes equal. Show failure frames as well as startup. Preserve source IDs, indicate
estimated/held/missing data. Record table metric coverage and separate fit residual
from held-out evidence. Raw markers start visible; SMPL-X is omitted on this branch.

Historical full-project rules and audit remain on chi at c4a627c. The initial paired
results failed badly (about 46 degrees orientation discrepancy at take1 row194).
This branch reruns the experiment from raw video/IMU, preserves global timing,
and investigates rather than hides that disagreement.

## 1210 mounted-glasses extension (explicitly requested)
> Keep mounted-mocap, native-IMU and visual pose sources distinct.

The user requested SMPL-X and glasses together on 2026-12-10. Fit the glasses
from active CAD mount IDs 1/2/4, using the recorded three-marker tracking and
fixed mounting coordinates. Do not attach them to a fitted face. Motive's
reconstructed Rigid Body Marker positions are not direct Marker observations;
preserve both arrays, missing masks and geometry rejections. Body fitting uses
exact globally aligned source rows, with one measured C3D-to-CSV world transform.
Do not transfer another participant's hairline/scalp constraint automatically.
See docs/mounted_neon.md for source pairing, the FED/CBA target grid and limits.

## Replay motion filtering
> Keep missing cubes fixed in world coordinates; never attach a held cube to the camera.

Smooth motion is a causal display layer, precomputed from original timestamps so
seeking is deterministic. Use SE(3) position/rotation interpolation, confirm large
jumps, reject weak/clipped tags and large support corrections. Hold the accepted
WORLD target on missing observations; finish easing to it rather than freezing
halfway. Reacquisition advances using one frame's dt and its confirmation survives
short missed-detection gaps. Image-validated fusion reports support uncertainty
without automatically discarding a visible cube for seconds.
Do not extrapolate hidden cube motion. Reapply oriented-box support after filtering
without forcing lifted cubes onto the surface. Keep native camera rotation exact
in IMU mode. Provide the raw toggle and disclose smoothing lag; do not report the
smoothed view as improved measurement accuracy or alter alignment timestamps.

## Tag/RGB observation fusion
> A missed decode is not necessarily a missing visible object.

Anchor IDs with real decodes, then track the tag image patch with bidirectional
flow, homography inliers and appearance correlation. Record RGB tracks separately
from decodes; stop on occlusion, image exit or inconsistent appearance. Never infer
IDs by colour alone. Apply the smoothed camera correction only to current object
observations, never to missing objects' accepted world targets. Validate reported
failure frames and the last frames, not just average smoothness. Partial table
silhouettes can admit wrong 3D camera poses despite low image residual: do not
promote them to ground truth without additional constraints and validation.

## Offline contact reconstruction
> Untouched objects have one constant tabletop pose; noisy image depth must not make them hover.

Use tag/RGB observations plus an explicitly labelled hand proximity estimate to
separate rest, handling, settling and uncertain occlusion. Remove cube silhouettes
from glove/skin masks; require persistence before state changes. Do not equate
nearby hands with measured contact forces. Resting intervals are upright and fixed
in world coordinates. Fit support XY/yaw from multiple observations, preferring
full table-outline camera anchors. Correct depth along the camera centre ray to
the known cube-centre height plane, not by changing only Z. State clearly that
this offline fit uses later observations in the interval.

Preserve lifts/tilts while handling. In this placement task, release is not a throw:
use upright placement, gravity/contact settling and a fitted support constraint.
Sleep at contact. Freeze occluded uncertain motion rather than making it follow
the camera. Keep source arrays untouched and provide a contact-prior toggle.
Check actual real/sim frames and the ending: gravity alone can freeze bad XY or
make noisy rotations topple cubes incorrectly. Report remaining camera mismatch
separately. Physical plausibility is not independent geometric accuracy.

## Player layout and readability (2026-12-14)

Open in a normal window smaller than the desktop. Keep controls at their natural
height and give extra resize space to the three equal camera panels. Use readable
fonts, a consistent visual theme and short labelled status rows for playback,
glasses/camera tracking, cubes, hands and smoothing. Separate mouse controls from
keyboard shortcuts. Preserve uncertainty and gap labels without a dense diagnostic
line or a large empty area below the controls.

## Fixed mocap camera and cube reconstruction (2026-12-14)

The user designates the mocap camera poses as ground truth. Preserve every
camera matrix, original timestamp, camera/IMU extrinsic and intrinsic exactly.
Do not fit, smooth, shift or visually replace that camera to improve agreement.
The table is unchanged between 1204 and 1210, with its placement marked on the
floor; keep the existing world table transform.

The hand/contact mask was a historical workaround for flying cubes, not measured
contact and not required for the revised object tracker. Use direct image evidence
of cube motion, explicit observation uncertainty and rigid-object/support models.
For the sequential placement experiment, two agreeing other cube tags can provide
a local image reference. Such a homography tests object motion only; never convert
it into a camera pose or a hidden world correction. Keep original PnP, masks and
legacy caches separately inspectable. Missing evidence is held and labelled, never
claimed as observed stationary motion. Initial layouts and supported placements
remain priors/estimates; validate later frames and report remaining pixel errors.

## Integrated processing and default replay (2026-12-14)

Changes to object reconstruction belong in the raw mounted-scene processing
pipeline, not only a saved-result adapter. Normal processing must automatically
run detection, RGB fusion, PnP, tracking, validation and export after global-time
alignment and the established camera policy. Share these stages with adapters
and invalidate stale derived caches when inputs change. The optional fitted body
is display-only for scene processing.

Processed cube tracks are the player and comparison-export default, without an
object-tracking checkbox. Preserve raw measurements for analysis. Do not repair
poses inside playback. Rebuilding the camera from the same raw inputs can differ
by floating-point roundoff; object processing itself must preserve its camera
input byte-for-byte, with no calibration, timing or pose adjustment.


## Visual hand evidence (2026-12-14)

Only use image hand constraints when the hand is in view and inference passes
confidence, crop consistency and identity checks. Rejected/missing observations
remain missing; preserve the mocap fit rather than extending a visual correction
through occlusion. MediaPipe presence is different from handedness confidence,
and its monocular world landmarks are not registered Motive coordinates.
The full Neon 3 MediaPipe trial returned no reliable evidence on the black
marker gloves; no fusion optimizer or new default is justified by that trial.
Run the readiness evaluation and positive control before claiming improvement.
