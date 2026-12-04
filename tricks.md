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

Edges and confirmed printed extents are 5/5/7/7cm. tagStandard52h13 detector boundary
is 6/10 of the full print. Table tag4 is a 5cm print. Keep raw PnP separately;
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
