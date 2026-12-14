# chi_testing: isolated table-scene experiment

This branch supports only the fixed table, four tagged cubes, raw Neon camera/IMU,
optional globally aligned raw mocap markers, camera rendering and comparison.
The complete body-fitting/capture project is preserved on branch chi.
Read README.md and tricks.md before changing the pipeline.

Use the existing mocap_torch environment. Reusable code belongs in src/utils;
workflow entrypoints in tests; regression checks in tests/unit.
Preserve raw data, source timestamps, IDs and missing masks. Each paired take must
first use tests/align_recording.py global-time preprocessing. Never silently fit
or apply a motion lag in calibration/reconstruction/replay.

The initial-tag path uses timestamp-matched native Neon quaternions, one frozen
world registration and the manufacturer camera/IMU transform. After the initial
window, table tag detections are annotations only, never pose updates. Raw head
markers can supply translation through fixed initially measured offsets; no
SMPL-X or hardcoded face attachment is needed.

The user also explicitly authorized a separate backward visual reconstruction
and IMU diagnostic: RGB/table geometry estimates full camera pose; the fixed
manufacturer transform converts it to an implied IMU pose. Keep its artifacts
and player label distinct from native-IMU reconstruction. Never silently use
visual rotation as the IMU result. Report tracking gaps and validation scope.

Use recording calibration.bin and rational8 distortion. Compare identical source
frames and pixel canvases. Table is 90x60cm, 85cm high with fixed world reference.
Four cubes are 5/5/7/7cm red/blue/red/blue, tags 0/1/2/3; tag4 is 5cm at the table
corner. All four full printed patterns are nominal 5cm; large-cube prints are centred
on the 7cm white top, leaving 1cm each side. Standard52h13 detector boundary is
3cm (6/10 of the print), never the 7cm cube edge. RGB ratio validation supports
this user clarification; preserve the distinction in geometry and PnP. Holds, support and filtering are estimates, not independent accuracy.

Save fresh derived output in ignored data/ and comparisons in timestamped report/
folders. Do not overwrite historical results. Run relevant unit checks and actual
recording comparisons, report failures honestly; a low fitted table residual
alone is not independent camera or cube accuracy.

## Current camera and cube constraints

The user designates the mocap-based camera pose as ground truth. Preserve its
matrices, timing and camera/IMU geometry exactly; do not fit or visually replace
that pose. The table remained at the same floor-marked placement for 1210.
The hand/contact mask was a historical workaround, not a required input to the
new cube tracker. Use explicit cube-image motion evidence and report ambiguous
reference/occlusion cases. A local image homography may classify object motion,
but must never become a camera pose or hidden world correction. Preserve raw
PnP and prior results, and report remaining real/sim projection failures.

The primary mounted-scene entrypoint is `tests/process_test_scene.py` (raw CSV +
native Neon + explicit initial layout). `run_mounted` automatically includes RGB
fusion and the shared cube-processing stage. Both player and movie export use
processed tracks as the fixed default; there is no tracking checkbox. Saved-result
adapters share the same stage and must rebuild stale derived caches. Verify changes
with a fresh raw-input run, not only by modifying an existing reconstruction.
