# Pipeline conventions

- Use original Neon timestamps and Motive source rows. Preserve missing masks, labels and source IDs, and check alignment hashes before reconstructing.
- Validate the measured glasses triangle before treating the Motive pose as supported. Head-marker bridges and Kalman results remain identified as estimates. The mounted camera and factory intrinsics are fixed inputs to cube reconstruction.
- Keep the measured table frame when explicitly present. Apply the following cube assumptions only inside the table-cubes-demo pipeline. The two large cubes are 7 cm wide and their centered prints measure 5 cm. `tagStandard52h13` uses a 3 cm detector boundary. Initialize the cubes with the declared layout, then follow image evidence and record uncertain or held poses.
- Export derived data to a fresh directory. Compare matched frames in the same pixel space. Record both observation coverage and reprojection error. Keep recording imagery in ignored local report folders.
- Use the embedded player to compare saved estimates on one source-frame timeline. Displayed skeletons are fitted body and hand poses. Glasses follow the selected camera mode where a coupled glasses trajectory is available.
