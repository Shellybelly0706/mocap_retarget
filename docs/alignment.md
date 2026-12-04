# Recording data and timestamp alignment

[Documentation index](README.md)

Run commands from the repository root in `mocap_torch`.

Import only the `mocap/` and `neon/` recording directories under `data/1126/`;
HHI data is unnecessary for this workflow. Preserve originals.

```bash
python tests/align_recording.py \
  --motive "data/1126/mocap/csv/Take 2026-11-26 11.50.55 AM.csv" \
  --neon data/1126/neon/1 \
  --output data/1126/aligned/recording_1
```

Global timestamp alignment is mandatory preprocessing for every take, before
calibration, reconstruction or replay. Reuse a complete aligned session; use a
fresh directory for a new export.
Do not replace it inside a fitter/viewer with a motion-derived lag. A motion
comparison can flag a timing question, but its optimum is not a measured clock
offset and does not change the authoritative mapping.
Alignment crops to the global timestamp overlap and selects the nearest source
Motive row for each native Neon video frame. It retains original Frame/Time
cells, units and missing observations; it applies no IMU timing correction or
gap filling. The first take has 450 paired frames over 14.971 seconds.

The aligned session contains `front_camera_aligned.mp4`, `mocap_aligned.csv`,
`frame_alignment.csv` and `alignment.json`. The mapping CSV is authoritative.
The source rate metadata in the sampled Motive CSV retains its original meaning.
The largest selected-sample difference in the first take is 4.491 ms, which
measures sample proximity rather than clock synchronization accuracy.

Motive start time is interpreted in `Europe/Berlin`. Agreement between the
Motive computer clock and Neon timestamps remains an unverified assumption.
Neon Time Echo measures Ubuntu minus Companion time; it does not measure the
Motive Windows computer's clock offset. Do not claim sub-millisecond alignment.
