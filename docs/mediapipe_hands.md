# Visible-hand MediaPipe experiment

The December 14 test on Neon 3 found **no reliable visual hand evidence and no
demonstrated reconstruction improvement**. A fusion fit was not applied. The
current hand reconstruction and player default remain unchanged.

The recording shows black gloves with reflective marker balls. Fingers are often
hidden by cubes, cropped, or blurred. Domain mismatch and occlusion are plausible
reasons for failure; this experiment does not isolate glove colour as the sole
cause. Lowering a presence threshold does not make inferred landmarks accurate.

## Measured results

All 774 aligned source frames were evaluated with the official float16 version-1
hand task and MediaPipe 0.10.32, on CPU:

| Check | Result |
| --- | --- |
| Standard full-frame Tasks detector, default 0.5 thresholds | 0 detected hand frames |
| Mocap-guided crop eligibility, left / right | 202 / 323 hand-frames |
| Both crop variants with presence >= 0.5, left / right | 0 / 0 |
| Accepted visual evidence at 0.8, crop agreement and 3-frame persistence | 0 / 0 |
| Best minimum presence across the two crop variants, left / right | 0.276 / 0.190 |
| Official bare-hand positive control | Both hands detected |
| Guided landmark-model presence on control hands | 0.989 / 0.977 |
| Guided vs Tasks control landmark difference | Mean 3.92 / 3.61 native pixels |

A separate probe on 14 frames with a more permissive 0.35 palm-detection threshold
and three image crops returned one isolated candidate. It was not reliable visual
evidence. A diagnostic check on 12 representative hand/frame pairs tested four
crop sizes (1.2, 1.6, 1.9, 2.2) with raw and CLAHE luminance. The maximum individual
presence was 0.596; none provided a robust high-confidence correction. These
diagnostic variants are not a reconstructed hand layer.

The full evaluation is saved locally in
`data/1210/reconstruction/neon_3_mediapipe_v3_eval/evaluation.json`. The source scene
NPZ, scene report and body cache are hashed before and after processing. Neither
the camera, cube motion, body fit, source masks nor source timestamps are edited.
No fitted lag or camera correction is used.

## Reproduce the evaluation

From the project root, using the existing `mocap_torch` interpreter:

```text
python -m venv data/dependencies/mediapipe_env
data/dependencies/mediapipe_env/bin/python -m pip install -r requirements-mediapipe.txt
python tests/download_mediapipe_hand_model.py
python tests/evaluate_mediapipe_hands.py \
  --scene data/1210/reconstruction/neon_3_pipeline_v20_verified/scene \
  --mp-python data/dependencies/mediapipe_env/bin/python \
  --model data/dependencies/mediapipe/hand_landmarker.task \
  --output data/1210/reconstruction/NEW_HAND_EVIDENCE_RUN
```

On Windows the venv interpreter is
`data/dependencies/mediapipe_env/Scripts/python.exe`. The separate environment
avoids upgrading the fitter's NumPy/OpenCV. No raw recording is uploaded.
The downloader verifies the exact model SHA-256 before use. Model files and the
temporary environment remain ignored; code, dependency pins and instructions are
tracked on `chi_testing`.

The workflow generates timestamp-matched mocap hand projection hints, launches
`tests/extract_mediapipe_hands.py` in the MediaPipe environment, and reports
evidence availability. It does **not** implement or claim a completed fusion
optimizer. Such a fit should only follow a successful evidence evaluation.

## Visibility and confidence policy

The standard detector runs independently on each original full image. The guided
variant bypasses palm detection but uses the same official landmark model. Mocap
supplies crop location, size and rotation only. Two crop sizes must independently
pass presence, image bounds, wrist proximity and landmark agreement checks.
At least three consecutive observed frames are required, without filling gaps.
Out-of-view or rejected observations stay NaN, with explicit rejection reasons.

Presence and handedness scores are different quantities. Handedness is not a
confidence score for each landmark. A model can predict hidden fingers even on
a detected hand; those coordinates must not be described as measured visible
landmarks or mocap ground truth. The local monocular "world" output has no direct
registration to the Motive world and must never reposition the camera or wrist.

The reference policy for a future successful fusion is to retain mocap global
wrist/arm placement, calibrated hand scale and source timing; use reliable visual
evidence only for articulation with mocap and anatomical constraints; and retain
the original fit exactly where visual evidence is missing. Fitting error to
MediaPipe's own predictions would not independently establish better accuracy.

References: [official hand task](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python),
[versioned model preprocessing and output contract](https://github.com/google-ai-edge/mediapipe/blob/v0.10.32/mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarks_detector_graph.cc),
[official positive-control notebook](https://github.com/googlesamples/mediapipe/blob/main/examples/hand_landmarker/python/hand_landmarker.ipynb).
