# Carrot 1210 estimated-size asset

This directory contains a scale-explicit approximation of the rightmost carrot
seen in aligned Neon frames 349 through 433 of the 1210 session.

## Files

- `carrot_1210_estimated_19cm.glb`: coloured render asset with separate root
  and leaf meshes.
- `carrot_1210_estimated_19cm.obj` and
  `carrot_1210_estimated_19cm.mtl`: portable geometry and materials in metres.
- `CARROT_1210_ESTIMATED_19CM.npz`: pickle-free NumPy mesh archive using the
  SMPL-X core geometry keys `v_template` and `f`, plus vertex colours,
  component/material IDs, units, scale and source-frame metadata.
- `carrot_1210_estimated_19cm_preview.png`: three orthographic preview angles.
- `carrot_1210_reconstruction_report.json`: source hashes, authoritative frame
  IDs, dimensions, colour statistics and limitations.

The coordinate frame is Z-up. The root tip is at `Z=0`; the tallest leaf reaches
`Z=0.190 m`. The estimated orange root is 13.5 cm long with a 3.8 cm maximum
diameter, and the leaf crown extends approximately 6 cm. The conservative
plausible range for the overall tip-to-leaf length is 17--21 cm.

Scale was estimated from the Neon 370641 factory camera calibration, the known
90 x 60 cm tabletop, exposed root silhouettes in aligned frames 389--397 and
cup-rim proximity as a monocular depth anchor. These are image-derived estimates,
not independently surveyed dimensions. The tabletop's curved/notched outline,
occlusion and the moving carrot dominate the remaining uncertainty.

The NPZ follows the official SMPL-X archives' naming convention for canonical
geometry, but it is intentionally **not** a parametric SMPL-X body. A rigid
carrot has no meaningful 55-joint human skeleton, skinning weights, body/hand
priors or human pose and shape blend bases, so those fields are not fabricated.
Load the static mesh safely with:

```python
import numpy as np

with np.load("CARROT_1210_ESTIMATED_19CM.npz", allow_pickle=False) as model:
    vertices_m = model["v_template"]
    triangle_faces = model["f"]
    vertex_rgba = model["vertex_colors"]
```

## Method and limitations

All 85 requested aligned frames are decoded. Neon factory intrinsics and lens
distortion are applied before estimating robust visible colours. The geometry is
a watertight parametric reconstruction constrained by the clearest root
silhouettes: a rounded shoulder, near-axisymmetric taper and slightly blunt tip.
Five thin pointed leaves approximate the partially visible crown.

This is not a static-scene photogrammetric reconstruction. Both the camera and
carrot move, the glove occludes the shoulder and leaves, and the cups hide part
of the root. Hidden surfaces and leaf thickness are therefore explicit shape
priors. See the JSON report before using the asset as measured ground truth.

## Rebuild

From the repository root in the supported environment:

```bash
conda run --no-capture-output -n mocap_torch \
  python tests/reconstruct_carrot_1210.py
```

The workflow reads the authoritative `frame_alignment.csv`; it does not modify
the source video, timestamps or frame mapping.
