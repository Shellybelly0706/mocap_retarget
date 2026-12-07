# Why the current hand reconstruction is unreliable

[Documentation index](README.md)

## Scope

This diagnosis concerns the preserved 1,801-frame historical hand-enabled fit
for the first 1126 recording:

```text
data/1126/reconstruction/recording_1/full_hands/
```

That result was produced by the retired legacy MoSh++ workflow with SMPL-X. It
is not a run of the current supported PyTorch fitter. The current fitter excludes
the fourteen unresolved custom hand tracks by default; its optional finger path
requires explicit finger groups and currently has only a mean-pose penalty.

The conclusion is that finger optimization did run in the historical result,
but most finger joint rotations are not sufficiently observed to be treated as
measured motion. The dominant problem is missing and sparse marker evidence,
not the absence of an optimization switch.

## Historical optimization parameterization

The historical report records:

```text
optimize_fingers = true
dof_per_hand = 24
use_hands_mean = true
```

SMPL-X represents fifteen joints per hand, excluding the wrist. Each joint has
a three-dimensional axis-angle rotation, so a full hand pose has 45 values. The
legacy fit optimized 24 PCA coordinates per hand and expanded them to 45 joint
rotation values:

\[
z_h \in \mathbb{R}^{24}, \qquad
\theta_h = \mu_h + B_h z_h, \qquad
\theta_h \in \mathbb{R}^{45}.
\]

The PCA coordinates are correlated motion directions learned from hand-pose
data. They are not individually named anatomical degrees of freedom: changing
one coordinate may rotate multiple joints and multiple fingers. Both hands
therefore contributed 48 optimized PCA coordinates, while the saved
`pose_hand` array contains the expanded 90 axis-angle values.

PCA reduces the unconstrained 45-dimensional space, but it does not add missing
measurements. When marker evidence is weak, the hand mean, PCA prior and temporal
term decide which of many possible joint configurations is returned.

## Marker coverage

The fourteen custom tracks contain 25,214 possible frame/marker samples. Of
these, 6,819 are missing, or 27.0%. Missingness is concentrated on the distal
finger tracks rather than distributed uniformly.

| Semantic candidate | Raw label | Valid frames | Coverage |
| --- | --- | ---: | ---: |
| right hand/palm | CustomMarker1 | 1,758 | 97.6% |
| right thumb root | CustomMarker7 | 1,638 | 90.9% |
| right thumb | CustomMarker10 | 1,446 | 80.3% |
| right index | CustomMarker11 | 1,094 | 60.7% |
| right middle | CustomMarker12 | 1,095 | 60.8% |
| right ring | CustomMarker13 | 1,194 | 66.3% |
| right pinky | CustomMarker14 | 783 | 43.5% |
| left hand/palm | CustomMarker3 | 1,548 | 86.0% |
| left thumb root | CustomMarker6 | 1,791 | 99.4% |
| left thumb | CustomMarker4 | 1,690 | 93.8% |
| left index | CustomMarker5 | 973 | 54.0% |
| left middle | CustomMarker8 | 1,340 | 74.4% |
| left ring | CustomMarker2 | 1,219 | 67.7% |
| left pinky | CustomMarker9 | 826 | 45.9% |

The later cleanup confidence test additionally rejects large marker jumps and
requires both root and distal tracks for each thumb. Under that operational
definition:

| Finger | Reliable frames | Reliable rate |
| --- | ---: | ---: |
| left thumb | 1,666 | 92.5% |
| left index | 964 | 53.5% |
| left middle | 1,328 | 73.7% |
| left ring | 1,190 | 66.1% |
| left pinky | 814 | 45.2% |
| right thumb | 1,386 | 77.0% |
| right index | 1,086 | 60.3% |
| right middle | 1,095 | 60.8% |
| right ring | 1,188 | 66.0% |
| right pinky | 777 | 43.1% |

Only 90 of 1,801 frames, or 5.0%, have all ten fingers reliable at once. A frame
has an average of 6.38 reliable fingers. The reported 1,711 imputed frames mean
that at least one finger is unsupported in those frames; they do not mean that
both entire hands are wrong in every one of those frames.

## The inverse problem is underconstrained even when a marker is visible

Each hand has seven custom markers, so there are at most 21 scalar position
observations for 24 hand PCA coordinates. The effective hand-pose information
is lower still:

- the hand/palm marker mainly constrains global hand placement rather than the
  distribution of finger joint rotations;
- each non-thumb finger has only one candidate marker;
- a single 3-D point cannot determine how rotation is divided among three
  finger joints or determine every axial rotation;
- marker positions are coupled to wrist/body pose, shape and surface attachment;
- missing markers remove another three residual components at a time.

For example, the same index marker position can be produced by more MCP flexion
and less PIP flexion, the reverse allocation, or a combination with lateral
rotation. A low marker residual therefore does not uniquely identify the true
internal joint angles.

## Observed hand markers also have larger fitting residuals

Comparing the historical result's `markers_obs` and `markers_sim` arrays gives:

| Marker group | Median | Mean | 95th percentile |
| --- | ---: | ---: | ---: |
| fourteen custom hand markers | 14.1 mm | 17.2 mm | 46.9 mm |
| body markers | 7.9 mm | 10.2 mm | 25.6 mm |

Several observed finger tracks are particularly difficult:

| Candidate | Median residual | 95th percentile |
| --- | ---: | ---: |
| left index | 20.4 mm | 70.7 mm |
| left middle | 21.4 mm | 51.6 mm |
| right index | 17.9 mm | 51.9 mm |
| right middle | 18.1 mm | 42.4 mm |

These are residuals against a term used by the optimizer, not held-out accuracy
measurements. They cannot establish reconstruction accuracy. They do show that
the fit often could not satisfy the visible hand tracks as closely as the body
tracks while also satisfying its pose, attachment and temporal terms.

## Marker identity and attachment remain provisional

The expanded historical layout assigns the custom tracks to candidate hand and
finger identities using whole-sequence proximity and trajectory topology. Its
own status is:

```text
trajectory-inferred; inspect a fresh Stage-I calibration before accepting a
full Stage-II fit
```

Consequently, the semantic names in the tables above are candidate assignments,
not independently verified anatomical identities. A wrong identity or surface
attachment creates a systematic error: the optimizer can rotate a finger into
an incorrect pose to compensate for a marker assigned to the wrong location.
Low training residual alone cannot validate that correspondence.

## Prior excursions and temporal instability

The conservative cleanup report provides further evidence that the historical
solution was relying heavily on the hand prior:

- at least one hand PCA coefficient was constrained in 1,329 of 1,801 frames;
- the largest absolute coefficient before limiting was 7.35 on the left and
  8.06 on the right, compared with the cleanup limit of 3;
- 1,474 of 43,224 left-hand coefficients and 2,528 of 43,224 right-hand
  coefficients were clipped;
- after marker-aware repair and initial filtering, 112 frames still contained
  finger transitions exceeding the 8-degree-per-frame guard threshold.

The limit of 3 is a post-processing plausibility choice, not independent ground
truth. These statistics nevertheless show that missing observations allowed
large latent excursions and solution changes. Returning a finger toward the
mean or interpolating it makes playback more stable but does not recover the
unobserved motion.

The cleanup report's `modified_frame_count = 1801` must not be interpreted as
1,801 independently detected bad frames: zero-phase filtering changes numeric
values in every frame. The more relevant confidence counts are the per-finger
visibility/jump masks, prior constraint mask and pose-outlier mask.

## Missing physical constraints

The historical marker fit used marker residuals, hand/body priors and temporal
regularization. It did not use reliable object trajectories to constrain
contact, nor did it validate:

- fingertip-to-object contact;
- self-contact or hand-object penetration;
- anatomical joint limits;
- joint-angle allocation along a finger;
- held-out hand markers or independently measured joint angles.

The later `pinch` and `grasp` semantic layer is a bounded visualization-oriented
soft constraint. It may make an action look more plausible, but agreement with
that constraint is not evidence that the recovered finger motion is correct.

## Why manual completion is not a suitable remedy for this take

The gaps comprise 6,819 three-dimensional marker samples, including long and
overlapping distal-finger occlusions. Linear interpolation can connect observed
endpoints, but it cannot reconstruct unobserved fast motion or contact. A single
front-camera video does not supply metric depth for a hidden marker, and a human
cannot reliably assign thousands of 3-D positions from that view.

Manual completion would therefore create a large synthetic signal whose visual
smoothness mainly reflects the annotator and interpolation rule. It would not
turn the take into a measured hand-motion sequence. For this recording, it is
more defensible to preserve the gaps and expose confidence than to fill every
frame.

## Practical conclusion

The current hand result is useful as a rough visualization or initialization,
provided its missing/imputed masks are retained. It is not yet suitable as
frame-accurate finger ground truth. Material improvement requires new evidence,
principally better hand-marker visibility, verified identities and attachments,
and reliable object/contact information. Algorithmic smoothing or stronger
semantic constraints alone cannot recover motion that was never observed.

## Evidence files

- `data/1126/reconstruction/recording_1/full_hands/fitting_report.json`
- `data/1126/reconstruction/recording_1/full_hands/fitting_marker_layout.json`
- `data/1126/reconstruction/recording_1/full_hands/mocap/c3d/Zixuan_Skeleton/Take_2026-11-26_11.50.55_AM.log`
- `data/1126/reconstruction/recording_1/full_hands/mocap/c3d/Zixuan_Skeleton/Take_2026-11-26_11.50.55_AM_stageii.npz`
- `data/1126/cleaned/recording_1/cleaning_report_10hz_hands4hz_markeraware_poseguard8deg_handprior3sigma.json`
