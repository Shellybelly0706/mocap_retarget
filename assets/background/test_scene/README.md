# Table test scene

Original procedural MuJoCo box geometry with official AprilTag image textures.
`scene.xml` provides a lit floor and `table.xml` is a reusable worldbody include.

Dimensions are in metres, with +Z up. The table origin is at the centre of its
footprint on the floor. The tabletop measures **0.90 m along X × 0.60 m along Y**;
its upper surface is **0.85 m above the floor**. The assumed top thickness is
0.03 m. Four assumed 0.05 m square legs run from Z=0 to the underside at Z=0.82 m,
with a 0.03 m inset from each outer edge. These construction details and colours
are illustrative, not measurements of a particular manufactured table.

The table is fixed with box collision geometry, leaving space beneath the top.
Four dynamic cubes rest on its upper surface: **5 cm red, 5 cm blue, 7 cm red
and 7 cm blue**. Each size is the full edge length. Each cube has its own reusable
MJCF include under `objects/`, a free joint, box collisions and gravity at
9.81 m/s². Red cubes sit at X=-0.18 m and blue at X=+0.18 m; the 5 cm pair is
at Y=-0.12 m and the 7 cm pair at Y=+0.12 m. Initial centres are Z=0.875/0.885 m,
so the bottoms meet the 0.85 m tabletop without overlap.

Assumed density is 500 kg/m³ (62.5 g for 5 cm and 171.5 g for 7 cm); sliding
friction is 0.8. These are illustrative physics settings, not measured materials.
No recordings, avatars or licensed weights are required.

From the repository root in `mocap_torch`:

```bash
python tests/visualize_test_scene.py --result data/1204/chi_testing/initial_tag_v1/take_2
python -m unittest discover -s tests/unit -v
MUJOCO_GL=egl python tests/real2sim.py --take all --output data/1204/chi_testing/new_run
```

The native viewer supports mouse orbit/pan/zoom; Esc closes it. The viewer advances
physics with a 2 ms timestep. The headless check compiles the MJCF, verifies
table/cube dimensions, colours, free joints, gravity and initial placement, then
simulates two seconds to verify that all cubes remain supported by the tabletop. `--render` saves a
1200 × 900 PNG without opening a window. Use EGL only for headless rendering
on a supported host, not for the interactive viewer.

To reuse the table, include `apriltags.xml` at the MJCF root for its sticker
material, then include `table.xml` inside another MJCF world's `worldbody`
or a placement body; its named `test_table` body can be translated/rotated as a
whole. Include it once per model to avoid duplicate names.

To reuse a cube, first include `apriltags.xml` at the MJCF root to load its
textures/materials, then include its XML directly inside `worldbody` (a free joint
requires a top-level body). For example, from this asset directory:

```xml
<include file="objects/cube_red_5cm.xml"/>
```

The `pos` on the cube body sets its initial centre in metres; edit that position
when placing it in a different scene. Include each named cube once per model. The PNG mode renders the initial scene;
the interactive viewer runs the physical simulation.

## Cube-top AprilTags

Each cube carries a rigid visual-only **tagStandard52h13** sticker on local +Z.
Gravity, mass and collision geometry remain those of the cube. Stickers are
centred and sit 0.01 mm above the face to avoid flicker.

| Cube | ID | Full sticker width | Detection boundary width |
| --- | --- | --- | --- |
| Small red (5 cm) | 0 | 50 mm | 30 mm |
| Small blue (5 cm) | 1 | 50 mm | 30 mm |
| Large red (7 cm) | 2 | 50 mm centred on 70 mm white top | 30 mm |
| Large blue (7 cm) | 3 | 50 mm centred on 70 mm white top | 30 mm |

Textures preserve the official 10 × 10 modules with **no added white margin**,
matching the user's physical printed tags. The Standard52h13 detector boundary
spans the central **6 modules**. Use 30 mm for every tag. Cube reconstruction reads explicit physical print
sizes from `apriltags/source.json`, separately from cube dimensions. Independent
perspective-normalized RGB ratios support nominal 50 mm patterns on both cube
sizes; the large cube's white top is 70 mm wide, leaving 10 mm on each side.
The model renders a separate white backing for those large tops.

Source: [AprilRobotics tag images](https://github.com/AprilRobotics/apriltag-imgs)
and [family definition](https://github.com/AprilRobotics/apriltag/blob/master/tagStandard52h13.c).
`apriltags/source.json` records the source commit, hashes, cube-to-ID mapping and
physical sizes. Images were enlarged with nearest-neighbour
sampling; the codes were not redrawn. The upstream BSD licence is retained in
`apriltags/LICENSE`. No AprilTag detector package is needed to view the scene.

## Fixed table reference (ID 4)

A fifth **tagStandard52h13, ID 4** is fixed to the front-right corner of the
tabletop: +X, −Y (lower-right when viewed from above with +X right and +Y up).
Its **50 mm square sticker is flush with both the front and right table edges**.
The visible face centre is **(0.425, −0.275, 0.85003) m** relative to the table
body (floor-centre origin), or **(−0.025, +0.025, 0.00003) m** relative to the
tabletop calibration frame. Its detector boundary width is **30 mm**; the full
white-backed sticker is 50 mm wide. This reference remains stationary while the
cubes are dynamic.

`table_apriltag_4_reference` is an invisible site at the sticker face centre,
with the observed detector convention: +X follows table +X, while +Y and +Z
point along table −Y and −Z. Detector corner 1 extends to the physical
front-right corner. This is separate from the table frame, whose +Z is upward. The tag is a visual-only sticker with
no collision or mass contribution. Its source, hashes and dimensions are recorded
alongside the cube tags in `apriltags/source.json`.

## Table calibration frame

The `table_frame` site defines a separate calibration origin at the **front-right
corner of the tabletop**, local asset position (0.45, −0.30, 0.85) m; its world pose comes from the fixed baseline reference. +X follows the 90 cm side, +Y the
60 cm side toward the back, and +Z points upward. The table body's original
floor-centre origin is retained.

The native viewer and PNG entrypoint draw 18 cm arrows: **X red, Y green, Z
blue**, labelled +X/+Y/+Z, with a white origin labelled Table O. These are debug
visuals and contribute no mass or collisions. They follow the calibration site's
pose. Consumers rendering the MJCF directly can use the site's transform and
`utils.avatars.table_scene.add_table_frame` to draw the same frame.

Relative to this corner frame the tabletop spans X=[−0.90, 0] m and
Y=[0, +0.60] m, with its surface at Z=0. The corner origin is at the sticker's
outer front-right corner; ID 4's centre is 25 mm inward from each edge, at
(−0.025, +0.025, +0.00003) m including the tiny rendering separation.

## Fixed baseline world pose

`table_reference.json` records the user-designated fixed ground-truth reference
for this test scene, extracted from the 601-frame baseline recording
`data/baseline/Table_Take 2026-12-04 01.48.35 PM.csv`. It retains the recording
hash, marker correspondence, raw observed-marker provenance, 1 cm marker-height
correction, rotation and forward/inverse transforms. The original source CSV is
not needed to open the saved scene.

The front-right tabletop origin is fixed in **native Motive global coordinates**
at approximately **(−0.516873, −0.202662, +0.862993) m**, with the recorded full
orientation (including the approximately 0.90° table-normal tilt). This is the
chosen scene ground truth, retaining the extraction's uncorrected horizontal
marker-inset uncertainty; it is not an independently surveyed corner.

The `baseline_table_placement` MJCF frame transforms the table and all four
initial cube poses into that world. The table/tag remain fixed and the cubes
retain free joints and world gravity. Dimensions, sticker positions and corner
axes are checked in table-local coordinates; the compiled corner world pose is
checked against the saved reference. The illustrative floor remains world Z=0;
leg/floor agreement was not surveyed by this recording.

Both interactive and PNG modes aim the orbit camera at the table's **world-space
geometric centre**, with heading relative to the table. The camera remains free to
orbit, pan and zoom. To replace the reference in future, regenerate the saved
MJCF placement and reference JSON together; validation rejects disagreement.

## Neon and cube reconstruction playback

When `data/1204/reconstruction/neon_imu_tag4` exists, the normal visualization
entrypoint loads the calibrated independent Neon CAD and reconstructed cube poses.
Use `--table-only` for the gravity-enabled synthetic scene. See
[Neon/IMU and cube reconstruction](../../../docs/neon_imu.md) for processing,
controls, frame previews, camera-pose sources and calibration diagnostics.
