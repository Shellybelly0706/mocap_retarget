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
python tests/visualize_test_scene.py
python tests/visualize_test_scene.py --check-only
MUJOCO_GL=egl python tests/visualize_test_scene.py --render data/previews/table_scene.png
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
| Small red (5 cm) | 0 | 40 mm | 20 mm |
| Small blue (5 cm) | 1 | 40 mm | 20 mm |
| Large red (7 cm) | 2 | 56 mm | 28 mm |
| Large blue (7 cm) | 3 | 56 mm | 28 mm |

Textures preserve all 10 × 10 modules of the official tag images, including
outer code bits, with one added white module around each edge (12 × 12 total).
The Standard52h13 detection boundary spans the central **6 modules**, so for
pose estimation use 20/28 mm, rather than the full sticker width. The default
overview is distant; zoom in for tag inspection or detection.

Source: [AprilRobotics tag images](https://github.com/AprilRobotics/apriltag-imgs)
and [family definition](https://github.com/AprilRobotics/apriltag/blob/master/tagStandard52h13.c).
`apriltags/source.json` records the source commit, hashes, cube-to-ID mapping and
physical sizes. Images were padded with white and enlarged with nearest-neighbour
sampling; the codes were not redrawn. The upstream BSD licence is retained in
`apriltags/LICENSE`. No AprilTag detector package is needed to view the scene.

## Fixed table reference (ID 4)

A fifth **tagStandard52h13, ID 4** is fixed to the front-right corner of the
tabletop: +X, −Y (lower-right when viewed from above with +X right and +Y up).
Its **50 mm square sticker is flush with both the front and right table edges**.
The visible face centre is **(0.425, −0.275, 0.85003) m** relative to the table
body (floor-centre origin), or **(−0.025, +0.025, 0.00003) m** relative to the
tabletop calibration frame. Its detector boundary width is **25 mm**; the full
white-backed sticker is 50 mm wide. This reference remains stationary while the
cubes are dynamic.

`table_apriltag_4_reference` is an invisible site at the sticker face centre,
with axes aligned to the table. Detector corner order must be mapped to these
axes before using it as a pose reference. The tag is a visual-only sticker with
no collision or mass contribution. Its source, hashes and dimensions are recorded
alongside the cube tags in `apriltags/source.json`.

## Table calibration frame

The `table_frame` site defines a separate calibration origin at the **front-right
corner of the tabletop**, world position (0.45, −0.30, 0.85) m. +X follows the 90 cm side, +Y the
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
