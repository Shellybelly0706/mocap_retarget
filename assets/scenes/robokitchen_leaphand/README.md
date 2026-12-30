# RoboKitchen with two LEAP Hands

Drag [scene.xml](scene.xml) into MuJoCo Simulate. Keep the shared assets in
`../../setup`, `../../objects/cubes` and `../../tools/apriltags` in place.
The default view looks across the table from the arms, with zero controls.
Use the **Stage** camera for the full room or **Hands** for a close-up.
The optional `python tests/visualize_robokitchen.py` command opens the same XML
in the standard MuJoCo viewer.

Expand **Control** on the right. Run physics to move the position servos.
There are 16 controls per hand (`right_` and `left_`), 12 arm joints, two lifts and
13 furniture joints. Hinge targets are radians and slide targets are metres.
Arm, hand and lift values are displacements from the initial pose. To recover
the source model's joint coordinates, add the MJCF numeric `joint_home_offsets`
to the first 59 entries of `qpos`. The remaining entries are world poses of
the four free cubes. The rail carriages and decorative scissor frames stay
at their initial poses in the native viewer.

The carriages are 76 cm apart on the cabinet-side rail (+Y). Facing the table
along −Y, Arm_1 carries the right hand (−X) and Arm_2 the left hand (+X).
The wrists start at (−1.030, 0.280, 1.245) and (−0.580, 0.280, 1.245) metres.
Both hands point inward and down over the tabletop, with the thumbs up and
fingers slightly flexed. The rear face of each palm is centred on its Kinova
tool frame. This nominal mount lacks a measured adapter transform and mass.

The original dining table and four chairs are removed. The fixed 90 × 60 cm
[recording table](../trial_scenes/cube_placing/table.xml) includes AprilTag 4.
Its footprint is centred on the kitchen floor. A clockwise quarter-turn places
the long edge across the two arms and preserves the measured height and tilt.
From the arms, AprilTag 4 is at the near right corner. The six yellow crosses
use the [1210/3 target positions](../trial_scenes/cube_placing/neon3_targets.json).
The far row reads F E D and the near row C B A, spaced 15 cm apart.
The crosses are visual markers only and have no collision geometry.

The [shared cubes](../../objects/cubes/) start in the recorded 1210/3 layout.
The original asset files provide their free joints, mass, contact geometry
and tags. The placement frames use the slot assignments and table-relative
headings from `cube_layout_prior` and `cube_initial_pose` in the
`neon_3_2026-12-30_14-24-24_CET` reconstruction. No recording is needed to load
or regenerate this scene. Two MuJoCo no-slip iterations limit drift on the tilt.

| Row | Left | Middle | Right |
| --- | --- | --- | --- |
| Far | F · 7 cm red, ID 2 | E · 7 cm blue, ID 3 | D · empty |
| Near | C · 5 cm red, ID 0 | B · 5 cm blue, ID 1 | A · empty |

The scene retains the floor, gantry, lights, rails and kitchen cabinets.
The room walls and their collisions, both Robotiq grippers and their mimic
constraints are removed. Dynamic shadows are off. Small gantry and rail parts
are in geom group 4, hidden by default. Their collision shapes remain active.

To regenerate the XML from the shared assets, run
`python assets/scenes/robokitchen_leaphand/build_scene.py` from the repository root
in `mocap_torch`. The two LEAP models and their MIT license are in
[leaphand](../../setup/leaphand/).
