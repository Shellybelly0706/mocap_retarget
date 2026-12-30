# RoboKitchen with two LEAP Hands

Run from the repository root in `mocap_torch`.

```bash
python tests/visualize_robokitchen.py --scene robokitchen_leaphand
python tests/visualize_robokitchen.py --scene robokitchen_leaphand --camera Hands
python tests/visualize_robokitchen.py --scene robokitchen_leaphand --camera Stage
```

Expand **Control** on the right. The viewer starts paused so edits apply immediately.
Press Space to run physics, Home to reset the scene, or F for a free camera.
Scroll down to the `right_` and `left_` finger controls. Each hand has 16 position
targets in radians. The other 27 controls operate 13 furniture joints, two lifts
and two six-axis arms. Set rail targets with `--rail Arm_1=2.1 --play`.

The `home` keyframe places the arms on opposite rail segments. Looking down
the workcell toward −X, Arm_1 is on the right (+Y) and Arm_2 on the left (−Y).
The wrists start at (0.16, 0.355, 1.305) and (0.16, −0.155, 1.305) metres.
The palms face inward with thumbs up and fingers slightly flexed. This is a
chosen starting pose for simulation. The palms are rigidly attached using the
centre of each rear face at the Kinova tool frame. No physical adapter geometry,
mass or mounting calibration was supplied.

The room shell, door, window, radiator, side cladding and their collision shapes
are removed. The ground, gantry, lights, rails, furniture and seating remain.
Both Robotiq subtrees, actuators and all ten mimic constraints are removed.

Load `scene.xml` with MuJoCo and call `mj_resetDataKeyframe` with the `home` key
before stepping, or use the viewer above for rail motion and scissor visuals.
Rebuild with `python assets/scenes/robokitchen_leaphand/build_scene.py`.
The scene references shared meshes under `../../setup`. The two LEAP models
and their MIT license are in [leaphand](../../setup/leaphand/).
