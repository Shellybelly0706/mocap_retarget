# 1210 cup and carrot replay

Six cups use the A–F crosses and the measured table transform from `../cube_placing`. Three carrot bodies reuse Zekun’s root and leaf meshes under `assets/objects/carrot`. Each starts at the seated offset and tilt for D, E or F from the imported `rest_pose_source.json` report.

The `transfers` entries in `scene.json` give inclusive pickup and placement frames in the original Neon video. `transfer_tracking` selects the recording, the measured hand marker and the target bodies. During each interval the renderer uses marker displacement in table coordinates and smoothly corrects the endpoint to the next cup. It holds each estimated seated orientation throughout. Missing hand observations hide the moving prop on unsupported frames. Seeking, live replay and the comparison movie evaluate the same positions. These are visual estimates of carrot motion.

Run `./visualize.sh 1210/2` for the existing replay. Use `./reconstruct.sh 1210/2 --background table --scene-asset assets/scenes/trial_scenes/cup_carrot/scene.json` to rebuild from the recording.

After editing the scene, run `./visualize.sh 1210/2 --refresh-scene` to regenerate the comparison from saved fits.
