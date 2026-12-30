# A4 folding on the measured table

The 1210/4 scene references `assets/objects/paper/a4.json`, the measured table and the A–F target grid. The source video shows the operator folding the right half over the left, turning the half sheet and folding it a second time. Four rigid panels approximate the sheet. Source-frame keyframes set its placement, yaw and two fold angles. The player interpolates them on the native video clock. Fold timing, local sheet motion and contact are approximate.

Use `./reconstruct.sh 1210/4` and `./visualize.sh 1210/4`. To update a saved recording with this scene, use `./visualize.sh 1210/4 --refresh-scene --scene-asset assets/scenes/trial_scenes/paper_folding/scene.json`.
