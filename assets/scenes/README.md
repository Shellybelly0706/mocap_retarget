# Scenes

[RoboKitchen with LEAP Hands](robokitchen_leaphand/) is a standalone open-stage simulation.
Drag [scene.xml](robokitchen_leaphand/scene.xml) into MuJoCo Simulate, or run `python tests/visualize_robokitchen.py` in `mocap_torch`.

The four recording scenes live under [trial_scenes/](trial_scenes/).

| Scene | Recording | Contents |
| --- | --- | --- |
| `cube_placing` | 1210/3 | Measured table and four-cube demo |
| `cup_carrot` | 1210/2 | Six cups and three estimated carrot transfers to the near row and back |
| `paper_folding` | 1210/4 | A4 sheet with two estimated folds |
| `bag_packing` | 1210/5 | Measured table for bag-packing playback |

Reusable prop geometry lives in `assets/objects`. Recording defaults are registered in `assets/recordings.json`.
