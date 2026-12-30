#!/usr/bin/env python3
"""Open the selected XML in MuJoCo's standard viewer."""
import argparse
from pathlib import Path

import mujoco.viewer

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SCENES = {
    "robokitchen_leaphand": ASSETS / "scenes/robokitchen_leaphand/scene.xml",
    "robokitchen": ASSETS / "setup/RoboKitchen/mujoco/robokitchen.xml",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, default="robokitchen_leaphand")
    mujoco.viewer.launch_from_path(str(SCENES[parser.parse_args().scene]))
