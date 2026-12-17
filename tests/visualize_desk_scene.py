#!/usr/bin/env python3
"""Compile or interactively visualize a reconstructed desk scene in MuJoCo."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scene",
        nargs="?",
        type=Path,
        default=repo_root / "assets/avatar/desk_cups_carrots/desk_cups_carrots_1210.xml",
    )
    parser.add_argument("--check-only", action="store_true", help="compile without opening a GUI")
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=2.5,
        help="simulate dynamic scene contacts before display (default: 2.5)",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="continue stepping contact dynamics while the interactive viewer is open",
    )
    args = parser.parse_args()
    scene = args.scene.resolve()
    if not scene.is_file():
        raise FileNotFoundError(scene)
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    if args.settle_seconds < 0:
        parser.error("--settle-seconds must be non-negative")
    settle_steps = int(round(args.settle_seconds / model.opt.timestep)) if model.nv else 0
    maximum_contacts = data.ncon
    for _ in range(settle_steps):
        mujoco.mj_step(model, data)
        maximum_contacts = max(maximum_contacts, data.ncon)
    print(f"MuJoCo scene: {scene}")
    print(f"  bodies={model.nbody} geoms={model.ngeom} meshes={model.nmesh}")
    if settle_steps:
        print(
            f"  settled={args.settle_seconds:.3f}s steps={settle_steps} "
            f"contacts_now={data.ncon} contacts_peak={maximum_contacts}"
        )
    if args.check_only:
        return 0

    from mujoco import viewer as mujoco_viewer

    print("Mouse: orbit / pan / zoom | Esc: close")
    with mujoco_viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=True) as window:
        window.cam.lookat[:] = (0.0, 0.0, 0.67)
        window.cam.distance = 1.55
        window.cam.azimuth = 135.0
        window.cam.elevation = -28.0
        while window.is_running():
            if args.simulate:
                for _ in range(10):
                    mujoco.mj_step(model, data)
            window.sync()
            time.sleep(0.01)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
