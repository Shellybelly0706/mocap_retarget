#!/usr/bin/env python3
"""Explore RoboKitchen with MuJoCo's right-hand Control sliders.

Start paused for immediate joint posing. Space toggles dynamics, Home resets
the kitchen, and F returns to the free camera. Shift+Tab toggles the sidebar.
"""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
from queue import SimpleQueue
import sys
import threading
import time

import mujoco

ASSETS = Path(__file__).resolve().parents[1] / "assets"
KITCHEN = ASSETS / "setup" / "RoboKitchen" / "mujoco"
SCENES = {
    "robokitchen": KITCHEN / "robokitchen.xml",
    "robokitchen_leaphand": ASSETS / "scenes" / "robokitchen_leaphand" / "scene.xml",
}
sys.path.insert(0, str(KITCHEN))
from kitchen_control import KitchenController


def reset(model, data):
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    info = json.loads((KITCHEN / "conversion.json").read_text())
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, "rail_home_m") >= 0:
        # The LEAP variant has independent fingers and a different rail home.
        info["mimic_equalities"] = []
        for axes, home in zip(info["external_axes"], model.numeric("rail_home_m").data, strict=True):
            axes["rail_home_m"] = float(home)
    controller = KitchenController(model, data, info)
    mujoco.mj_forward(model, data)
    return controller


def set_camera(model, data, cam, name):
    if name != "Free":
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = model.camera(name).id
        return

    # Start inside the kitchen at Workcell, with mouse orbit and zoom enabled.
    mujoco.mjv_defaultFreeCamera(model, cam)
    workcell = data.camera("Workcell")
    direction = -workcell.xmat.reshape(3, 3)[:, 2]
    cam.distance = 2.0 if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "Hands") >= 0 else 3.0
    cam.lookat[:] = workcell.xpos + cam.distance * direction
    cam.azimuth = math.degrees(math.atan2(direction[1], direction[0]))
    cam.elevation = math.degrees(math.asin(direction[2]))


@contextmanager
def open_viewer(model, data, keys):
    import mujoco.viewer as viewer

    # close() only requests shutdown. Let the render thread release its GL
    # context before GLFW terminates at interpreter exit.
    existing = set(threading.enumerate())
    try:
        with viewer.launch_passive(model, data, key_callback=keys.put,
                                   show_left_ui=False, show_right_ui=True) as window:
            yield window
    finally:
        for thread in set(threading.enumerate()) - existing:
            if "_launch_internal" in thread.name:
                thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, default="robokitchen")
    parser.add_argument("--camera", default="Free",
                        help="Free, Workcell, Furniture, Arms, Overview, Reverse, Top or (LEAP) Hands, Stage.")
    parser.add_argument("--play", action="store_true", help="Start with physics running.")
    parser.add_argument("--rail", action="append", default=[], metavar="ARM=METRES",
                        help="Set a rail target for playback, e.g. --rail Arm_1=1.65.")
    args = parser.parse_args()

    import glfw

    model = mujoco.MjModel.from_xml_path(str(SCENES[args.scene]))
    cameras = ["Free"] + [model.camera(i).name for i in range(model.ncam)]
    if args.camera not in cameras:
        parser.error(f"Camera must be one of {', '.join(cameras)}")
    data = mujoco.MjData(model)
    controller = reset(model, data)
    for assignment in args.rail:
        arm, _, distance = assignment.partition("=")
        try:
            controller.rail(arm, float(distance))
        except (KeyError, ValueError) as exc:
            parser.error(f"Invalid --rail {assignment!r} ({exc})")

    paused = not args.play
    keys = SimpleQueue()
    with open_viewer(model, data, keys) as window:
        with window.lock():
            set_camera(model, data, window.cam, args.camera)
        print(f"RoboKitchen | {model.nu} sliders in Control | Space: play/pause | Home: reset",
              flush=True)
        last = time.monotonic()
        remaining = 0.0
        displayed_pause = None
        while window.is_running():
            start = time.monotonic()
            elapsed, last = start - last, start
            with window.lock():
                while not keys.empty():
                    key = keys.get()
                    if key == glfw.KEY_SPACE:
                        paused = not paused
                    elif key == glfw.KEY_HOME:
                        controller = reset(model, data)
                        paused = True
                    elif key == glfw.KEY_F:
                        set_camera(model, data, window.cam, "Free")

                if paused:
                    remaining = 0.0
                    controller.pose_from_controls()
                else:
                    # Bound catch-up after slow frames so the sidebar stays responsive.
                    remaining += min(elapsed, 0.05)
                    while remaining >= model.opt.timestep:
                        controller.step()
                        remaining -= model.opt.timestep
            if paused != displayed_pause:
                status = "Paused" if paused else "Running"
                window.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100,
                                  mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                                  f"{status}   |   Space: play/pause    Home: reset    F: free camera", ""))
                displayed_pause = paused
            window.sync()
            time.sleep(max(0.0, 1 / 60 - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
