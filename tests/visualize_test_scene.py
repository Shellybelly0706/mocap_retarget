#!/usr/bin/env python3
"""Simulate four red/blue 5/7 cm cubes on a 90 x 60 x 85 cm table in MuJoCo."""

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-only", action="store_true", help="compile and validate without a GUI"
    )
    mode.add_argument("--render", type=Path, help="save a PNG without opening the viewer")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from utils.avatars.table_scene import (
        render_table_scene,
        validate_table_scene,
        view_table_scene,
    )

    print(json.dumps(validate_table_scene(), indent=2))
    if args.render:
        print(f"Saved: {render_table_scene(args.render)}")
    elif not args.check_only:
        view_table_scene()


if __name__ == "__main__":
    main()
