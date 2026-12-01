#!/usr/bin/env python3
"""Build bundled native packages after creating the unified environment.yml."""

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--legacy-fitting", action="store_true",
        help="build fitting components in the optional Python 3.7 moshpp environment",
    )
    parser.add_argument("--smpl-archive", type=Path, help="install the user's ABI-matched psbody.smpl archive")
    parser.add_argument("--torch-fitting", action="store_true", help="verify the CUDA SMPL-X/VPoser stack; no native MoSh++ build")
    parser.add_argument("--vposer-dir", type=Path, help="verify extracted pretrained VPoser v2 weights too")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.torch_fitting:
        if args.legacy_fitting or args.smpl_archive:
            parser.error("--torch-fitting cannot be combined with legacy fitting installation")
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "src"))
        from utils.smplx.torch_runtime import verify_torch_environment
        report = verify_torch_environment(root / "assets/avatar/smplx/SMPLX_NEUTRAL.npz", args.vposer_dir, args.device)
        print(json.dumps(report, indent=2))
        return
    if args.vposer_dir:
        parser.error("--vposer-dir requires --torch-fitting")
    import numpy as np

    expected_python, expected_numpy = ((3, 7), "1.21.6") if args.legacy_fitting else ((3, 10), "1.23.5")
    if sys.version_info[:2] != expected_python or np.__version__ != expected_numpy:
        raise SystemExit(
            f"Use Python {'.'.join(map(str, expected_python))} / NumPy {expected_numpy} "
            f"in {'moshpp' if args.legacy_fitting else 'mocap_data or mocap_torch'}."
        )
    root = Path(__file__).resolve().parents[1]
    python = sys.executable
    subprocess.run(
        [
            python,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-build-isolation",
            str(root / "src/mesh"),
        ],
        cwd=root,
        check=True,
    )
    subprocess.run(
        [python, "setup.py", "build_ext", "--inplace", "--force"],
        cwd=root / "src/moshpp/src/moshpp/scan2mesh/mesh_distance",
        check=True,
    )
    subprocess.run(
        [
            python,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-build-isolation",
            "-e",
            str(root / "src/moshpp"),
        ],
        cwd=root,
        check=True,
    )
    print("Bundled packages built in", sys.prefix)
    if args.smpl_archive:
        sys.path.insert(0, str(root / "src"))
        from utils.smplx.legacy_runtime import install_psbody_smpl

        report = install_psbody_smpl(args.smpl_archive)
        print("Installed original psbody.smpl:", report["installed_path"])
    try:
        importlib.import_module("psbody.smpl.fast_derivatives.smplcpp_chumpy")
        print("The external psbody.smpl component imports successfully.")
    except (ImportError, OSError) as exc:
        print(
            "MoSh++ optimization still needs the separately supplied psbody.smpl component:",
            exc,
        )


if __name__ == "__main__":
    main()
