#!/usr/bin/env python3
"""Verify the shared GPU fitting, data and viewer environment."""

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vposer-dir", type=Path, default=root / "data/priors/vposer/V02_05",
                        help="extracted pretrained VPoser v2 directory")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    sys.path.insert(0, str(root / "src"))
    from utils.smplx.torch_runtime import verify_torch_environment
    report = verify_torch_environment(root / "assets/avatar/smplx/SMPLX_NEUTRAL.npz",
                                      args.vposer_dir, args.device)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
