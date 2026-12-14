#!/usr/bin/env python3
"""Build/validate Neon holder variants in the shared mocap_torch environment."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common.paths import DATA_DIR
from common.neon.marker_holder import generate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant",choices=["glue","m3","m4","all"],default="all")
    p.add_argument("--output",type=Path,default=DATA_DIR/"neon_marker_holder")
    args=p.parse_args()
    variants=["glue","m3","m4"] if args.variant=="all" else [args.variant]
    for variant in variants:
        report=generate(args.output/variant,variant)
        print(json.dumps({"variant":variant,"output":str(args.output/variant),
                          "marker_mount":report["marker_mount"]},indent=2))

if __name__=="__main__":main()
