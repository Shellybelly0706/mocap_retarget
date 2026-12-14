#!/usr/bin/env python3
"""Fuse cube AprilTag IDs with RGB tracking in an existing test-scene result."""
import argparse,json,sys
from pathlib import Path

def main():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from pipeline.rebuild_objects import run_fusion
    print(json.dumps(run_fusion(a.result,a.output),indent=2))
if __name__=='__main__':main()
