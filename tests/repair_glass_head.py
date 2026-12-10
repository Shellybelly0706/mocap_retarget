#!/usr/bin/env python3
"""Combine a supervised body cache with marker-only glasses/gap motion."""
import argparse,json,sys
from pathlib import Path

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('result','body-cache','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    from utils.test_scene.glass_head_replay import repair_glass_head
    print(json.dumps(repair_glass_head(a.result,a.body_cache,a.output),indent=2))
