#!/usr/bin/env python3
"""Validate nominal large-cube tag scale directly from RGB face/print ratios."""
import argparse,sys
from pathlib import Path

def main():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    from utils.test_scene.tag_scale_validation import validate
    result=validate(args.result,args.output)
    for row in result['summary']:print(row)
if __name__=='__main__':main()
