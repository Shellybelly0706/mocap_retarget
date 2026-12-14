#!/usr/bin/env python3
"""Extract visible hand evidence on an exact aligned Neon timeline."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from utils.neon.hand_observations import extract_hand_observations

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('scene','hints','model','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(extract_hand_observations(args.scene,args.hints,args.model,args.output),indent=2))

if __name__=='__main__':main()
