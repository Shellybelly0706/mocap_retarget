#!/usr/bin/env python3
"""Audit calibration files and real/sim projection without changing a camera pose."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from postprocessing.analysis.camera import audit_mounted_camera

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=audit_mounted_camera(a.result,a.output)
    print(json.dumps({k:r[k] for k in ('frames','manufacturer_imu_transform','table_tag','camera_changed','conclusions')},indent=2))

if __name__=='__main__':main()
