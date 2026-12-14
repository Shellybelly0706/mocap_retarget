#!/usr/bin/env python3
"""Download the pinned official MediaPipe hand task with SHA-256 verification."""
import argparse,hashlib,urllib.request
from pathlib import Path

URL='https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
SHA256='fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'data/dependencies/mediapipe/hand_landmarker.task')
    a=p.parse_args()
    if a.output.exists():
        if hashlib.sha256(a.output.read_bytes()).hexdigest()!=SHA256:raise ValueError('Existing model has unexpected hash; refusing to overwrite it')
    else:
        data=urllib.request.urlopen(URL,timeout=60).read()
        if hashlib.sha256(data).hexdigest()!=SHA256:raise ValueError('Downloaded model failed SHA-256 verification')
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_bytes(data)
    print(a.output)


if __name__=='__main__':main()
