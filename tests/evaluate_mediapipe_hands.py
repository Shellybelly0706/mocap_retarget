#!/usr/bin/env python3
"""Evaluate whether a recording supplies reliable MediaPipe hand-fusion evidence.

Run with mocap_torch. Inference runs in an isolated MediaPipe environment; the
source scene and fitted hand cache are read-only and no reconstruction is edited.
"""
import argparse,json,subprocess,sys,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('scene','mp-python','model','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();scene=a.scene.resolve();output=a.output.resolve()
    if output.exists():raise FileExistsError(output)
    report=json.loads((scene/'report.json').read_text())
    body=Path(report['body_mesh'])
    from utils.smplx.skeleton import hand_landmarks
    from utils.neon.camera import load_recording_camera_calibration
    from utils.neon.real2sim.projection import project
    from utils.synchronization.preprocessing import file_sha256
    hashes={str(p):file_sha256(p) for p in (scene/'poses.npz',scene/'report.json',body)}
    with np.load(scene/'poses.npz') as z:
        frames=z['source_video_frames'];stamps=z['timestamp_ns'];cameras=z['mocap_camera']
    with np.load(body) as z:
        if not np.array_equal(frames,z['source_video_frames']) or not np.array_equal(stamps,z['timestamp_ns']):
            raise ValueError('Body and scene timelines differ')
        mesh=SimpleNamespace(joints=z['joints'],vertices=z['vertices'])
    calibration=load_recording_camera_calibration(Path(report['recording']))
    xyz=np.array([hand_landmarks(mesh,i) for i in range(len(frames))])
    uv=np.array([project(points.reshape(-1,3),camera,calibration.matrix,calibration.distortion).reshape(2,21,2) for points,camera in zip(xyz,cameras)])
    output.mkdir(parents=True);(output/'INCOMPLETE').write_text('Hand evidence evaluation in progress\n')
    hints=output/'mocap_hand_hints.npz'
    np.savez_compressed(hints,xyz=xyz,uv=uv,source_video_frames=frames,timestamp_ns=stamps)
    subprocess.run([str(a.mp_python.absolute()),str(ROOT/'tests/extract_mediapipe_hands.py'),
        '--scene',str(scene),'--hints',str(hints),'--model',str(a.model.resolve()),
        '--output',str(output/'observations')],check=True)
    results=json.loads((output/'observations/report.json').read_text())
    with np.load(output/'observations/observations.npz') as z:
        accepted=z['accepted'];presence=z['presence'];eligible=z['eligible']
        confidence=[]
        for side in range(2):
            values=presence[:,side][eligible[:,side]]
            confidence.append(dict(eligible_hand_frames=int(len(values)),
                both_crops_over_half=int(np.sum((values>=.5).all(1))),
                best_minimum_presence=float(np.nanmax(values.min(1))) if len(values) else None))
    for path,before in hashes.items():
        if file_sha256(Path(path))!=before:raise RuntimeError('Source reconstruction changed')
    summary=dict(observations=results,presence_diagnostic=confidence,
        fusion_applied=False,default_changed=False,
        conclusion='No reliable visual evidence; fusion cannot improve this recording with this model' if not accepted.any()
            else 'Visual candidates exist; constrained fitting and independent validation are still required before use',
        camera_sha256=hashlib.sha256(cameras.tobytes()).hexdigest(),
        source_files_verified_unchanged=hashes,
        scope='Evaluation of fusion prerequisites, not a completed visual fit or independent hand-accuracy measurement')
    (output/'evaluation.json').write_text(json.dumps(summary,indent=2)+'\n')
    (output/'INCOMPLETE').unlink();print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
