#!/usr/bin/env python3
"""Rebuild cube tracks from image evidence while preserving mocap camera truth."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'src'))
    from utils.test_scene.cube_processing import tracking_layer
    from utils.neon.camera import load_recording_camera_calibration
    from utils.avatars.table_scene import load_table_reference
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result',type=Path,required=True,help='existing mounted-camera result')
    p.add_argument('--output',type=Path,required=True,help='fresh result directory')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if (a.result/'INCOMPLETE').exists():raise ValueError('Incomplete source result')
    report=json.loads((a.result/'report.json').read_text())
    with np.load(a.result/'poses.npz') as archive:z=dict(archive)
    if 'mocap_cube_tracking' in z:
        raise ValueError('Use the original mounted result as input; derived tracking caches are kept separate')
    detections=json.loads((a.result/'detections.json').read_text())
    calibration=load_recording_camera_calibration(Path(report['recording']))
    table=np.array(load_table_reference()['T_global_from_table'])
    additions,object_report=tracking_layer(z,detections,calibration,table,report['cube_edges_m'])
    timestamps=z['timestamp_ns']
    times=(timestamps-timestamps[0])/1e9
    events=object_report['events']
    a.output.mkdir(parents=True);(a.output/'INCOMPLETE').write_text('Cube tracking export in progress\n')
    np.savez_compressed(a.output/'poses.npz',**z,**additions)
    # Verify the exported arrays, including every camera/IMU/body identity,
    # rather than trusting that reconstruction happened not to mutate a view.
    with np.load(a.result/'poses.npz') as original,np.load(a.output/'poses.npz') as saved:
        for key in original.files:np.testing.assert_array_equal(saved[key],original[key],err_msg=key)
    for name in ('detections.json','original_detections.json'):
        if (a.result/name).exists():shutil.copy2(a.result/name,a.output/name)
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    report['object_tracking']={**object_report,
        'source_result':str(a.result.resolve()),
        'source_poses_sha256':sha(a.result/'poses.npz'),
        'source_detections_sha256':sha(a.result/'detections.json'),
        'all_original_arrays_verified_unchanged':True}
    report['revision_parent']=str(a.result.resolve())
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.output/'INCOMPLETE').unlink()
    print(json.dumps({'output':str(a.output),'frames':len(times),
        'motion_events':[e for e in events if e['event']=='image motion confirmed'],
        'all_original_arrays_unchanged':True,'contact_mask_used':False},indent=2))


if __name__=='__main__':main()
