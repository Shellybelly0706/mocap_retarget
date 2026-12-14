#!/usr/bin/env python3
"""Rebuild cube tracks from image evidence while preserving mocap camera truth."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'src'))
    from utils.test_scene.cube_tracking import reconstruct_tracks,CubeTrackingSettings,STATE_NAMES
    from utils.test_scene.smoothing import observation_mask
    from utils.neon.camera import load_recording_camera_calibration
    from utils.neon.real2sim.projection import RectifiedView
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
    view=RectifiedView(calibration)
    quads=np.full((len(detections),4,4,2),np.nan)
    for i,found in enumerate(detections):
        for d in found:
            if d['id'] in range(4):quads[i,d['id']]=view.pixels(d['corners'])
    mapped=dict(visual_cube_valid=z['mocap_cube_valid'],visual_cube_raw=z['mocap_cube_raw'],
                cube_rgb_sources=z['mocap_cube_rgb_sources'])
    valid=observation_mask(mapped,detections,calibration.resolution,visual=True)
    table=np.array(load_table_reference()['T_global_from_table'])
    settings=CubeTrackingSettings()
    timestamps=z['timestamp_ns'];times=(timestamps-timestamps[0])/1e9
    poses,states,evidence,events=reconstruct_tracks(times,z['mocap_cube_raw'],valid,
        quads,z['mocap_camera'],view.matrix,table,np.asarray(report['cube_edges_m']),
        z['cube_initial_pose'],settings)
    additions=dict(mocap_cube_tracking=poses,mocap_cube_tracking_state=states)
    additions.update({'cube_tracking_'+key:value for key,value in evidence.items()})
    a.output.mkdir(parents=True);(a.output/'INCOMPLETE').write_text('Cube tracking export in progress\n')
    np.savez_compressed(a.output/'poses.npz',**z,**additions)
    # Verify the exported arrays, including every camera/IMU/body identity,
    # rather than trusting that reconstruction happened not to mutate a view.
    with np.load(a.result/'poses.npz') as original,np.load(a.output/'poses.npz') as saved:
        for key in original.files:np.testing.assert_array_equal(saved[key],original[key],err_msg=key)
    for name in ('detections.json','original_detections.json'):
        if (a.result/name).exists():shutil.copy2(a.result/name,a.output/name)
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    report['object_tracking']=dict(
        method='Fixed mocap camera + leave-one-out cube-image motion + rigid object pose filtering; no hand/contact mask',
        source_result=str(a.result.resolve()),
        source_poses_sha256=sha(a.result/'poses.npz'),
        source_detections_sha256=sha(a.result/'detections.json'),
        source_tracker_sha256=sha(root/'src/utils/test_scene/cube_tracking.py'),
        settings=asdict(settings),states=STATE_NAMES,events=events,
        camera_ground_truth='Original mocap_camera preserved exactly; no camera smoothing, correction, time shift, intrinsic/extrinsic optimization or visual replacement',
        camera_array_sha256=hashlib.sha256(z['mocap_camera'].tobytes()).hexdigest(),
        all_original_arrays_verified_unchanged=True,
        hand_data_used=False,contact_mask_used=False,
        image_reference='At least two agreeing other cube tags; homography is image motion evidence only, never a camera pose or world-coordinate correction',
        initial_pose_policy='Keep supplied initial world poses until sustained image motion is observed; missing references remain explicitly held/uncertain',
        placement_policy='Image-stationary upright support fit with fixed camera, limited initial height discrepancy and image residual; no later grid snapping; airborne stationary objects are not forced onto the table',
        latency='Eight-frame visual reference and four-frame confirmation; causal pose regularization uses source time with a 60 ms time constant. No timestamps are shifted.',
        validation_scope='Startup stability is an estimator property, not independent metric accuracy. Original camera/table projection validation status is retained.',
        limitations=['Designed for this sequential cube-placement task with a majority of the visible reference cubes stationary.',
                    'Two agreeing reference tags are required; occlusion or simultaneous multi-object motion may remain uncertain.',
                    'Initial poses, support and held gaps are estimates/priors, not recovered measurements.',
                    'Original camera-to-image/table disagreement is not corrected by this object-only reconstruction.'])
    report['revision_parent']=str(a.result.resolve())
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.output/'INCOMPLETE').unlink()
    print(json.dumps({'output':str(a.output),'frames':len(times),
        'motion_events':[e for e in events if e['event']=='image motion confirmed'],
        'all_original_arrays_unchanged':True,'contact_mask_used':False},indent=2))


if __name__=='__main__':main()
