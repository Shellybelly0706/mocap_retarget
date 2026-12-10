#!/usr/bin/env python3
"""Prepare hand-proximity and gravity/contact states for cube replay."""
import argparse,sys,json,shutil
from pathlib import Path
import numpy as np,cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from utils.test_scene.contact_physics import hand_evidence,simulate_contact_replay,fit_resting_segments,STATE_NAMES
from utils.test_scene.smoothing import smooth_replay
from utils.neon.camera import load_recording_camera_calibration
from utils.avatars.table_scene import load_table_reference
from utils.test_scene.pipeline import write_json

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--result',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--camera-pose',choices=('visual','mocap'),default='visual');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'INCOMPLETE').write_text('Preparing contact replay\n')
    original=dict(np.load(a.result/'poses.npz'));z=dict(original);rep=json.loads((a.result/'report.json').read_text());d=json.loads((a.result/'detections.json').read_text());cal=load_recording_camera_calibration(Path(rep['recording']));table=np.array(load_table_reference()['T_global_from_table']);edges=np.array(rep['cube_edges_m'])
    if a.camera_pose=='mocap':
        for suffix in ('camera','cube','cube_raw','cube_valid','cube_support_correction_m'):
            z['visual_'+suffix]=z['mocap_'+suffix]
        z['cube_rgb_sources']=z['mocap_cube_rgb_sources']
    scores=np.zeros((len(d),4));visible=np.zeros_like(scores,bool);cap=cv2.VideoCapture(rep['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,int(z['source_video_frames'][0]));last=int(z['source_video_frames'][0])-1
    for i,frame in enumerate(z['source_video_frames']):
        while last<frame:ok,image=cap.read();last+=1
        if not ok:raise ValueError('Video ended early')
        scores[i],visible[i],_=hand_evidence(image,d[i],z['visual_camera'][i],z['visual_cube'][i],cal.matrix,cal.distortion,edges)
        if i%200==0:print('hand evidence',i,len(d),flush=True)
    cap.release();filtered,_,observed=smooth_replay(z,d,cal.resolution,table,edges);times=(z['timestamp_ns']-z['timestamp_ns'][0])/1e9
    rest_fits={}
    for label,targets in [('raw',z['visual_cube']),('smoothed',filtered['visual_cube'])]:
        cameras=z['visual_camera'] if label=='raw' else filtered['visual_camera']
        initial=z['visual_cube'] if label=='raw' else np.einsum('nij,nkjl->nkil',cameras@np.linalg.inv(z['visual_camera']),z['visual_cube'])
        poses,states=simulate_contact_replay(times,targets,scores,visible,observed['visual_cube'],table,edges,initial_observations=initial,cameras=cameras)
        poses,rest_fits[label]=fit_resting_segments(poses,states,initial,observed['visual_cube'],cameras,table,edges,z.get('visual_outline_anchor'))
        z['visual_cube_contact_'+label]=poses;z['cube_contact_state_'+label]=states
    z['hand_proximity_score']=scores;z['cube_image_visible']=visible
    if a.camera_pose=='mocap':
        for label in ('raw','smoothed'):
            original['mocap_cube_contact_'+label]=z['visual_cube_contact_'+label]
            original['mocap_cube_contact_state_'+label]=z['cube_contact_state_'+label]
        original['mocap_hand_proximity_score']=scores;original['mocap_cube_image_visible']=visible
        z=original
    np.savez_compressed(a.output/'poses.npz',**z)
    for name in ['detections.json','original_detections.json','imu_calibration.json','imu_analysis.json','imu_analysis.png']:
        if (a.result/name).exists():shutil.copy2(a.result/name,a.output/name)
    rep['contact_replay']=dict(source_result=str(a.result.resolve()),states=STATE_NAMES,rest_fits=rest_fits,method='RGB glove/skin proximity with cube silhouette exclusion; fixed resting poses, hand-guided measured motion, Offline constant resting-segment fits, preferring full-outline camera anchors; ray/table-plane placement and gravity/contact settling on visible release.',limitations=['Proximity is a dataset-specific contact proxy, not measured forces','Rest segment fitting uses later observations in the same interval; this is offline reconstruction','Vertical settling comes from gravity; fitted placement constrains lateral position and yaw','Initial and released resting cubes assumed upright; release treated as placement, not throwing','Missing or occluded held objects remain uncertain; no unseen motion recovered','Camera errors remain; world-rest locks may expose image misalignment rather than moving cubes to conceal it'])
    rep['contact_replay']['camera_pose']=a.camera_pose
    rep['contact_replay']['grid_use']='Initial pose seed only; subsequent motion and resting fits use the legacy contact pipeline without grid snapping'
    write_json(a.output/'report.json',rep);(a.output/'INCOMPLETE').unlink()
if __name__=='__main__':main()
