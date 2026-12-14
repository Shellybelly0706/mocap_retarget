"""Compare the old full-face scale with RGB-supported 5cm prints; preserve results."""
from pathlib import Path
import json,sys
import numpy as np,cv2
from utils.neon.camera import load_recording_camera_calibration
from utils.neon.real2sim.projection import RectifiedView
from utils.neon.real2sim.rendering import CameraMatchedRenderer
from utils.neon.cube_reconstruction import reconstruct_cubes
from utils.test_scene.pipeline import ROOT,stats,write_json

def compare(directory,output):
    directory=Path(directory);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    report=json.loads((directory/'report.json').read_text());z=np.load(directory/'poses.npz');detections=json.loads((directory/'detections.json').read_text());cal=load_recording_camera_calibration(Path(report['recording']));view=RectifiedView(cal)
    table=np.array(json.loads((ROOT/'assets/background/test_scene/table_reference.json').read_text())['T_global_from_table']);edges=np.array([.05,.05,.07,.07]);results={};models={}
    for name,widths in [('legacy_full_face_5_7cm',edges),('rgb_supported_all_5cm',np.full(4,.05))]:
        refs=[dict(tag_id=j,cube_edge_m=float(e),detection_boundary_m=float(widths[j]*.6)) for j,e in enumerate(edges)]
        poses,raw,valid,err,correction,_=reconstruct_cubes(detections,z['visual_camera'],np.full_like(z['visual_camera'],np.nan),cal.matrix,cal.distortion,table,edges,boundary_reference=refs,max_hamming=1)
        last=z['visual_cube'][0].copy()
        for i in range(len(poses)):
            for j in range(4):
                if valid[i,j]:last[j]=poses[i,j]
                poses[i,j]=last[j]
        results[name]=dict(printed_widths_m=widths,large_cube_support_correction_m=stats(correction[:,2:]),initial_large_cube_support_correction_m=stats(correction[:30,2:]),acceptance='Nominal 5cm supported by user clarification and independent RGB face ratios' if name.startswith('rgb_supported') else 'Superseded full-face print assumption')
        models[name]=poses
    renderer=CameraMatchedRenderer(view.matrix,view.size);cap=cv2.VideoCapture(report['video']);frames=z['source_video_frames']
    for row in [0,min(194,len(frames)-1),min(477,len(frames)-1),len(frames)-1]:
        if not np.isfinite(z['visual_camera'][row]).all():continue
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[row]));ok,img=cap.read();assert ok;real=cv2.resize(img,(640,480));tiles=[]
        for name,img in [('REAL NEON',real)]:
            tile=np.pad(img,((50,0),(0,0),(0,0)),constant_values=20);cv2.putText(tile,name,(8,20),0,.5,(255,255,255),1);tiles.append(tile)
        for name,widths in [('legacy_full_face_5_7cm',edges),('rgb_supported_all_5cm',np.full(4,.05))]:
            for j,cube in enumerate(renderer.names):
                geom=renderer.model.geom(f'{cube}_apriltag_{j}').id;renderer.model.geom_size[geom,:2]=widths[j]/2
            rgb,_=renderer.render(z['visual_camera'][row],models[name][row],hold=False,segmentation=False);sim=view.raw_image(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),source_matrix=renderer.pixel_matrix);overlay=cv2.addWeighted(real,.5,sim,.5,0)
            tile=np.pad(overlay,((50,0),(0,0),(0,0)),constant_values=20);cv2.putText(tile,name+' | SAME visual camera',(8,18),0,.43,(255,255,255),1);cv2.putText(tile,'5cm supported by RGB face ratios; 7cm is the old assumption',(8,38),0,.39,(0,210,255),1);tiles.append(tile)
        cv2.imwrite(str(output/f'comparison_{row:04d}.jpg'),np.hstack(tiles))
    renderer.close();cap.release();write_json(output/'scale_comparison.json',results)
    return results
