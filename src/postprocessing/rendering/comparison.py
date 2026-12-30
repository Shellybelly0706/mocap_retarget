"""Source-frame matched comparison export with the recording lens model."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np

from common.scene.geometry import TABLE_REFERENCE
from common.camera.calibration import load_recording_camera_calibration
from common.camera.projection import RectifiedView, project, table_corners, sample_polygon_edges
from postprocessing.rendering.camera import CameraMatchedRenderer


def ffmpeg_binary():
    """Use PATH or the active interpreter's conda environment, on each OS."""
    found=shutil.which('ffmpeg')
    if found:return found
    directory=Path(sys.executable).parent
    for name in ('ffmpeg','ffmpeg.exe'):
        candidate=directory/name
        if candidate.is_file():return str(candidate)
    raise FileNotFoundError('FFmpeg is missing; install/update the supported mocap_torch environment')


def render_comparison(output):
    output = Path(output)
    destination = output / 'mocap'  # Keep the existing movie path.
    destination.mkdir(exist_ok=True)
    report = json.loads((output / 'report.json').read_text())
    with np.load(output / 'poses.npz') as source:
        cubes = source['mocap_cube_tracking']
        z = {key: source[key] for key in ('calibrated_camera', 'calibrated_glasses', 'calibrated_table_error_px',
                                         'wear_head_valid', 'timestamp_ns', 'source_video_frames', 'table_quad')}
    frames=z['source_video_frames'];factory=load_recording_camera_calibration(Path(report['recording']));view=RectifiedView(factory)
    from postprocessing.rendering.gaze import GazeOverlay
    gaze = GazeOverlay(output, report['recording'], z['timestamp_ns'], factory)
    table=np.array(json.loads(TABLE_REFERENCE.read_text())['T_global_from_table']);corners=table_corners(table)
    renderer=CameraMatchedRenderer(view.matrix,view.size,marker_glasses=True,body_mesh=report.get('body_mesh'),target_layout=report.get('target_layout'));renderer.set_cube_print_widths(report['cube_printed_widths_m']);cap=cv2.VideoCapture(report['video']);last=-1
    writer=cv2.VideoWriter(str(destination/'comparison_source.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),float(1e9/np.median(np.diff(z['timestamp_ns']))),(1920,528));assert writer.isOpened()
    samples={0,60,194,245,477,535,838,len(frames)-1};panels=[]
    try:
        for i,f in enumerate(frames):
            while last<f:ok,im=cap.read();last+=1
            if not ok:raise ValueError('Video ended during render')
            real=cv2.resize(im,view.size);pose=z['calibrated_camera'][i]
            sim=np.zeros_like(real)
            renderer.set_body_frame(i)
            renderer.set_marker_glasses(z['calibrated_glasses'][i])
            if np.isfinite(pose).all():rgb,_=renderer.render(pose,cubes[i],hold=False,segmentation=False);sim=view.raw_image(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),source_matrix=renderer.pixel_matrix)
            gaze.paint(real, i)
            if np.isfinite(pose).all():
                gaze.paint(sim, i)
            overlay=cv2.addWeighted(real,.5,sim,.5,0)
            if np.isfinite(pose).all():
                xy=project(sample_polygon_edges(corners),pose,view.raw_matrix,factory.distortion)
                if np.isfinite(xy).all():cv2.polylines(overlay,[np.rint(np.clip(xy,-10000,10000)).astype('int32')],True,(255,0,255),1,cv2.LINE_AA)
            q=z['table_quad'][i]
            if np.isfinite(q).all():cv2.polylines(overlay,[np.rint(view.raw_pixels(sample_polygon_edges(q))).astype('int32')],True,(0,255,255),1,cv2.LINE_AA)
            tiles=[]
            sim_title = 'SIM / VISION CALIBRATION + CUBE TRACKS'
            for title,img in [('REAL NEON',real),(sim_title,sim),('50% OVERLAY: yellow observed / magenta predicted',overlay)]:
                tile=np.pad(img,((48,0),(0,0),(0,0)),constant_values=20);cv2.putText(tile,title,(8,18),0,.45,(255,255,255),1,cv2.LINE_AA)
                cv2.putText(tile,f'row {i} | native {f} | error {z["calibrated_table_error_px"][i]:.1f}px | head valid {int(z["wear_head_valid"][i])}',(8,38),0,.4,(230,230,230),1,cv2.LINE_AA);tiles.append(tile)
            combined=np.hstack(tiles);writer.write(combined)
            if i in samples:cv2.imwrite(str(destination/f'comparison_{i:04d}.jpg'),combined)
            if i%200==0:print(output.name,'render',i,len(frames),flush=True)
    finally:writer.release();cap.release();renderer.close()
    subprocess.run([ffmpeg_binary(),'-v','error','-i',str(destination/'comparison_source.mp4'),'-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(destination/'comparison.mp4')],check=True)
    (destination/'comparison_source.mp4').unlink()
    heading = 'Vision calibration comparison'
    calibration = report['vision_calibration']
    table_error = calibration['heldout_table_corner_error_px']
    status = calibration['validation_status']
    (destination/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{background:#17202b;color:white;font:16px sans-serif}img,video{max-width:100%}pre{white-space:pre-wrap}</style><h1>'+heading+'</h1><p>'+status+' | '+report['table_metric_scope']+'</p><video controls src="comparison.mp4"></video>'+''.join(f'<p>Row {i}</p><img src="comparison_{i:04d}.jpg">' for i in sorted(samples) if (destination/f'comparison_{i:04d}.jpg').exists())+'<pre>'+json.dumps(table_error,indent=2)+'</pre>')
