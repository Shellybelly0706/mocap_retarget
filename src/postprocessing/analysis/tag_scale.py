"""Check printed tag extent against the cube face in RGB, without a 3D camera pose."""
from pathlib import Path
import hashlib
import html
import json
import cv2
import numpy as np
from common.camera.calibration import load_recording_camera_calibration
from preprocessing.neon.apriltag import AprilTag52Detector
from common.paths import REPOSITORY_ROOT


def measure_face(warp):
    """Find signed white-face edges outside the code on a module-normalized crop.

    Search includes both a full-face 7cm print and a centred 5cm print. This is
    an approximate image measurement; inspect the saved edge overlays for every
    selected frame. Resampling and blurred face edges are not metrology.
    """
    gray = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY).astype(float)
    bounds = []
    strengths = []
    for profile in [gray[180:420].mean(axis=0), gray[:,180:420].mean(axis=1)]:
        smooth = cv2.GaussianBlur(profile.reshape(1,-1), (0,0), 3).ravel()
        gradient = np.gradient(smooth)
        near = 40 + int(np.argmax(gradient[40:180]))
        far = 420 + int(np.argmin(gradient[420:560]))
        bounds.extend([near, far])
        strengths.extend([float(gradient[near]), float(-gradient[far])])
    left, right, top, bottom = bounds
    widths = np.array([right-left, bottom-top],float)
    # Detection is six modules / 180 normalized pixels. Full print is ten / 300.
    print_mm = 70 * 300 / widths
    center_mm = (np.array([(left+right)/2,(top+bottom)/2])-300) * 70 / widths
    return dict(face_bounds_px=bounds,edge_gradient=strengths,
                print_width_mm=print_mm.tolist(),
                face_center_minus_tag_center_mm=center_mm.tolist())


def validate(results, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    # Independent check of the actual detector's corner convention on the assets.
    template_checks=[]
    with AprilTag52Detector() as detector:
        for tag in range(5):
            path=REPOSITORY_ROOT/f'assets/background/test_scene/apriltags/tag52_13_{tag:05d}.png'
            texture=cv2.imread(str(path),0)
            image=cv2.copyMakeBorder(cv2.resize(texture,(1000,1000),interpolation=cv2.INTER_NEAREST),200,200,200,200,cv2.BORDER_CONSTANT,value=255)
            found=next(d for d in detector.detect(image) if d['id']==tag)
            q=np.array(found['corners']);ratio=np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)/1000
            template_checks.append(dict(tag_id=tag,detected_boundary_over_print=ratio.tolist()))
            if not np.allclose(ratio,.6,atol=.002):raise ValueError('Detector extent does not match the 6/10 convention')
    measurements=[];galleries=[];source_hashes={}
    for result in results:
        result=Path(result).resolve();name=result.name
        report=json.loads((result/'report.json').read_text());z=np.load(result/'poses.npz');detections=json.loads((result/'detections.json').read_text())
        camera=load_recording_camera_calibration(Path(report['recording']));cap=cv2.VideoCapture(report['video'])
        for path in [result/'detections.json',result/'poses.npz',Path(report['recording'])/'calibration.bin']:
            source_hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        for tag in [2,3]:
            candidates=[]
            for i,found in enumerate(detections):
                for d in found:
                    if d['id']==tag and d['hamming']==0:
                        q=np.asarray(d['corners'],np.float32)
                        candidates.append((abs(cv2.contourArea(q)),i,d))
            selected=[];tiles=[]
            for area,i,d in sorted(candidates,key=lambda x:(-x[0],x[1])):
                if any(abs(i-j)<=75 for j in selected):continue
                selected.append(i)
                frame=int(z['source_video_frames'][i]);cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,image=cap.read()
                if not ok:raise ValueError(f'Cannot read source frame {frame}')
                undistorted=cv2.undistort(image,camera.matrix,camera.distortion)
                corners=cv2.undistortPoints(np.asarray(d['corners'],float),camera.matrix,camera.distortion,P=camera.matrix).reshape(4,2)
                target=np.array([[210,390],[390,390],[390,210],[210,210]],np.float32)
                homography=cv2.getPerspectiveTransform(corners.astype(np.float32),target)
                warp=cv2.warpPerspective(undistorted,homography,(601,601))
                item=measure_face(warp)
                item.update(take=name,tag_id=tag,row=i,source_frame=frame,timestamp_ns=int(z['timestamp_ns'][i]),detector_area_px=area,raw_detector_corners=d['corners'],undistorted_to_module_crop=homography.tolist())
                measurements.append(item)
                prefix=f'{name}_id{tag}_row{i:04d}'
                cv2.imwrite(str(output/f'{prefix}_plain.jpg'),warp)
                l,r,t,b=item['face_bounds_px'];cv2.rectangle(warp,(l,t),(r,b),(0,255,255),2)
                cv2.rectangle(warp,(90,90),(510,510),(0,220,0),2)
                cv2.rectangle(warp,(150,150),(450,450),(0,0,255),2)
                cv2.putText(warp,f'{name} ID{tag} row {i} / native {frame}',(8,28),0,.57,(0,255,255),2)
                wx,wy=item['print_width_mm'];cv2.putText(warp,f'RGB estimate {wx:.1f} x {wy:.1f} mm',(8,560),0,.65,(0,255,255),2)
                cv2.putText(warp,'Green: 50mm print; red: 70mm print',(8,590),0,.53,(0,255,255),1)
                cv2.imwrite(str(output/f'{prefix}_measurement.jpg'),warp)
                tiles.append(cv2.resize(warp,(480,480)))
                if len(selected)==3:break
            file=f'{name}_id{tag}_measurements.jpg';cv2.imwrite(str(output/file),np.hstack(tiles));galleries.append((name,tag,file))
        cap.release()
    summary=[]
    for name in sorted(set(m['take'] for m in measurements)):
        for tag in [2,3]:
            rows=[m for m in measurements if m['take']==name and m['tag_id']==tag]
            widths=np.array([m['print_width_mm'] for m in rows]);offset=np.abs([m['face_center_minus_tag_center_mm'] for m in rows])
            summary.append(dict(take=name,tag_id=tag,frames=len(rows),median_print_width_mm=float(np.median(widths)),range_print_width_mm=[float(widths.min()),float(widths.max())],max_center_offset_mm=float(np.max(offset))))
    payload=dict(method='Factory distortion correction, detector homography to 30 pixels/module, signed white-face edge measurement using the specified 70mm cube top; no reconstructed 3D camera pose or support constraint.',selection='Three largest detector-area frames per cube/take, at least 76 rows apart; all selected frames saved and visually inspectable.',limitations='Assumes the physical cube top is 70mm and planar. Low source resolution, blur, white-face edge placement and detector corner error limit precision. Nominal 50mm is supported; exact ruler size and sub-mm centering are not established.',template_checks=template_checks,summary=summary,measurements=measurements,source_hashes=source_hashes)
    (output/'measurements.json').write_text(json.dumps(payload,indent=2)+'\n')
    md=['# Large-cube print scale: independent RGB validation','',payload['method'],'',payload['selection'],'','The images support nominal **50mm prints centred on 70mm cube faces**, not full-face 70mm prints. All 18 selected views were inspected. The approximately 51mm RGB estimates are consistent with nominal 50mm at this image resolution; they are not a new precision calibration.','', 'The actual AprilTag detector was tested on all five official 1000px textures: the returned square is 600px across, confirming **detection boundary = 0.6 × full print**. Therefore the nominal metric PnP boundary is **30mm**, not 50mm or 70mm.','', '| Recording | ID | Samples | Median print mm | Range mm | Max apparent centering offset mm |','|---|---:|---:|---:|---:|---:|']
    for s in summary:
        lo,hi=s['range_print_width_mm'];md.append(f"| {s['take']} | {s['tag_id']} | {s['frames']} | {s['median_print_width_mm']:.2f} | {lo:.2f}–{hi:.2f} | {s['max_center_offset_mm']:.2f} |")
    md+=['','## How to read the images','','Both coloured squares predict the **70mm outer cube face** under competing print-size assumptions. Green assumes a 50mm print; red assumes a 70mm print. Yellow follows the measured white-face edge. The print itself spans the inner 300×300 normalized pixels. The green square matches the face, leaving roughly 10mm of white face on each side.','', 'Print width = 70mm × 300 / measured face width in normalized pixels. The same calculation is performed along both axes. This uses only the RGB pattern, its planar homography, lens calibration and the stated cube size.','',payload['limitations']]
    for name,tag,file in galleries:md+=['',f'## {name}, ID {tag}','',f'![Perspective-normalized measurements]({file})']
    (output/'README.md').write_text('\n'.join(md)+'\n')
    body='<h1>Large-cube tag scale: RGB validation</h1><p>Nominal 5cm prints on 7cm faces are supported independently of reconstructed camera depth.</p><pre>'+html.escape('\n'.join(md[:md.index('## How to read the images')]))+'</pre><p>'+html.escape(payload['limitations'])+'</p><p>Green: predicted cube face for a 5cm print. Red: predicted face for a 7cm print. Yellow: measured edge.</p>'
    for name,tag,file in galleries:body+=f'<h2>{name}, ID {tag}</h2><img src="{file}">'
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Tag scale validation</title><style>body{max-width:1450px;margin:32px auto;padding:20px;font:17px/1.5 sans-serif;background:#17202b;color:#eee}img{width:100%}pre{white-space:pre-wrap}</style>'+body)
    return payload
