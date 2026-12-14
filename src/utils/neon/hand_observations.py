"""Stateless visible-hand observations; never fills an image or tracking gap."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import zipfile

import cv2
import numpy as np


@dataclass(frozen=True)
class HandObservationSettings:
    presence_threshold: float = .8
    crop_scales: tuple = (1.6, 1.9)
    minimum_visible_landmarks: int = 17
    maximum_crop_disagreement_palms: float = .15
    maximum_wrist_disagreement_palms: float = .7
    minimum_consecutive_frames: int = 3

    def validate(self):
        if not 0<self.presence_threshold<=1:raise ValueError('Invalid presence threshold')
        if len(self.crop_scales)!=2 or not all(np.isfinite(s) and s>1 for s in self.crop_scales):
            raise ValueError('Exactly two positive expanded crops are required')
        if not 1<=self.minimum_visible_landmarks<=21 or self.minimum_consecutive_frames<1:
            raise ValueError('Invalid visibility/persistence settings')
        if min(self.maximum_crop_disagreement_palms,self.maximum_wrist_disagreement_palms)<=0:
            raise ValueError('Disagreement limits must be positive')


def visible_hand(points, size, minimum=17):
    points=np.asarray(points)
    inside=np.isfinite(points).all(-1) & (points[:,0]>=0) & (points[:,0]<size[0]) & (points[:,1]>=0) & (points[:,1]<size[1])
    return bool(inside[0] and inside.sum()>=minimum)


def hand_crop(points, scale, size=224):
    """Mocap provides only ROI and rotation, never the inferred landmarks."""
    points=np.asarray(points)
    if not np.isfinite(points).all():return None
    direction=points[[5,9,13,17]].mean(0)-points[0]
    length=np.linalg.norm(direction)
    if length<8:return None
    up=direction/length;right=np.array([-up[1],up[0]])
    extent=max(np.ptp(points,axis=0))*scale
    if extent<50:return None
    center=(points.min(0)+points.max(0))/2
    matrix=np.stack([right,-up])*size/extent
    return np.c_[matrix,np.array([size/2,size/2])-matrix@center]


def consecutive_evidence(mask, minimum=3):
    """Require observed runs, without propagating through absent observations."""
    result=np.zeros_like(mask,dtype=bool)
    for side in range(mask.shape[1]):
        padded=np.r_[False,mask[:,side],False]
        edges=np.flatnonzero(padded[1:]!=padded[:-1])
        for start,end in edges.reshape(-1,2):
            if end-start>=minimum:result[start:end,side]=True
    return result


def validate_pair(points, predictions, presences, size, settings=None):
    cfg=settings or HandObservationSettings()
    if not visible_hand(points,size,cfg.minimum_visible_landmarks):return False,'outside image'
    if not np.isfinite(presences).all() or np.min(presences)<cfg.presence_threshold:return False,'low hand presence'
    palm=max(np.linalg.norm(points[[5,9,13,17]].mean(0)-points[0]),8.)
    predictions=np.asarray(predictions)
    if not np.isfinite(predictions).all():return False,'nonfinite landmarks'
    if not all(visible_hand(p,size,21) for p in predictions):return False,'clipped inferred hand'
    disagreement=np.linalg.norm(predictions[0]-predictions[1],axis=1).mean()/palm
    if disagreement>cfg.maximum_crop_disagreement_palms:return False,'crop disagreement'
    if np.linalg.norm(predictions.mean(0)[0]-points[0])/palm>cfg.maximum_wrist_disagreement_palms:return False,'wrist mismatch'
    return True,'candidate'


def extract_hand_observations(scene,hints,model_path,output,settings=None):
    """Run official Tasks detection and mocap-guided official landmark inference.

    Model coordinates are predictions, including its monocular depth. Neither
    the world landmarks nor a high presence score are motion-capture truth.
    """
    import mediapipe as mp
    from ai_edge_litert.interpreter import Interpreter
    cfg=settings or HandObservationSettings()
    cfg.validate()
    scene,hints,model_path,output=map(Path,(scene,hints,model_path,output))
    if output.exists():raise FileExistsError(output)
    report=json.loads((scene/'report.json').read_text())
    with np.load(scene/'poses.npz') as z:
        frames=z['source_video_frames'];stamps=z['timestamp_ns']
    if len(frames)==0 or not np.all(np.diff(frames)>0) or not np.all(np.diff(stamps)>0):
        raise ValueError('Expected a nonempty increasing authoritative timeline')
    with np.load(hints) as z:
        if not np.array_equal(frames,z['source_video_frames']) or not np.array_equal(stamps,z['timestamp_ns']):
            raise ValueError('Hand hints do not use the exact scene timeline')
        projected=z['uv']
    if projected.shape!=(len(frames),2,21,2):raise ValueError('Expected two 21-landmark hand hints per frame')
    output.mkdir(parents=True);(output/'INCOMPLETE').write_text('Visible-hand extraction in progress\n')
    with zipfile.ZipFile(model_path) as bundle:
        model_bytes=bundle.read('hand_landmarks_detector.tflite')
    runtime=Interpreter(model_content=model_bytes,num_threads=2);runtime.allocate_tensors()
    inputs=runtime.get_input_details();outputs={item['name']:item for item in runtime.get_output_details()}
    if tuple(inputs[0]['shape'])!=(1,224,224,3) or inputs[0]['dtype']!=np.float32:
        raise ValueError('Unsupported official hand-model tensor contract')
    options=mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),num_hands=2,
        min_hand_detection_confidence=.5,min_hand_presence_confidence=.5)
    n=len(frames);variants=len(cfg.crop_scales)
    presence=np.full((n,2,variants),np.nan)
    category=np.full_like(presence,np.nan)
    pixels=np.full((n,2,variants,21,2),np.nan)
    world=np.full((n,2,variants,21,3),np.nan)
    crops=np.full((n,2,variants,2,3),np.nan)
    candidate=np.zeros((n,2),bool);eligible=np.zeros_like(candidate)
    reasons=np.full((n,2),'outside image',dtype='<U32')
    raw=[];counts=[];cap=cv2.VideoCapture(report['video']);last=-1
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        try:
            for i,frame in enumerate(frames):
                while last<frame:
                    ok,image=cap.read();last+=1
                    if not ok:raise ValueError('Native video ended before requested source frame')
                height,width=image.shape[:2];size=(width,height)
                detected=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))))
                found=[]
                for label,lm,xyz in zip(detected.handedness,detected.hand_landmarks,detected.hand_world_landmarks):
                    found.append(dict(side=label[0].category_name,handedness_score=float(label[0].score),
                        uv=[[p.x*width,p.y*height] for p in lm],world=[[p.x,p.y,p.z] for p in xyz]))
                raw.append(found);counts.append(len(found))
                for side in range(2):
                    points=projected[i,side]
                    if not visible_hand(points,size,cfg.minimum_visible_landmarks):continue
                    eligible[i,side]=True
                    for variant,scale in enumerate(cfg.crop_scales):
                        affine=hand_crop(points,scale)
                        if affine is None:continue
                        crops[i,side,variant]=affine
                        crop=cv2.warpAffine(image,affine,(224,224),borderMode=cv2.BORDER_REPLICATE)
                        tensor=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)[None].astype(np.float32)/255.
                        runtime.set_tensor(inputs[0]['index'],tensor);runtime.invoke()
                        def value(name):return runtime.get_tensor(outputs[name]['index']).copy()
                        presence[i,side,variant]=value('Identity_1').item()
                        category[i,side,variant]=value('Identity_2').item()
                        xy=value('Identity').reshape(21,3)[:,:2]
                        pixels[i,side,variant]=np.c_[xy,np.ones(21)]@cv2.invertAffineTransform(affine).T
                        local=value('Identity_3').reshape(21,3)
                        rotation=affine[:,:2]/np.linalg.norm(affine[0,:2])
                        local[:,:2]=local[:,:2]@rotation
                        world[i,side,variant]=local
                    candidate[i,side],reasons[i,side]=validate_pair(points,pixels[i,side],presence[i,side],size,cfg)
                if i%100==0:print('MediaPipe visible hands',i,n,'candidates',candidate[:i+1].sum(0).tolist(),flush=True)
        finally:cap.release()
    accepted=consecutive_evidence(candidate,cfg.minimum_consecutive_frames)
    reasons[candidate & ~accepted]='isolated detection'
    reasons[accepted]='visual evidence'
    uv=pixels.mean(2);xyz=world.mean(2)
    # Missing visual measurements remain NaN. Raw rejected predictions are saved
    # separately for audit, never silently promoted to observations.
    uv[~accepted]=np.nan;xyz[~accepted]=np.nan
    np.savez_compressed(output/'observations.npz',uv=uv,world=xyz,accepted=accepted,
        candidate=candidate,eligible=eligible,presence=presence,handedness_binary_score=category,
        raw_uv=pixels,raw_world=world,crop_affines=crops,reasons=reasons,
        source_video_frames=frames,timestamp_ns=stamps,full_frame_detection_count=counts)
    (output/'full_frame_detections.json').write_text(json.dumps(raw)+'\n')
    summary=dict(settings=asdict(cfg),frames=n,hands=['left','right'],
        full_frame_detections=int(sum(counts)),full_frame_detected_frames=int(np.count_nonzero(counts)),
        crop_eligible_hand_frames=eligible.sum(0).tolist(),candidate_hand_frames=candidate.sum(0).tolist(),
        accepted_hand_frames=accepted.sum(0).tolist(),
        rejection_counts={str(reason):int(np.sum(reasons==reason)) for reason in np.unique(reasons)},
        model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        model_url='https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
        mediapipe_version=mp.__version__,
        policy='Stateless same-frame inference; two mocap-guided crops must agree and pass presence, image bounds, wrist and consecutive-observation gates. No gap filling.',
        confidence_scope='Presence and handedness scores are different; handedness is not landmark visibility. Individual occluded landmarks remain model predictions.',
        camera_changed=False,timestamps_changed=False,
        source_scene=str(scene.resolve()),source_hints_sha256=hashlib.sha256(hints.read_bytes()).hexdigest())
    (output/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
    (output/'INCOMPLETE').unlink();return summary
