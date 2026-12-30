"""Table-and-cube demo observations layered on common recording measurements."""
from dataclasses import dataclass
import cv2
import numpy as np
from common.camera.projection import RectifiedView
from common.video import read_video_frame
from preprocessing.recording import RecordingMeasurements, prepare_recording
from preprocessing.neon.apriltag import AprilTag52Detector
from preprocessing.neon.rgb_tag_tracking import fuse_tag_observations
from preprocessing.neon.table_outline import observe_table

@dataclass(frozen=True)
class SceneMeasurements(RecordingMeasurements):
    table_outlines: np.ndarray
    decoded_tags: list
    image_tags: list
    tag_sources: np.ndarray
    tag_scores: np.ndarray

def _observe_video(video, frames, calibration):
    view = RectifiedView(calibration)
    outlines = np.full((len(frames), 4, 2), np.nan)
    decoded = []
    with AprilTag52Detector() as detector:
        capture = cv2.VideoCapture(str(video))
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frames[0]))
        state = {'index': int(frames[0]) - 1}
        try:
            for i, source in enumerate(frames):
                image = read_video_frame(capture, int(source), state)
                tags = detector.detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
                decoded.append(tags)
                cube_tags = [tag['corners'] for tag in tags if tag['id'] < 4]
                seed = view.pixels(np.concatenate(cube_tags)).mean(axis=0) if cube_tags else None
                outline = observe_table(view.image(image), seed)
                if outline.quad is not None:
                    outlines[i] = outline.quad
                if i % 100 == 0:
                    print(f'Detecting image observations {i}/{len(frames)}', flush=True)
        finally:
            capture.release()
    return decoded, outlines


def prepare_scene(recording, session, *, kalman_fusion=False):
    common = prepare_recording(recording, session, kalman_fusion=kalman_fusion)
    decoded, outlines = _observe_video(common.video, common.frames, common.calibration)
    tags, sources, scores = fuse_tag_observations(common.video, common.frames, decoded)
    return SceneMeasurements(**vars(common), table_outlines=outlines, decoded_tags=decoded,
        image_tags=tags, tag_sources=sources, tag_scores=scores)
