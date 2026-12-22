"""One Neon gaze sample for both distorted camera images."""
from pathlib import Path

import cv2
import numpy as np

from preprocessing.neon.gaze import sample_gaze


class GazeOverlay:
    def __init__(self, result, recording, timestamps, calibration):
        path = Path(result) / 'gaze.npz'
        self.resolution = np.asarray(calibration.resolution)
        if path.is_file():
            with np.load(path) as data:
                self.samples = dict(data)
            if not np.array_equal(self.samples['timestamp_ns'], timestamps):
                raise ValueError('Saved gaze and video timelines differ')
        else:
            self.samples = sample_gaze(recording, timestamps, self.resolution)
        valid = self.samples['valid']
        self.enabled = bool(valid.any())

    def paint(self, image, frame):
        if self.enabled and self.samples['valid'][frame]:
            # Both delivered camera panels have the native distortion and cv2.resize pixel centres.
            xy = (self.samples['native_xy'][frame] + .5) * image.shape[1::-1] / self.resolution - .5
            point = tuple(np.rint(xy).astype(int))
            cv2.circle(image, point, 9, (20, 20, 20), 4, cv2.LINE_AA)
            cv2.circle(image, point, 9, (0, 0, 255), 2, cv2.LINE_AA)
