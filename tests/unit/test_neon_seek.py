"""Frame-number seeks must not propagate a wrong decoded image into replay."""
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from common.video import native_video_state, read_video_frame


class InaccurateSeek:
    def __init__(self, error):
        self.error = error
        self.index = 0

    def set(self, prop, index):
        assert prop == cv2.CAP_PROP_POS_FRAMES
        self.index = index + self.error if index else 0
        return True

    def get(self, prop):
        assert prop == cv2.CAP_PROP_POS_MSEC
        return (self.index - 1) * 33.343

    def read(self):
        self.index += 1
        return True, np.array([self.index - 1])


class TestNativeSeek(unittest.TestCase):
    def test_seek_then_continue(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / 'Neon.mp4'
            times = 10**18 + np.arange(600, dtype='<i8') * 33343000
            times.tofile(video.with_suffix('.time'))
            for error in (-1, 0, 1):
                state = native_video_state(video)
                capture = InaccurateSeek(error)
                for target in [400, 401, 401, 255, 256, 1]:
                    self.assertEqual(read_video_frame(capture, target, state).item(), target)
                    self.assertEqual(state['index'], target)
