"""Read exact source video frame indices with sequential decoding and cached seeks."""
from pathlib import Path

import cv2
import numpy as np


def native_video_state(path):
    """Use native frame times to verify decoder seeks on variable-rate Neon video."""
    sidecar = Path(path).with_suffix('.time')
    if not sidecar.is_file():
        return {}
    times = np.fromfile(sidecar, dtype='<i8')
    if len(times) < 2 or (np.diff(times) <= 0).any():
        return {}
    return {'native_ms': (times - times[0]) / 1e6}


def read_video_frame(
    capture: cv2.VideoCapture,
    target_index: int,
    state: dict[str, object],
) -> np.ndarray:
    current_index = int(state.get("index", -1))
    current_frame = state.get("frame")
    if target_index < current_index or target_index - current_index > 120:
        capture.set(cv2.CAP_PROP_POS_FRAMES, target_index)
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"无法读取 Neon 视频第 {target_index} 帧")
        current_index, current_frame = target_index, frame
        times = state.get('native_ms')
        if times is not None and 0 <= target_index < len(times):
            # A frame-number seek may return the preceding image while reporting
            # the requested index. Only trust a close, unique presentation time.
            pts = capture.get(cv2.CAP_PROP_POS_MSEC)
            actual = int(np.argmin(np.abs(times - pts)))
            if np.isfinite(pts) and abs(times[actual] - pts) < 2 and 0 < actual <= target_index:
                current_index = actual
            else:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
                    raise ValueError('Cannot rewind Neon video to verify source frame')
                current_index, current_frame = -1, None
    while current_index < target_index:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"无法读取 Neon 视频第 {current_index + 1} 帧")
        current_index += 1
        current_frame = frame
    if current_frame is None:
        capture.set(cv2.CAP_PROP_POS_FRAMES, target_index)
        ok, current_frame = capture.read()
        if not ok:
            raise ValueError(f"无法读取 Neon 视频第 {target_index} 帧")
        current_index = target_index
    state["index"] = current_index
    state["frame"] = current_frame
    return np.asarray(current_frame)
