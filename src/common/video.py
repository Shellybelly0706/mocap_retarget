"""Read exact source video frame indices with sequential decoding and cached seeks."""
import cv2
import numpy as np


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
        state["index"] = target_index
        state["frame"] = frame
        return frame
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
