"""Matched recording and simulated MuJoCo frames for a visual check."""
from pathlib import Path
import subprocess

import cv2
import mujoco as mj
import numpy as np

from postprocessing.rendering.comparison import ffmpeg_binary


def render(scene, output):
    movie = Path(scene).parent / "aligned/front_camera_aligned.mp4"
    with np.load(output / "hand_motion.npz") as archive:
        rows, frames = archive["source_rows"], archive["source_video_frames"]
        segments, sides = archive["clip_id"], archive["active_hand"]
    with np.load(output / "physics.npz") as simulation:
        np.testing.assert_array_equal(rows, simulation["source_rows"])
        qpos = simulation["qpos"]
    model = mj.MjModel.from_xml_path(str(output / "hand_motion.xml"))
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(model, camera)
    video = cv2.VideoCapture(str(movie))
    if not video.isOpened() or int(video.get(cv2.CAP_PROP_FRAME_COUNT)) <= rows[-1]:
        raise ValueError(f"Missing aligned source video at {movie}")
    cmd = [ffmpeg_binary(), "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", "1280x536", "-r", str(video.get(cv2.CAP_PROP_FPS)), "-i", "-", "-an", "-c:v",
           "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(output / "comparison.mp4")]
    canvas = np.zeros((536, 1280, 3), np.uint8)
    canvas[:56] = (32, 27, 24)
    video.set(cv2.CAP_PROP_POS_FRAMES, int(rows[0]))
    cursor = int(rows[0])
    try:
        with mj.Renderer(model, height=480, width=640, max_geom=12000) as renderer, \
                subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for i, row in enumerate(rows):
                while cursor < row:
                    if not video.grab():
                        raise ValueError(f"Aligned video ended at row {cursor}")
                    cursor += 1
                ok, image = video.read()
                if not ok:
                    raise ValueError(f"Missing video row {row}")
                cursor += 1
                data.qpos[:] = qpos[i]
                mj.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                canvas[56:, :640] = cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA)
                canvas[56:, 640:] = renderer.render()[:, :, ::-1]
                canvas[:56] = (32, 27, 24)
                for x, label in ((20, f"1210/3    Neon {frames[i]}     {sides[i].upper()}   /   {segments[i]+1:02d}"),
                                 (660, "KINOVA + LEAP     Physics replay")):
                    cv2.putText(canvas, label, (x, 35), cv2.FONT_HERSHEY_SIMPLEX, .68, (247, 242, 231), 1, cv2.LINE_AA)
                encoder.stdin.write(canvas.tobytes())
        if encoder.returncode:
            raise RuntimeError("Comparison export failed")
    finally:
        video.release()
