"""Timestamp-preserving replay export for generic camera/body/hand recordings."""
from fractions import Fraction
from pathlib import Path
import av
import cv2
import mujoco
import numpy as np
import json


def render_recording_comparison(output):
    from postprocessing.player.recording import RecordingScene
    from postprocessing.rendering.skeleton import draw_hand_skeleton
    output = Path(output)
    report = json.loads((output / 'report.json').read_text())
    if report.get('pipeline_kind') == 'recording':
        scene = RecordingScene(output)
    else:
        from postprocessing.player.scene import Scene
        scene = Scene(output, camera_pose='mocap')
    observer = mujoco.Renderer(scene.model, height=480, width=640, max_geom=20000)
    frames, stamps = scene.z['source_video_frames'], scene.z['timestamp_ns']
    destination = output / 'comparison.mp4'
    samples = set(np.linspace(0, len(frames) - 1, 4).round().astype(int))
    try:
        with av.open(scene.report['video']) as source, av.open(str(destination), 'w') as writer:
            stream = writer.add_stream('libx264', rate=30)
            stream.width, stream.height, stream.pix_fmt = 1920, 516, 'yuv420p'
            stream.time_base = stream.codec_context.time_base = Fraction(1, 1_000_000)
            stream.codec_context.thread_count = 4
            stream.options = {'crf': '20', 'preset': 'fast'}
            index = 0
            for native, video_frame in enumerate(source.decode(video=0)):
                if native < frames[index]:
                    continue
                if native != frames[index]:
                    raise ValueError('Native video/frame mapping mismatch')
                scene.set_frame(index)
                observer.update_scene(scene.data, camera=scene.camera, scene_option=scene.options)
                scene.add_overlay(observer.scene)
                observed = cv2.cvtColor(observer.render(), cv2.COLOR_RGB2BGR)
                observed = draw_hand_skeleton(observed, scene.renderer.body_mesh, index, observer.scene)
                real = cv2.resize(video_frame.to_ndarray(format='bgr24'), (640, 480))
                scene.gaze.paint(real, index)
                panels = []
                for title, image in [('Reconstructed body and hands', observed), ('Original Neon video', real), ('Reconstructed camera view', scene.sim)]:
                    panel = np.pad(image, ((36, 0), (0, 0), (0, 0)), constant_values=20)
                    cv2.putText(panel, f'{title} | source {native}', (8, 24), 0, .55, (255, 255, 255), 1, cv2.LINE_AA)
                    panels.append(panel)
                combined = np.hstack(panels)
                frame = av.VideoFrame.from_ndarray(combined, format='bgr24')
                frame.pts = (int(stamps[index]) - int(stamps[0]) + 500) // 1000
                frame.time_base = Fraction(1, 1_000_000)
                for packet in stream.encode(frame):
                    writer.mux(packet)
                if index in samples:
                    cv2.imwrite(str(output / f'comparison_{index:04d}.jpg'), combined)
                if index % 200 == 0:
                    print(f'{output.parent.name}: rendering {index}/{len(frames)}', flush=True)
                index += 1
                if index == len(frames):
                    break
            if index != len(frames):
                raise ValueError('Native video ended before the aligned reconstruction')
            for packet in stream.encode():
                writer.mux(packet)
    finally:
        observer.close()
        scene.renderer.close()
        scene.z.close()
    return destination
