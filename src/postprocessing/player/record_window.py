"""Record the Tk player on a private X display using the saved frame timestamps."""
from contextlib import contextmanager
from fractions import Fraction
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile

import av
from PIL import ImageGrab


@contextmanager
def private_display():
    server = shutil.which('Xvfb') or shutil.which('Xephyr')
    if not server or not shutil.which('xauth'):
        raise RuntimeError('Player recording requires Xvfb or Xephyr, and xauth.')
    size = ['-screen', '0', '1760x1080x24'] if Path(server).name == 'Xvfb' else ['-screen', '1760x1080']
    with tempfile.TemporaryDirectory() as directory:
        authority = Path(directory) / 'Xauthority'
        authority.touch(mode=0o600)
        cookie = secrets.token_hex(16)

        def authorize(display):
            subprocess.run(['xauth', '-f', str(authority)], input=f'add {display} . {cookie}\n',
                           text=True, check=True, stdout=subprocess.DEVNULL)

        authorize(':0')
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd) as ready:
            try:
                process = subprocess.Popen([server, '-displayfd', str(write_fd), '-auth', str(authority),
                                            '-nolisten', 'tcp', '-noreset', *size], pass_fds=(write_fd,))
            finally:
                os.close(write_fd)
            try:
                number = ready.readline().strip()
                if not number.isdigit():
                    raise RuntimeError('Could not start the private X display for the player.')
                display = ':' + number
                authorize(display)
                previous = {key: os.environ.get(key) for key in ('DISPLAY', 'XAUTHORITY')}
                os.environ.update(DISPLAY=display, XAUTHORITY=str(authority))
                try:
                    yield display
                finally:
                    for key, value in previous.items():
                        if value is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = value
            finally:
                process.terminate()
                process.wait()


def record_player(result, destination, player_class, start=0, camera_pose=None, vision_profile=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    time_base = Fraction(1, 1_000_000)
    with private_display() as display:
        player = player_class(result, start, camera_pose, vision_profile)
        try:
            player.root.after_cancel(player._tick_after)
            player._tick_after = None
            player.root.geometry('1600x940+0+0')
            player.root.update()
            player.playing = True
            first = player.index
            stamps = player.scene.z['timestamp_ns']
            with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
                movie = Path(directory) / 'recording.mp4'
                with av.open(str(movie), 'w', options={'movflags': '+faststart'}) as writer:
                    stream = writer.add_stream('libx264', rate=30)
                    stream.width, stream.height, stream.pix_fmt = 1600, 940, 'yuv420p'
                    stream.time_base = stream.codec_context.time_base = time_base
                    stream.codec_context.thread_count = 4
                    stream.options = {'crf': '19', 'preset': 'fast'}
                    for index in range(first, len(stamps)):
                        player.index = index
                        player.refresh()
                        player.video_window.draw()
                        player.sim_window.draw()
                        player.root.update()
                        x, y = player.root.winfo_rootx(), player.root.winfo_rooty()
                        image = ImageGrab.grab((x, y, x + stream.width, y + stream.height), xdisplay=display)
                        frame = av.VideoFrame.from_image(image)
                        frame.pts = (int(stamps[index]) - int(stamps[first]) + 500) // 1000
                        frame.time_base = time_base
                        for packet in stream.encode(frame):
                            writer.mux(packet)
                        if (index - first) % 300 == 0:
                            print(f'{destination.name}: frame {index + 1}/{len(stamps)}', flush=True)
                    for packet in stream.encode():
                        writer.mux(packet)
                movie.replace(destination)
        finally:
            player.close()
