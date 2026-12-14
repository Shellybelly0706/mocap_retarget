"""Orchestrate the three stages of the mounted Neon scene pipeline."""

from pathlib import Path

import numpy as np

from common.reporting import write_json
from preprocessing.alignment.recording import align_recording
from preprocessing.scene import prepare_scene
from reconstruction.scene import reconstruct_scene
from postprocessing.scene import export_scene


def _check_body_timeline(body_mesh, measurements):
    with np.load(body_mesh) as cached:
        if (not np.array_equal(cached['timestamp_ns'], measurements.timestamps)
                or not np.array_equal(cached['source_video_frames'], measurements.frames)):
            raise ValueError('Body cache does not match the authoritative source timeline')


def _fit_body(session, c3d, destination, device, hand_layout):
    from reconstruction.smplx.aligned import fit_aligned_body

    body = destination / 'body'
    print('Fitting the aligned SMPL-X body', flush=True)
    fit_aligned_body(session, c3d, body, device=device)
    if hand_layout is not None:
        from reconstruction.smplx.aligned_hands import reconstruct_aligned_hands

        hands = destination / 'hands'
        print('Reconstructing hands from the explicit marker layout', flush=True)
        reconstruct_aligned_hands(body, c3d, hand_layout, hands, device=device)
        body = hands
    return body / 'body_global.npz'


def run_aligned_scene(recording, session, output, target_layout, *, kalman_fusion=False, render=True,
                      body_mesh=None, c3d=None, hand_layout=None, device='auto'):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if render:
        from postprocessing.rendering.comparison import ffmpeg_binary
        ffmpeg_binary()
    if c3d is not None and body_mesh is not None:
        raise ValueError('Choose a C3D fit or supply a fitted body mesh')
    if hand_layout is not None and c3d is None:
        raise ValueError('A hand layout requires a C3D body fit')
    print('Stage 1  Preprocessing aligned observations and checking outliers', flush=True)
    measurements = prepare_scene(recording, session, kalman_fusion=kalman_fusion)
    print('Stage 2  Reconstructing the camera, glasses and cubes', flush=True)
    if c3d is not None:
        body_mesh = _fit_body(measurements.session, c3d, output.parent, device, hand_layout)
    if body_mesh is not None:
        _check_body_timeline(body_mesh, measurements)
    arrays, reports = reconstruct_scene(measurements, target_layout)
    print('Stage 3  Analyzing and exporting the reconstruction', flush=True)
    return export_scene(measurements, arrays, reports, output, target_layout, body_mesh=body_mesh, render=render)


def run_raw_scene(motive, recording, output, target_layout, *, timezone='Europe/Berlin', **options):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    incomplete = output / 'INCOMPLETE'
    incomplete.write_text('Raw scene processing in progress\n')
    print('Stage 1  Aligning Motive and Neon on source timestamps', flush=True)
    session = output / 'aligned'
    alignment = align_recording(motive, recording, session, timezone=timezone)
    scene = output / 'scene'
    report = run_aligned_scene(recording, session, scene, target_layout, **options)
    summary = dict(input_motive=str(Path(motive).resolve()), recording=str(Path(recording).resolve()),
        aligned=str(session), scene=str(scene), frame_count=alignment['frame_count'], pipeline=report['processing_pipeline'],
        camera_sha256=report['object_tracking']['camera_array_sha256'], validation_status=report['validation_status'],
        body_mesh=report['body_mesh'])
    write_json(output / 'processing.json', summary)
    incomplete.unlink()
    return summary
