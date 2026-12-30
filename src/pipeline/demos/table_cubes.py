"""Explicit fixed-table, four-cube demonstration pipeline."""

from pathlib import Path

import numpy as np

from common.reporting import write_json
from preprocessing.alignment.recording import align_recording
from preprocessing.scene import prepare_scene
from reconstruction.scene import reconstruct_scene
from postprocessing.scene import export_scene
from pipeline.fitting import _check_body_timeline, _fit_body, validate_reused_body, validate_resume
from preprocessing.vision_calibration import preprocess


def run_aligned_scene(recording, session, output, target_layout, *, kalman_fusion=False, render=True,
                      body_mesh=None, c3d=None, hand_layout=None, device='auto', vision_observations=None, resume_fit=False):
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
    profile = preprocess(measurements, vision_observations)
    write_json(output.parent / 'vision_calibration.json', profile)
    print('Stage 2  Reconstructing the camera, glasses and cubes', flush=True)
    arrays, reports = reconstruct_scene(measurements, target_layout, profile)
    if c3d is not None:
        body_mesh = _fit_body(measurements.session, c3d, output.parent, device, hand_layout, arrays,
                              resume_fit=resume_fit)
        _check_body_timeline(body_mesh, measurements)
    elif body_mesh is not None:
        validate_reused_body(body_mesh, measurements, profile)
    print('Stage 3  Analyzing and exporting the reconstruction', flush=True)
    return export_scene(measurements, arrays, reports, output, target_layout, body_mesh=body_mesh, render=render)


def run_raw_scene(motive, recording, output, target_layout, *, timezone='Europe/Berlin', **options):
    output = Path(output).resolve()
    session = output / 'aligned'
    incomplete = output / 'INCOMPLETE'
    if options.get('resume_fit'):
        alignment = validate_resume(output, motive, recording, options.get('c3d'), timezone)
    else:
        output.mkdir(parents=True, exist_ok=False)
        incomplete.write_text('Raw scene processing in progress\n')
        print('Stage 1  Aligning Motive and Neon on source timestamps', flush=True)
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
