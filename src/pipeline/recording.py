"""General camera/body/hand reconstruction without task-specific object priors."""
from pathlib import Path
import hashlib
import numpy as np

from common.reporting import write_json
from preprocessing.alignment.recording import align_recording
from preprocessing.recording import prepare_recording
from reconstruction.camera.trajectories import reconstruct_camera
from pipeline.fitting import _check_body_timeline, _fit_body, validate_reused_body, validate_resume
from preprocessing.vision_calibration import preprocess
from postprocessing.recording import export_recording


def run_aligned_recording(recording, session, output, *, kalman_fusion=False, render=True,
                          body_mesh=None, c3d=None, hand_layout=None, device='auto', vision_observations=None, resume_fit=False, background='none', scene_asset=None):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if background not in ('none', 'table'):
        raise ValueError('Recording background must be none or table')
    if body_mesh is not None and c3d is not None:
        raise ValueError('Choose a C3D fit or an existing body mesh')
    if hand_layout is not None and c3d is None:
        raise ValueError('A hand layout requires a C3D body fit')
    if scene_asset is not None and not Path(scene_asset).is_file():
        raise FileNotFoundError(scene_asset)
    print('Stage 1  Preparing vision_calibration and optional comparisons', flush=True)
    measurements = prepare_recording(recording, session, kalman_fusion=kalman_fusion)
    profile = preprocess(measurements, vision_observations)
    write_json(output.parent / 'vision_calibration.json', profile)
    print('Stage 2  Reconstructing head-driven glasses and camera', flush=True)
    arrays, reports = reconstruct_camera(measurements, profile)
    arrays.update(timestamp_ns=measurements.timestamps, source_video_frames=measurements.frames,
                  raw_markers=measurements.raw_points, raw_marker_names=measurements.raw_names)
    if c3d is not None:
        body_mesh = _fit_body(measurements.session, c3d, output.parent, device, hand_layout, arrays,
                              resume_fit=resume_fit)
        _check_body_timeline(body_mesh, measurements)
    elif body_mesh is not None:
        validate_reused_body(body_mesh, measurements, profile)
    print('Stage 3  Exporting synchronized recording replay', flush=True)
    return export_recording(measurements, arrays, reports, output, body_mesh=body_mesh,
                            render=render, background=background, scene_asset=scene_asset)


def run_raw_recording(motive, recording, output, target_layout=None, *, timezone='Europe/Berlin', **options):
    if target_layout is not None:
        raise ValueError('A cube layout belongs to --pipeline table-cubes-demo')
    output = Path(output).resolve()
    session = output / 'aligned'
    incomplete = output / 'INCOMPLETE'
    if options.get('resume_fit'):
        validate_resume(output, motive, recording, options.get('c3d'), timezone)
    else:
        output.mkdir(parents=True, exist_ok=False)
        incomplete.write_text('Recording processing in progress\n')
        print('Aligning Motive and Neon using original global timestamps', flush=True)
        align_recording(motive, recording, output / 'aligned', timezone=timezone)
    report = run_aligned_recording(recording, output / 'aligned', output / 'scene', **options)
    with np.load(output / 'scene/poses.npz') as arrays:
        camera_hash = hashlib.sha256(arrays['calibrated_camera'].tobytes()).hexdigest()
    summary = dict(pipeline_kind='recording', input_motive=str(Path(motive).resolve()),
        recording=str(Path(recording).resolve()), aligned=str(output / 'aligned'), scene=str(output / 'scene'),
        frame_count=report['frames'], pipeline=report['processing_pipeline'], camera_sha256=camera_hash,
        validation_status=report['validation_status'], body_mesh=report['body_mesh'])
    write_json(output / 'processing.json', summary)
    incomplete.unlink()
    return summary
