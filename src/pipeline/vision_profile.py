"""Independent preprocessing entrypoint and take-bound camera profile loader."""
import json
from pathlib import Path
import tempfile

import numpy as np

from common.paths import ASSETS_DIR
from common.reporting import write_json
from preprocessing.alignment.recording import align_recording, file_sha256
from preprocessing.recording import prepare_recording
from preprocessing.head_markers import head_tracks
from preprocessing.vision_calibration import preprocess, reconstruct


def profile_root(recording):
    recording = Path(recording)
    return recording.parent.parent / 'vision_calibration' / recording.name


def identities(recording):
    recording = Path(recording)
    return dict(recording_id=json.loads((recording / 'info.json').read_text())['recording_id'],
                calibration_sha256=file_sha256(recording/'calibration.bin'),
                geometry_sha256=file_sha256(ASSETS_DIR/'neon/geometry.json'))


def run_vision_calibration(motive, recording, output, observations=None, timezone='Europe/Berlin'):
    """Build a profile without requiring a reconstruction, body fit or scene."""
    output = Path(output).resolve()
    identity = identities(recording)
    output.mkdir(parents=True, exist_ok=False)
    incomplete = output / 'INCOMPLETE'
    incomplete.touch()
    with tempfile.TemporaryDirectory(dir=output) as temp:
        session = Path(temp)/'aligned'
        alignment = align_recording(motive, recording, session, timezone=timezone)
        measurements = prepare_recording(recording, session, comparisons=False)
        report = preprocess(measurements, observations)
        arrays = reconstruct(measurements, report)
        report.update(schema=2, identity=identity, sources=alignment['sources'],
                      alignment_sha256=file_sha256(session/'frame_alignment.csv'),
                      timezone=timezone)
    np.savez_compressed(output/'vision_calibration.npz', **arrays)
    report['arrays_sha256'] = file_sha256(output/'vision_calibration.npz')
    write_json(output/'vision_calibration.json', report)
    incomplete.unlink()
    return dict(profile=str(output), frames=report['total_frames'], head_valid=report['valid_head_rows'],
                registration_rows=report['registration_rows'], geometry_warnings=report['head_geometry']['warning_rows'],
                optical=report['optical'],
                check_native_px=report['check']['native_px'])


def load_profile(recording, scene, folder):
    """Verify an explicitly requested vision calibration against this take."""
    folder = Path(folder)
    if (folder/'INCOMPLETE').exists() or not (folder/'vision_calibration.json').is_file():
        raise ValueError(f'No completed vision calibration at {folder}')
    report = json.loads((folder/'vision_calibration.json').read_text())
    if (report.get('schema') != 2 or report.get('method') != 'vision_calibration'
            or report['identity'] != identities(recording)):
        raise ValueError('Vision calibration does not match this recording, lens or CAD geometry')
    path = folder/'vision_calibration.npz'
    if report['arrays_sha256'] != file_sha256(path):
        raise ValueError('Vision calibration arrays have changed')
    with np.load(path) as source:
        for key in ('timestamp_ns', 'source_video_frames'):
            if not np.array_equal(source[key], scene[key]):
                raise ValueError('Vision calibration timeline differs from replay')
        head = head_tracks(scene['raw_marker_names'], scene['raw_markers'])
        if not np.array_equal(head, source['head_markers'], equal_nan=True):
            raise ValueError('Vision calibration and replay use different head marker samples')
        from common.camera.mount import camera_reference
        if not np.allclose(source['calibrated_glasses'] @ camera_reference(),
                           source['calibrated_camera'], rtol=0, atol=1e-10, equal_nan=True):
            raise ValueError('Profile changes camera geometry. Recompute the fixed-optics vision calibration.')
        return dict(geometry_warning=source['head_geometry_warning'], camera=source['calibrated_camera'],
                    glasses=source['calibrated_glasses'], valid=source['head_valid'])
