"""Verify the shared fit profile and report errors on measured hand markers."""
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pipeline.fitting import eye_alignment
from postprocessing.rendering.fingertip_overlay import load_fingertip_standoff
from reconstruction.smplx.aligned import shape_refinement_settings
from reconstruction.smplx.aligned_hands import MAX_HAND_GAP_FRAMES, aligned_hand_settings
from reconstruction.smplx.arm_refinement import ARM_REFINEMENT_ITERATIONS
from preprocessing.markers.gap_filling import GapFillSettings
from reconstruction.smplx.marker_offsets import MARKER_STANDOFF_M


def marker_errors(fit):
    errors = 1000 * np.linalg.norm(fit['staged_hand_model_marker_positions'] -
                                   fit['staged_hand_observed_positions'], axis=-1)
    observed = fit['staged_hand_observed_valid'] & np.isfinite(errors)
    semantics = fit['staged_hand_marker_semantics'].astype(str)
    result = {}
    for side, prefix in [('left', 'L'), ('right', 'R')]:
        use = observed & np.char.startswith(semantics, prefix)[None, :]
        values = errors[use]
        result[side] = dict(samples=int(use.sum()), median_mm=float(np.median(values)) if values.size else None,
                            p95_mm=float(np.percentile(values, 95)) if values.size else None)
    return result


def check_fit(scene):
    scene = Path(scene)
    report = json.loads((scene / 'report.json').read_text())
    if not report.get('body_mesh'):
        raise ValueError('This recording has no fitted body mesh')
    mesh_path = Path(report['body_mesh'])
    body = json.loads((mesh_path.parent / 'fitting_report.json').read_text())
    settings = asdict(shape_refinement_settings())
    # The reference predates this option, which only acts when fingers are optimized in the body stage.
    if not body['settings'].get('optimize_fingers'):
        settings.pop('hand_pca_components', None)
    checks = dict(completed=bool(body['fit_completed']), glasses_guided=bool(body.get('glass_head_supervision')),
                  shape_and_attachments=all(body['settings'].get(k) == v for k, v in settings.items()))
    with np.load(scene / 'poses.npz') as arrays:
        results = dict(recording=report['recording'], frames=len(arrays['timestamp_ns']), checks=checks,
                       eye_alignment=eye_alignment(mesh_path, arrays))
    hands = body.get('hand_reconstruction')
    results['has_hand_fit'] = bool(hands)
    if hands:
        checks.update(staged_hands=hands.get('fit_completed') and hands['settings'] == asdict(aligned_hand_settings()),
                      short_gap_settings=hands['gap_filling']['settings'] == asdict(GapFillSettings(maximum_gap_frames=MAX_HAND_GAP_FRAMES)),
                      wrist_flip_repair=bool(hands['wrist_flip_repair']['enabled']),
                      wrist_association=bool(hands['wrist_marker_association']['enabled']),
                      wrist_alignment=bool(hands['wrist_marker_alignment']['enabled']),
                      arm_refinement=hands.get('arm_refinement', {}).get('iterations') == ARM_REFINEMENT_ITERATIONS)
        with np.load(mesh_path.parent / 'smplx_fit.npz') as fit, np.load(mesh_path) as mesh:
            display = SimpleNamespace(vertices=mesh['vertices'], source_frames=mesh['source_video_frames'],
                                      timestamps=mesh['timestamp_ns'])
            guides = load_fingertip_standoff(mesh_path, display)
            if guides is None:
                raise ValueError('Hand fit and replay mesh lack matching fingertip attachment data')
            distances = np.linalg.norm(guides[0] - guides[1], axis=-1)
            checks['fingertip_standoff'] = bool(distances.shape == (results['frames'], 10) and
                                                np.allclose(distances, MARKER_STANDOFF_M, atol=2e-6, rtol=0))
            results['hand_marker_errors'] = marker_errors(fit)
    return results
