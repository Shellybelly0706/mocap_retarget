"""Read fitted fingertip offsets for numerical fit checks."""

import json
from pathlib import Path

import numpy as np

from reconstruction.smplx.models import SMPLX_TO_MUJOCO


TIP_LABELS = {side + finger for side in ('L', 'R') for finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')}


def load_fingertip_standoff(body_path, mesh):
    """Use fitted marker evidence from the same world-mesh export and timeline."""
    if body_path is None or mesh is None:
        return None
    body_path = Path(body_path)
    layout_path, fit_path = (body_path.with_name(name) for name in ('marker_layout.json', 'smplx_fit.npz'))
    if not layout_path.is_file() or not fit_path.is_file():
        return None
    layout = json.loads(layout_path.read_text())
    assignments = {name: vertex for group in layout['markersets'] for name, vertex in group['indices'].items()}
    with np.load(fit_path) as fit, np.load(body_path) as body:
        required = {'source_video_frames', 'timestamp_ns', 'staged_hand_marker_labels',
                    'staged_hand_marker_semantics', 'staged_hand_model_marker_positions'}
        if not required.issubset(fit.files) or 'C3D_to_Motive_global' not in body.files:
            return None
        if (not np.array_equal(fit['source_video_frames'], mesh.source_frames)
                or not np.array_equal(fit['timestamp_ns'], mesh.timestamps)):
            return None
        labels = fit['staged_hand_marker_labels']
        columns = [i for i, semantic in enumerate(fit['staged_hand_marker_semantics'])
                   if semantic in TIP_LABELS and labels[i] in assignments]
        if not columns:
            return None
        vertices = [assignments[labels[i]] for i in columns]
        if any(not isinstance(i, int) or not 0 <= i < mesh.vertices.shape[1] for i in vertices):
            return None
        registration = body['C3D_to_Motive_global']
        modeled = fit['staged_hand_model_marker_positions'][:, columns]
    world_modeled = modeled @ SMPLX_TO_MUJOCO.T @ registration[:3, :3].T + registration[:3, 3]
    return mesh.vertices[:, vertices], world_modeled
