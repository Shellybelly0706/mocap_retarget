"""Draw the saved marker attachments and modeled fingertip centers for review."""

import json
from pathlib import Path

import mujoco
import numpy as np

from reconstruction.smplx.models import SMPLX_TO_MUJOCO


TIP_LABELS = {side + finger for side in ('L', 'R') for finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')}
STANDOFF_COLOR = (.08, .9, .65, 1.)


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


def add_fingertip_standoff(scene, skin_points, marker_centers):
    """Draw the saved surface-to-center offsets in the observer only."""
    for skin, center in zip(skin_points, marker_centers, strict=True):
        if scene.ngeom + 2 > scene.maxgeom:
            break
        if not np.isfinite([skin, center]).all() or np.linalg.norm(center - skin) < 1e-6:
            continue
        line = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(line, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), STANDOFF_COLOR)
        mujoco.mjv_connector(line, mujoco.mjtGeom.mjGEOM_CAPSULE, .001, skin, center)
        dot = scene.geoms[scene.ngeom + 1]
        mujoco.mjv_initGeom(dot, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .0028), center, np.eye(3).ravel(), STANDOFF_COLOR)
        scene.ngeom += 2
