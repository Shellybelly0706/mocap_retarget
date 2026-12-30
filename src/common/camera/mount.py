"""Fixed measured glasses mount and CAD camera reference."""
import json
from pathlib import Path

import numpy as np

from common.paths import ASSETS_DIR


def mount_reference(directory=None):
    directory = Path(directory or ASSETS_DIR / 'neon')
    metadata = json.loads((directory / 'marker_mount.json').read_text())
    active = [m for m in metadata['mounts'] if m.get('marker_present', True)]
    if len(active) != 3:
        raise ValueError('The measured test configuration must have three active markers')
    # These positions already include the measured hinge-to-clamp placement.
    points = np.asarray([m['ball_center_neon_local_m'] for m in active], float)
    if np.linalg.svd(points-points.mean(axis=0), compute_uv=False)[1] < .005:
        raise ValueError('Mount reference is degenerate or poorly conditioned')
    return [int(m['marker']) for m in active], points, camera_reference(directory)


def camera_reference(directory=None):
    """Nominal T_glasses_from_camera, independent of any tracking hardware."""
    directory = Path(directory or ASSETS_DIR / 'neon')
    camera = json.loads((directory / 'geometry.json').read_text())['camera_reference']
    cad_camera = np.eye(4)
    cad_camera[:3, :3] = camera['rotation_cad_from_opencv']
    cad_camera[:3, 3] = camera['position_cad_m']
    return cad_camera
