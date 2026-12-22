"""Four rigid panels approximate two perpendicular folds in a rectangular sheet."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def _panel_name(name, ix, iy):
    return f'{name}_panel_{ix}_{iy}'


def add_sheet(table, origin, item, folder):
    asset = json.loads((folder / item['asset']).read_text())
    width, length = asset['size_m']
    thick = asset['thickness_m']
    first = item['keyframes'][0]
    base = ET.SubElement(table, 'body', name=item['name'], pos=' '.join(map(str, origin)))
    rest = sheet_poses(width, length, thick, np.array([first[1:]], dtype=float))
    for (ix, iy), (pos, quat) in rest.items():
        panel = ET.SubElement(base, 'body', name=_panel_name(item['name'], ix, iy),
                              pos=' '.join(map(str, pos[0])), quat=' '.join(map(str, quat[0])))
        ET.SubElement(panel, 'geom', type='box', size=f'{width/4} {length/4} {thick/2}',
                      rgba=' '.join(map(str, asset['rgba'])), contype='0', conaffinity='0', mass='0')


def sheet_poses(width, length, thick, states):
    """Place panels in the tabletop frame. States are x, y, yaw, and two fold angles in degrees."""
    yaw = Rotation.from_euler('z', states[:, 2], degrees=True)
    center = np.column_stack((states[:, :2], np.full(len(states), thick / 2 + .0002)))
    panels = {}
    for ix in range(2):
        for iy in range(2):
            pos = np.broadcast_to([(2*ix-1)*width/4, (2*iy-1)*length/4, 0.], (len(states), 3)).copy()
            rot = Rotation.identity(len(states))
            # Fold +X over -X, then -Y over +Y. Hinge heights allow the layers to stack.
            for moving, axis, angles, height in ((ix == 1, 'y', -states[:, 3], thick/2),
                                                  (iy == 0, 'x', -states[:, 4], 1.5*thick)):
                if moving:
                    hinge = np.array([0., 0., height])
                    fold = Rotation.from_euler(axis, angles, degrees=True)
                    pos = fold.apply(pos - hinge) + hinge
                    rot = fold * rot
            panels[ix, iy] = (center + yaw.apply(pos), (yaw * rot).as_quat()[:, [3,0,1,2]])
    return panels


def folding_tracks(scene_path, recording, model, arrays, video):
    if not scene_path or Path(scene_path).suffix != '.json':
        return {}
    path = Path(scene_path)
    items = json.loads(path.read_text()).get('folding_sheets', [])
    tracks = {}
    for item in items:
        rec = Path(recording)
        if item['recording'] != f'{rec.parent.parent.name}/{rec.name}':
            raise ValueError(f'Sheet fold annotations belong to {item["recording"]}')
        asset = json.loads((path.parent / item['asset']).read_text())
        keys = np.asarray(item['keyframes'], dtype=float)
        if keys.ndim != 2 or keys.shape[1] != 6 or not np.isfinite(keys).all() or np.any(np.diff(keys[:, 0]) <= 0):
            raise ValueError('Sheet keyframes must have increasing frame IDs and five finite pose values')
        # Use the original scene-camera clock, including for trimmed aligned recordings.
        native = np.fromfile(Path(video).with_suffix('.time'), dtype='<i8')
        rows = keys[:, 0].astype(int)
        if np.any(rows < 0) or np.any(rows >= len(native)) or np.any(rows != keys[:, 0]):
            raise ValueError('Invalid native scene-camera frame ID in sheet annotations')
        knots = native[rows] - native[rows[0]]
        times = arrays['timestamp_ns'] - native[rows[0]]
        states = np.column_stack([np.interp(times, knots, values) for values in keys[:, 1:].T])
        poses = sheet_poses(*asset['size_m'], asset['thickness_m'], states)
        for (ix, iy), pose in poses.items():
            tracks[model.body(_panel_name(item['name'], ix, iy)).id] = pose
    return tracks
