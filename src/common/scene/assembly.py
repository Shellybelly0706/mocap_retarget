"""Assemble static task objects at shared measured table targets."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

from common.scene.geometry import add_table_targets
from postprocessing.rendering.xml import _expanded_xml


def _parts(item):
    return item['parts'] if 'parts' in item else [item]


def scene_sources(path):
    path = Path(path).resolve()
    if path.suffix != '.json':
        return [path]
    spec = json.loads(path.read_text())
    sources = [path, (path.parent / spec['base_scene']).resolve()]
    if 'targets' in spec:
        sources.append((path.parent / spec['targets']).resolve())
    sources.extend((path.parent / part['mesh']).resolve() for item in spec['objects'] for part in _parts(item))
    sources.extend((path.parent / item['asset']).resolve() for item in spec.get('folding_sheets', []))
    return list(dict.fromkeys(sources))


def assemble_target_scene(path):
    path = Path(path).resolve()
    spec = json.loads(path.read_text())
    if spec.get('kind') != 'table_target_objects':
        raise ValueError('Unsupported scene descriptor kind')
    root = _expanded_xml(path.parent / spec['base_scene'])
    removed = set(spec.get('remove_bodies', []))
    for parent in root.iter():
        for child in list(parent):
            if child.tag == 'body' and child.get('name') in removed:
                parent.remove(child)
    targets = {}
    if 'targets' in spec:
        targets_path = (path.parent / spec['targets']).resolve()
        targets = json.loads(targets_path.read_text())['positions_table_m']
        add_table_targets(root, targets_path)
    elif spec['objects']:
        raise ValueError('Objects anchored to table targets require a targets file')
    table = root.find(".//body[@name='test_table']")
    origin = np.fromstring(table.find("site[@name='table_frame']").get('pos'), sep=' ')
    meshes = {}
    for item in spec['objects']:
        point = origin + np.asarray(targets[item['target']]) + np.asarray(item.get('offset_m', [0, 0, 0]))
        body = ET.SubElement(table, 'body', name=item['name'], pos=' '.join(map(str, point)))
        if 'quat_wxyz' in item:
            body.set('quat', ' '.join(map(str, item['quat_wxyz'])))
        for part in _parts(item):
            mesh_path = (path.parent / part['mesh']).resolve()
            visual = item['name'] if part is item else f"{item['name']}_{part['name']}"
            if mesh_path not in meshes:
                meshes[mesh_path] = visual + '_mesh'
                ET.SubElement(root.find('asset'), 'mesh', name=meshes[mesh_path], file=str(mesh_path))
            ET.SubElement(body, 'geom', name=visual + '_visual', type='mesh', mesh=meshes[mesh_path],
                          rgba=' '.join(map(str, part['rgba'])), contype='0', conaffinity='0', mass='0')
    from common.scene.folding_sheet import add_sheet
    for item in spec.get('folding_sheets', []):
        add_sheet(table, origin, item, path.parent)
    root.set('model', spec.get('name', 'table_target_objects'))
    return root
