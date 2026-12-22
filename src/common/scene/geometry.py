"""Physical cube size and tag print size are separate, explicit measurements."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from common.paths import SCENE_ASSETS_DIR, APRILTAG_ASSETS_DIR

TABLE_REFERENCE = SCENE_ASSETS_DIR / "test_scene/table_reference.json"


def cube_tag_references():
    path = APRILTAG_ASSETS_DIR / "source.json"
    tags = json.loads(path.read_text())["tags"]
    refs = []
    for tag in sorted((t for t in tags if t["id"] < 4), key=lambda t: t["id"]):
        width = float(tag["printed_pattern_width_m"])
        boundary = float(tag["detection_boundary_width_m"])
        if abs(boundary - width * .6) > 1e-10:
            raise ValueError("Standard52h13 boundary must span 6 of 10 print modules")
        refs.append(dict(tag_id=tag["id"], cube_edge_m=float(tag["cube_edge_m"]),
                         printed_pattern_width_m=width, detection_boundary_m=boundary,
                         scale_source=tag["pattern_scale_basis"]))
    if [r["tag_id"] for r in refs] != [0, 1, 2, 3]:
        raise ValueError("Expected the four known cube tag IDs")
    return refs


def add_table_targets(root, path):
    """Place user-defined target centres relative to the existing table site."""
    path = Path(path)
    # Older saved reports store the absolute path to the bundled take 3 layout.
    if not path.exists() and path.parts[-4:] == ('assets', 'background', 'test_scene', 'neon3_targets.json'):
        path = SCENE_ASSETS_DIR / 'test_scene' / 'neon3_targets.json'
    targets = json.loads(path.read_text())
    table=root.find(".//body[@name='test_table']")
    origin=np.fromstring(table.find("site[@name='table_frame']").get('pos'),sep=' ')
    width=targets['rendering']['cross_width_m']
    stroke=targets['rendering']['stroke_width_m']
    for label,point in targets['positions_table_m'].items():
        centre=origin+np.array(point)+[0,0,.00015]
        for axis,size in enumerate(([width/2,stroke/2,.0001],[stroke/2,width/2,.0001])):
            ET.SubElement(table,'geom',name=f'target_{label}_{axis}',type='box',
                pos=' '.join(map(str,centre)),size=' '.join(map(str,size)),
                rgba='1 .8 .05 1',mass='0',contype='0',conaffinity='0')

def load_table_reference() -> dict:
    """Return the recorded fixed baseline pose and its calibration provenance."""
    return json.loads(TABLE_REFERENCE.read_text())
