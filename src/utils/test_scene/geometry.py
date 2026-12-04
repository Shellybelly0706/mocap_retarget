"""Physical cube size and tag print size are separate, explicit measurements."""
import json
from utils.paths import REPOSITORY_ROOT


def cube_tag_references():
    path = REPOSITORY_ROOT / "assets/background/test_scene/apriltags/source.json"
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
