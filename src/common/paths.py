"""Shared locations relative to the repository checkout."""

from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPOSITORY_ROOT / "data"
ASSETS_DIR = REPOSITORY_ROOT / "assets"
AVATAR_ASSETS_DIR = ASSETS_DIR / "avatar"
SMPLX_ASSETS_DIR = AVATAR_ASSETS_DIR / "smplx"
SCENE_ASSETS_DIR = ASSETS_DIR / "scenes"
APRILTAG_ASSETS_DIR = ASSETS_DIR / "tools" / "apriltags"


def saved_scene_path(path):
    """Resolve missing bundled assets in saved reports from another checkout."""
    path = Path(path)
    if path.is_file():
        return path
    scene = path.parent.name
    if path.parts[-5:-2] == ("assets", "scenes", "trial_scenes"):
        if scene == "cube_placing":
            scene = "test_scene"
    elif path.parts[-4:-2] not in (("assets", "scenes"), ("assets", "background")):
        return path
    if scene not in {"test_scene", "cup_carrot", "bag_packing", "paper_folding"}:
        return path
    local = SCENE_ASSETS_DIR / scene / path.name
    return local if local.is_file() else path
