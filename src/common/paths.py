"""Shared locations relative to the repository checkout."""

from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPOSITORY_ROOT / "data"
ASSETS_DIR = REPOSITORY_ROOT / "assets"
AVATAR_ASSETS_DIR = ASSETS_DIR / "avatar"
SMPLX_ASSETS_DIR = AVATAR_ASSETS_DIR / "smplx"
SCENE_ASSETS_DIR = ASSETS_DIR / "scenes"
TRIAL_SCENES_DIR = SCENE_ASSETS_DIR / "trial_scenes"
CUBE_PLACING_DIR = TRIAL_SCENES_DIR / "cube_placing"
APRILTAG_ASSETS_DIR = ASSETS_DIR / "tools" / "apriltags"


def saved_scene_path(path):
    """Resolve pre-move paths in archived reports without changing those reports."""
    path = Path(path)
    if path.is_file() or path.parent.parent != SCENE_ASSETS_DIR:
        return path
    name = path.parent.name
    if name == "test_scene":
        name = "cube_placing"
    moved = TRIAL_SCENES_DIR / name / path.name
    return moved if moved.is_file() else path
