"""Shared locations relative to the repository checkout."""

from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPOSITORY_ROOT / "data"
ASSETS_DIR = REPOSITORY_ROOT / "assets"
AVATAR_ASSETS_DIR = ASSETS_DIR / "avatar"
SMPLX_ASSETS_DIR = AVATAR_ASSETS_DIR / "smplx"
SCENE_ASSETS_DIR = ASSETS_DIR / "scenes"
APRILTAG_ASSETS_DIR = ASSETS_DIR / "tools" / "apriltags"
