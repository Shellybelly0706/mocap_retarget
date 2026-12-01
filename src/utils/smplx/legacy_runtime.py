"""Install the user's licensed, ABI-matched psbody.smpl archive locally."""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile

from utils.markers.layout_io import sha256_file


def install_psbody_smpl(archive: Path, site_packages: Path | None = None) -> dict:
    """Install original sources/binaries, checking ABI and preserving existing files.

    No native library is renamed or substituted. The source archive is retained,
    installed file checksums are recorded, and a failed new install is removed.
    """
    archive = Path(archive).expanduser().resolve()
    site_packages = Path(site_packages or sysconfig.get_path("purelib")).resolve()
    destination = site_packages / "psbody/smpl"
    extension_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    with tempfile.TemporaryDirectory(prefix="psbody-smpl-") as temporary:
        staged = Path(temporary) / "smpl"
        staged.mkdir()
        seen = set()
        with tarfile.open(archive, "r:*") as source:
            for member in source.getmembers():
                name = PurePosixPath(member.name)
                if name.is_absolute() or ".." in name.parts or not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unsafe package archive entry: {member.name}")
                if member.isdir():
                    continue
                if name.parts[:2] != ("psbody", "smpl") or len(name.parts) < 3:
                    raise ValueError(f"Unexpected package archive entry: {member.name}")
                relative = Path(*name.parts[2:])
                if relative in seen:
                    raise ValueError(f"Duplicate package archive entry: {member.name}")
                seen.add(relative)
                target = staged / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as reader, target.open("wb") as writer:
                    shutil.copyfileobj(reader, writer)
        native = staged / "fast_derivatives" / ("smpl_derivatives" + extension_suffix)
        if not native.is_file():
            raise ValueError(
                f"Archive has no derivative binary matching Python {sys.version_info.major}."
                f"{sys.version_info.minor} ({native.name}); use its matching fitting environment"
            )
        for name in ("__init__.py", "verts.py", "fast_derivatives/smplcpp_chumpy.py"):
            if not (staged / name).is_file():
                raise ValueError(f"Archive is missing psbody/smpl/{name}")
        report = {
            "source_archive": str(archive),
            "source_sha256": sha256_file(archive),
            "python": sys.version.split()[0],
            "extension_suffix": extension_suffix,
            "derivative_backend": "original-native",
            "files_sha256": {
                str(p.relative_to(staged)): sha256_file(p)
                for p in sorted(staged.rglob("*")) if p.is_file()
            },
        }
        manifest = destination / "installation_manifest.json"
        if destination.exists():
            existing = json.loads(manifest.read_text()) if manifest.is_file() else {}
            # Moving the unchanged archive (e.g. Downloads -> repository) does
            # not replace the installed package. Keep its original provenance.
            identity = {key: value for key, value in report.items() if key != "source_archive"}
            installed_identity = {key: value for key, value in existing.items() if key != "source_archive"}
            if installed_identity != identity:
                raise FileExistsError(f"An existing package would be replaced: {destination}")
            report = existing
            for name, checksum in report["files_sha256"].items():
                if not (destination / name).is_file() or sha256_file(destination / name) != checksum:
                    raise ValueError(f"Installed package file differs: {destination / name}")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(staged, destination)
            manifest.write_text(json.dumps(report, indent=2) + "\n")
            try:
                environment = os.environ.copy()
                environment.update(PYTHONPATH=str(site_packages), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
                subprocess.run(
                    [sys.executable, "-c",
                     "import psbody.smpl.fast_derivatives.smplcpp_chumpy; "
                     "import psbody.smpl.fast_derivatives.smpl_derivatives as d; "
                     f"assert d.__file__.endswith({extension_suffix!r})"],
                    env=environment, check=True, capture_output=True, text=True,
                )
            except subprocess.CalledProcessError as error:
                shutil.rmtree(destination)
                raise RuntimeError(f"Native import failed; new installation rolled back:\n{error.stderr}") from error
    return {"installed_path": str(destination), **report}
