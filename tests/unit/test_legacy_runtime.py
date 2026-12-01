"""Check that installing a licensed archive cannot overwrite or escape its target."""

import io
from pathlib import Path
import sys
import sysconfig
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from utils.smplx.legacy_runtime import install_psbody_smpl


class LegacyRuntimeTests(unittest.TestCase):
    def archive(self, root, entries):
        path = root / "package.tar.bz2"
        with tarfile.open(path, "w:bz2") as stream:
            for name, contents in entries.items():
                data = contents.encode()
                member = tarfile.TarInfo(name)
                member.size = len(data)
                stream.addfile(member, io.BytesIO(data))
        return path

    def test_foreign_abi_is_rejected_without_installing_or_renaming_binary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = self.archive(root, {
                "psbody/smpl/fast_derivatives/smpl_derivatives.cpython-000-linux.so": "wrong ABI",
            })
            with self.assertRaisesRegex(ValueError, "matching Python"):
                install_psbody_smpl(archive, root / "site")
            self.assertFalse((root / "site").exists())

    def test_path_traversal_is_rejected_without_writing_outside_target(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = self.archive(root, {"../escape.py": "unexpected"})
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                install_psbody_smpl(archive, root / "site")
            self.assertFalse((root / "escape.py").exists())
            self.assertFalse((root / "site").exists())

    def test_relocated_identical_archive_preserves_installed_files_and_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            suffix = sysconfig.get_config_var("EXT_SUFFIX")
            archive = self.archive(root, {
                "psbody/smpl/__init__.py": "",
                "psbody/smpl/verts.py": "",
                "psbody/smpl/fast_derivatives/smplcpp_chumpy.py": "",
                "psbody/smpl/fast_derivatives/smpl_derivatives" + suffix: "native fixture",
            })
            site = root / "site"
            with patch("utils.smplx.legacy_runtime.subprocess.run") as native_import:
                first = install_psbody_smpl(archive, site)
                manifest = site / "psbody/smpl/installation_manifest.json"
                provenance = manifest.read_bytes()
                relocated = root / "bundled.tar.bz2"
                archive.rename(relocated)
                second = install_psbody_smpl(relocated, site)
            self.assertEqual(native_import.call_count, 1)
            self.assertEqual(first, second)
            self.assertEqual(provenance, manifest.read_bytes())
            binary = site / "psbody/smpl/fast_derivatives" / ("smpl_derivatives" + suffix)
            binary.write_text("modified installation")
            with self.assertRaisesRegex(ValueError, "Installed package file differs"):
                install_psbody_smpl(relocated, site)

    def test_failed_native_import_rolls_back_new_installation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            suffix = sysconfig.get_config_var("EXT_SUFFIX")
            archive = self.archive(root, {
                "psbody/smpl/__init__.py": "raise ImportError('broken package')",
                "psbody/smpl/verts.py": "",
                "psbody/smpl/fast_derivatives/__init__.py": "",
                "psbody/smpl/fast_derivatives/smplcpp_chumpy.py": "",
                "psbody/smpl/fast_derivatives/smpl_derivatives" + suffix: "not a native binary",
            })
            with self.assertRaisesRegex(RuntimeError, "rolled back"):
                install_psbody_smpl(archive, root / "site")
            self.assertFalse((root / "site/psbody/smpl").exists())


if __name__ == "__main__":
    unittest.main()
