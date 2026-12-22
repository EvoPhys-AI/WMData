"""Package discovery and source-manifest checks; use Python 3.11+ unittest."""

import tempfile
from pathlib import Path
import unittest
import zipfile
from unittest.mock import patch

import check_packages


class DiscoveryTests(unittest.TestCase):
    def make_package(self, root, relative, name):
        folder = root / relative
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\nversion = "0.1.0"\n'
        )
        module = folder / "src" / name.replace("-", "_")
        module.mkdir(parents=True)
        (module / "__init__.py").touch()
        return module

    def test_aliases_are_deduplicated_and_resources_are_found(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            self.make_package(root, ".", "core")
            module = self.make_package(root, "converters/example", "converter")
            (module / "schema.json").write_text("{}")
            (root / "integrations").mkdir()
            (root / "integrations/converters").symlink_to(root / "converters", target_is_directory=True)
            with patch.object(check_packages, "ROOT", root):
                result = check_packages.packages()
            self.assertEqual(len(result), 2)
            converter = next(p for p in result if p["name"] == "converter")
            self.assertEqual(converter["resources"], ["converter/schema.json"])

    def test_duplicate_distribution_names_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            self.make_package(root, ".", "duplicate")
            self.make_package(root, "operators/other", "duplicate")
            with patch.object(check_packages, "ROOT", root):
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    check_packages.packages()

    def test_checks_wheel_rejects_stale_modules_and_changed_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            module = self.make_package(root, "operators/checks", "wmdata-checks")
            (module / "kernel.cu").write_text("current kernel")
            wheel = root / "checks.whl"
            current = {"wmdata_checks/__init__.py": b"",
                       "wmdata_checks/kernel.cu": b"current kernel"}
            with patch.object(check_packages, "ROOT", root):
                for content, error in [
                    ({**current, "wmdata_checks/hand/bone.py": b"old module"}, "extra="),
                    ({**current, "wmdata_checks/kernel.cu": b"old kernel"}, "changed="),
                    ({"wmdata_checks/__init__.py": b""}, "missing="),
                ]:
                    with zipfile.ZipFile(wheel, "w") as archive:
                        for name, value in content.items():
                            archive.writestr(name, value)
                    with self.assertRaisesRegex(ValueError, error):
                        check_packages.check_checks_sources(wheel)
                with zipfile.ZipFile(wheel, "w") as archive:
                    for name, value in current.items():
                        archive.writestr(name, value)
                check_packages.check_checks_sources(wheel)


if __name__ == "__main__":
    unittest.main()
