"""The pinned package list that recreates .venv-kb4 (requirements-kb4.txt).

The environment that produced the reported runs was built by hand, so the file
is the only record of it. These tests guard the two properties that make it
reproducible on another machine: every version is pinned, and the entry for the
vendored tau2 package stays a path inside this repository rather than an
absolute path on the machine the file happened to be written on.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements-kb4.txt"

PINNED = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]+\])?==[^\s]+$")


def _entries():
    """Non-empty, non-comment lines of the requirements file."""
    lines = REQUIREMENTS.read_text(encoding="utf-8").splitlines()
    return [s for s in (line.strip() for line in lines)
            if s and not s.startswith("#")]


class RequirementsFileExists(unittest.TestCase):
    def test_file_is_at_the_repository_root(self):
        self.assertTrue(REQUIREMENTS.is_file(), f"missing: {REQUIREMENTS}")

    def test_it_lists_something(self):
        self.assertGreater(len(_entries()), 1)


class EveryVersionIsPinned(unittest.TestCase):
    def test_no_entry_floats(self):
        unpinned = [s for s in _entries()
                    if not s.startswith("-e ") and not PINNED.match(s)]
        self.assertEqual(unpinned, [], f"not pinned with ==: {unpinned}")

    def test_the_packages_the_runs_need_are_present(self):
        """The three third-party packages this repository's own modules import."""
        names = {s.split("==", 1)[0].lower() for s in _entries() if "==" in s}
        for needed in ("torch", "transformers", "numpy"):
            self.assertIn(needed, names)


class TheLocalPackageStaysInsideTheRepository(unittest.TestCase):
    def _editable(self):
        editable = [s for s in _entries() if s.startswith("-e ")]
        self.assertEqual(len(editable), 1, f"expected one -e entry: {editable}")
        return editable[0][len("-e "):].strip()

    def test_it_is_a_relative_path(self):
        target = self._editable()
        self.assertFalse(target.startswith(("/", "file://")),
                         f"absolute path will not survive a move: {target}")

    def test_it_points_at_a_directory_of_this_repository(self):
        self.assertTrue((ROOT / self._editable()).is_dir())


if __name__ == "__main__":
    unittest.main()
