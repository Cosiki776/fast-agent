import tempfile
import unittest
from pathlib import Path

from manifest_app import export_manifest


class PublicContract(unittest.TestCase):
    def test_empty(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "manifest.json"
            export_manifest(root, output)
            self.assertIn('"files": []', output.read_text())
