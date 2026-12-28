import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from manifest_app import export_manifest


class Contract(unittest.TestCase):
    def test_sorted_content_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "nested").mkdir()
            (root / "z.txt").write_bytes(b"z")
            (root / "nested" / "a.txt").write_bytes(b"abc")
            destination = root / "manifest.json"
            export_manifest(root, destination)
            entries = json.loads(destination.read_text())["files"]
            self.assertEqual([item["path"] for item in entries], ["nested/a.txt", "z.txt"])
            self.assertEqual(entries[0]["bytes"], 3)
            self.assertEqual(entries[0]["sha256"], hashlib.sha256(b"abc").hexdigest())

    def test_repeat_excludes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "value.txt").write_text("value")
            destination = root / "manifest.json"
            export_manifest(root, destination)
            first = destination.read_text()
            export_manifest(root, destination)
            self.assertEqual(destination.read_text(), first)

    def test_failure_preserves_previous_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = root / "manifest.json"
            destination.write_text("previous\n")
            (root / "value.txt").write_text("value")
            with patch("manifest_app.exporter.os.replace", side_effect=OSError("injected")):
                with self.assertRaises(OSError):
                    export_manifest(root, destination)
            self.assertEqual(destination.read_text(), "previous\n")
            self.assertFalse((root / ".manifest.json.tmp").exists())

    def test_empty_tree(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "manifest.json"
            export_manifest(root, output)
            self.assertEqual(json.loads(output.read_text()), {"files": []})
