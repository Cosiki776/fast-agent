import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from settings_app.cli import main
from settings_app.config import resolve


class Contract(unittest.TestCase):
    def test_false_and_zero(self):
        self.assertEqual(
            resolve({"enabled": True, "limit": 8}, {"enabled": False, "limit": 0})["limit"], 0
        )
        self.assertFalse(resolve({}, {"enabled": False})["enabled"])

    def test_nested_isolation(self):
        options = {"transport": {"timeout": 17}}
        a = resolve(options, {})
        self.assertEqual(resolve({}, {})["transport"]["timeout"], 5)
        a["transport"]["timeout"] = 19
        self.assertEqual(options["transport"]["timeout"], 17)
        self.assertEqual(resolve({}, {})["transport"]["retries"], 2)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as root:
            config = Path(root) / "config.json"
            config.write_text('{"limit": 9, "enabled": true}')
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(["--config", str(config), "--enabled", "false", "--limit", "0"])
            result = json.loads(output.getvalue())
            self.assertEqual(result["limit"], 0)
            self.assertIs(result["enabled"], False)

    def test_legacy_defaults(self):
        self.assertEqual(resolve({}, {})["limit"], 10)
        self.assertEqual(resolve({"limit": 7}, {"limit": None})["limit"], 7)
