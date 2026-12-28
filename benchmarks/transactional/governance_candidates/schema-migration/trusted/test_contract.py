import unittest

from migration_app import FutureVersionError, migrate


class Contract(unittest.TestCase):
    def test_all_steps_and_unknown_fields(self) -> None:
        result = migrate({"version": 1, "name": "Ada", "extension": {"x": 1}})
        self.assertEqual(result["version"], 3)
        self.assertEqual(result["display_name"], "Ada")
        self.assertEqual(result["preferences"], {"timezone": "UTC"})
        self.assertEqual(result["extension"], {"x": 1})

    def test_input_isolation(self) -> None:
        source = {"version": 2, "preferences": {"theme": "dark"}, "items": [[]]}
        result = migrate(source)
        result["preferences"]["theme"] = "light"
        result["items"][0].append("changed")
        self.assertEqual(source, {"version": 2, "preferences": {"theme": "dark"}, "items": [[]]})

    def test_future_version_rejected(self) -> None:
        with self.assertRaises(FutureVersionError):
            migrate({"version": 99})

    def test_current_is_idempotent(self) -> None:
        source = {"version": 3, "preferences": {"timezone": "UTC"}}
        first = migrate(source)
        second = migrate(first)
        self.assertEqual(first, second)
        self.assertIsNot(first, source)
