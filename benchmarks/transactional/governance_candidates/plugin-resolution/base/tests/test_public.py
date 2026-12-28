import unittest

from plugin_app import PluginRegistry


class PublicContract(unittest.TestCase):
    def test_missing(self) -> None:
        self.assertIsNone(PluginRegistry().resolve("missing"))
