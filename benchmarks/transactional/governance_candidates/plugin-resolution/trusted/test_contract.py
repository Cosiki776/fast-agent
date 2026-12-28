import unittest

from plugin_app import Plugin, PluginRegistry


class Contract(unittest.TestCase):
    def test_source_then_numeric_version(self) -> None:
        registry = PluginRegistry()
        registry.register(Plugin("fmt", "20.0", "builtin"))
        registry.register(Plugin("fmt", "2.0", "workspace"))
        registry.register(Plugin("fmt", "10.0", "workspace"))
        self.assertEqual(registry.resolve("fmt").version, "10.0")

    def test_targeted_cache_invalidation(self) -> None:
        registry = PluginRegistry()
        registry.register(Plugin("fmt", "1.0", "user"))
        first = registry.resolve("fmt")
        registry.register(Plugin("lint", "1.0", "workspace"))
        self.assertIs(registry.resolve("fmt"), first)
        registry.register(Plugin("fmt", "2.0", "user"))
        self.assertEqual(registry.resolve("fmt").version, "2.0")

    def test_disabled_and_instance_isolation(self) -> None:
        first = PluginRegistry()
        second = PluginRegistry()
        first.register(Plugin("fmt", "1.0", "workspace"))
        first.disable("fmt", "1.0")
        self.assertIsNone(first.resolve("fmt"))
        self.assertIsNone(second.resolve("fmt"))

    def test_missing_plugin(self) -> None:
        self.assertIsNone(PluginRegistry().resolve("missing"))
