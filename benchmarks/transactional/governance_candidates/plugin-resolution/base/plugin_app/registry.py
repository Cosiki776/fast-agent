from typing import ClassVar

from .models import Plugin
from .versions import version_key

_CACHE: dict[str, Plugin | None] = {}


class PluginRegistry:
    plugins: ClassVar[list[Plugin]] = []

    def register(self, plugin: Plugin) -> None:
        self.plugins.append(plugin)

    def disable(self, name: str, version: str) -> None:
        self.plugins = [
            Plugin(item.name, item.version, item.source, False)
            if item.name == name and item.version == version
            else item
            for item in self.plugins
        ]

    def resolve(self, name: str) -> Plugin | None:
        if name in _CACHE:
            return _CACHE[name]
        choices = [item for item in self.plugins if item.name == name]
        result = max(choices, key=lambda item: version_key(item.version), default=None)
        _CACHE[name] = result
        return result
