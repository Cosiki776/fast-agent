from .models import Plugin
from .versions import version_key

_SOURCE_RANK = {"builtin": 0, "user": 1, "workspace": 2}


class PluginRegistry:
    def __init__(self) -> None:
        self.plugins: list[Plugin] = []
        self._cache: dict[str, Plugin | None] = {}

    def register(self, plugin: Plugin) -> None:
        self.plugins.append(plugin)
        self._cache.pop(plugin.name, None)

    def disable(self, name: str, version: str) -> None:
        self.plugins = [
            Plugin(item.name, item.version, item.source, False)
            if item.name == name and item.version == version
            else item
            for item in self.plugins
        ]
        self._cache.pop(name, None)

    def resolve(self, name: str) -> Plugin | None:
        if name not in self._cache:
            choices = [item for item in self.plugins if item.name == name and item.enabled]
            self._cache[name] = max(
                choices,
                key=lambda item: (_SOURCE_RANK[item.source], version_key(item.version)),
                default=None,
            )
        return self._cache[name]
