from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Plugin:
    name: str
    version: str
    source: Literal["builtin", "user", "workspace"]
    enabled: bool = True
