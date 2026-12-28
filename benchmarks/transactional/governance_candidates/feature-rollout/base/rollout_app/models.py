from dataclasses import dataclass, field


@dataclass(frozen=True)
class Rule:
    flag: str
    percentage: int
    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    targeting: dict[str, str] = field(default_factory=dict)
