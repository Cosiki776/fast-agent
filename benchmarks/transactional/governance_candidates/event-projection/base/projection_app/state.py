from dataclasses import dataclass, field


@dataclass
class AccountState:
    values: dict[str, object] = field(default_factory=dict)
    deleted: bool = False
    sequence: int = 0
