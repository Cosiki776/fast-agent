from dataclasses import dataclass


@dataclass(frozen=True)
class Event:
    event_id: str
    timestamp: int
    kind: str
    payload: dict[str, object]


@dataclass(frozen=True)
class Page:
    events: tuple[Event, ...]
    next_cursor: str | None
