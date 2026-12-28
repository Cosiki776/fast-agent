from copy import deepcopy

from .cursor import decode_cursor, encode_cursor
from .models import Event, Page


class InvalidCursor(ValueError):
    pass


class AuditStore:
    def __init__(self) -> None:
        self.events: list[Event] = []

    def append(self, event: Event) -> None:
        self.events.append(deepcopy(event))

    def page(self, *, limit: int, cursor: str | None = None, kind: str | None = None) -> Page:
        if limit < 1:
            raise ValueError("limit must be positive")
        try:
            after = decode_cursor(cursor)
        except (TypeError, ValueError) as exc:
            raise InvalidCursor(cursor) from exc
        selected = sorted(
            (event for event in self.events if kind is None or event.kind == kind),
            key=lambda event: (event.timestamp, event.event_id),
        )
        if after is not None:
            selected = [event for event in selected if (event.timestamp, event.event_id) > after]
        page = selected[:limit]
        next_cursor = (
            encode_cursor((page[-1].timestamp, page[-1].event_id))
            if len(selected) > limit
            else None
        )
        return Page(tuple(deepcopy(page)), next_cursor)
