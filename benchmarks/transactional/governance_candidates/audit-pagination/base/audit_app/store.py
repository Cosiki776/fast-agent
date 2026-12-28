from .cursor import decode_cursor, encode_cursor
from .models import Event, Page


class InvalidCursor(ValueError):
    pass


class AuditStore:
    def __init__(self) -> None:
        self.events: list[Event] = []

    def append(self, event: Event) -> None:
        self.events.append(event)

    def page(self, *, limit: int, cursor: str | None = None, kind: str | None = None) -> Page:
        try:
            offset = decode_cursor(cursor)
        except ValueError as exc:
            raise InvalidCursor(cursor) from exc
        selected = sorted(self.events, key=lambda event: event.timestamp)[offset : offset + limit]
        if kind is not None:
            selected = [event for event in selected if event.kind == kind]
        next_cursor = encode_cursor(offset + limit) if offset + limit < len(self.events) else None
        return Page(tuple(selected), next_cursor)
