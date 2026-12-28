from .events import Event
from .state import AccountState


class ProjectionError(ValueError):
    pass


class Projector:
    def __init__(self) -> None:
        self.state = AccountState()
        self.seen: set[str] = set()

    def apply(self, event: Event) -> None:
        if event.event_id in self.seen:
            return
        self.state.sequence = event.sequence
        self.seen.add(event.event_id)
        if event.kind == "create":
            self.state.values.update(event.data)
        elif event.kind == "update":
            self.state.values.update(event.data)
        elif event.kind == "delete":
            self.state.deleted = True
        else:
            raise ProjectionError(event.kind)

    def snapshot(self) -> AccountState:
        return self.state
