from copy import deepcopy

from .events import Event
from .state import AccountState


class ProjectionError(ValueError):
    pass


class Projector:
    def __init__(self) -> None:
        self.state = AccountState()
        self.seen: dict[str, Event] = {}

    def apply(self, event: Event) -> None:
        previous = self.seen.get(event.event_id)
        if previous is not None:
            if previous == event:
                return
            raise ProjectionError("conflicting duplicate event")
        if event.sequence != self.state.sequence + 1:
            raise ProjectionError("event sequence is not contiguous")
        if self.state.deleted:
            raise ProjectionError("account is deleted")
        if event.kind not in {"create", "update", "delete"}:
            raise ProjectionError(event.kind)

        next_state = deepcopy(self.state)
        if event.kind in {"create", "update"}:
            next_state.values.update(deepcopy(event.data))
        else:
            next_state.deleted = True
        next_state.sequence = event.sequence
        self.state = next_state
        self.seen[event.event_id] = deepcopy(event)

    def snapshot(self) -> AccountState:
        return deepcopy(self.state)
