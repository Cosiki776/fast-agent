"""Context-local capabilities granted to one approved tool execution."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

_NETWORK_ACCESS_APPROVED: ContextVar[bool] = ContextVar(
    "fast_agent_network_access_approved", default=False
)


def network_access_approved() -> bool:
    """Return whether the current tool execution received single-call network approval."""
    return _NETWORK_ACCESS_APPROVED.get()


@contextmanager
def network_access_scope(approved: bool) -> Iterator[None]:
    """Expose one approval decision only for the enclosed tool execution."""
    token = _NETWORK_ACCESS_APPROVED.set(approved)
    try:
        yield
    finally:
        _NETWORK_ACCESS_APPROVED.reset(token)


__all__ = ["network_access_approved", "network_access_scope"]
