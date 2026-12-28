"""Linux process evidence for interrupted transactional shell calls."""

from __future__ import annotations

import hashlib
import logging
import os
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from fast_agent.transactional.storage.artifact_store import atomic_write

if TYPE_CHECKING:
    from collections.abc import Iterator

_scope: ContextVar[tuple[Path, str] | None] = ContextVar("shell_process_scope", default=None)


class ShellProcessState(StrEnum):
    UNKNOWN = "unknown"
    ALIVE = "alive"
    STOPPED = "stopped"


class _ShellProcess(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    transaction_id: str
    machine: str
    boot: UUID
    pid_namespace: int = Field(gt=0)
    session_id: int = Field(gt=1, le=2**31 - 1)


@contextmanager
def shell_process_scope(run_directory: Path | None, transaction_id: str) -> Iterator[None]:
    """Associate the local subprocess started by this tool with its transaction."""
    token = _scope.set((run_directory, transaction_id) if run_directory is not None else None)
    try:
        yield
    finally:
        _scope.reset(token)


def _path(run_directory: Path, transaction_id: str) -> Path:
    path = run_directory / f"shell-{hashlib.sha256(transaction_id.encode()).hexdigest()}.json"
    if path.resolve() != path.absolute():
        raise OSError("Refusing redirected shell process evidence")
    return path


def discard_shell_process(run_directory: Path | None, transaction_id: str) -> None:
    """Forget the launch record once the tool result is durable."""
    if run_directory is not None and sys.platform == "linux":
        try:
            _path(run_directory, transaction_id).unlink(missing_ok=True)
        except (OSError, RuntimeError):
            logging.getLogger(__name__).warning("Could not remove shell process evidence")


def _machine() -> str:
    machine = UUID(Path("/etc/machine-id").read_text().strip())
    return hashlib.sha256(machine.bytes).hexdigest()


def _boot() -> UUID:
    return UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip())


def _pid_namespace() -> int:
    if int(os.readlink("/proc/self")) != os.getpid():
        raise ValueError("procfs does not describe the local PID namespace")
    return Path("/proc/self/ns/pid").stat().st_ino


def record_shell_process(pid: int) -> None:
    """LocalShellExecutor uses start_new_session, so PID is also the initial PGID and SID."""
    scope = _scope.get()
    if scope is None or sys.platform != "linux":
        return
    run_directory, transaction_id = scope
    try:
        record = _ShellProcess(
            transaction_id=transaction_id,
            machine=_machine(),
            boot=_boot(),
            pid_namespace=_pid_namespace(),
            session_id=pid,
        )
        atomic_write(_path(run_directory, transaction_id), record.model_dump_json().encode())
    except (OSError, RuntimeError, ValueError):
        # The process is already running. Keep supervising it and fail closed on restart.
        logging.getLogger(__name__).warning(
            "Could not persist shell process evidence", exc_info=True
        )


def _session_alive(session_id: int) -> bool:
    try:
        os.killpg(session_id, 0)
        return True
    except PermissionError:
        return True  # Signal 0 was denied for an existing group.
    except ProcessLookupError:
        pass
    # A child may have changed process groups while staying in this session.
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            if os.getsid(int(entry.name)) == session_id:
                return True
        except ProcessLookupError:
            continue  # Unrelated process exited during enumeration.
    return False


def shell_process_state(run_directory: Path, transaction_id: str) -> ShellProcessState:
    """Check the entire managed session without signalling or killing its members."""
    if sys.platform != "linux":
        return ShellProcessState.UNKNOWN
    try:
        record = _ShellProcess.model_validate_json(
            _path(run_directory, transaction_id).read_bytes()
        )
        if record.transaction_id != transaction_id or record.machine != _machine():
            return ShellProcessState.UNKNOWN
        if record.boot != _boot():
            return ShellProcessState.STOPPED
        if record.pid_namespace != _pid_namespace():
            return ShellProcessState.UNKNOWN
        if _session_alive(record.session_id):
            return ShellProcessState.ALIVE
        return ShellProcessState.STOPPED
    except (OSError, RuntimeError, ValueError):
        return ShellProcessState.UNKNOWN
