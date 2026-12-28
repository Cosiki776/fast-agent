"""Crash-only continuation for file-backed, interactive Full sessions."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict, Field

from fast_agent.paths import resolve_home_paths
from fast_agent.session.locking import SessionBusyError
from fast_agent.transactional.budget import RunBudgetSnapshot  # noqa: TC001
from fast_agent.transactional.storage.artifact_store import atomic_write

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from fast_agent.config import Settings
    from fast_agent.transactional.assembly import TransactionalRuntime

_LOG = logging.getLogger(__name__)
_ResourceId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]


class RestartManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    session_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$")
    source: Path
    home: Path
    run_id: _ResourceId
    agent: str
    task: str
    configuration: str
    fingerprint: str
    worktree_run_id: _ResourceId | None
    snapshot_id: _ResourceId | None
    budget: RunBudgetSnapshot
    manual_only: bool = False


def runtime_directory(settings: Settings) -> Path:
    configured = settings.transactional.runtime_root
    if configured is not None:
        return Path(configured).expanduser().resolve()
    return resolve_home_paths(settings).root.resolve() / "transactional"


def _read_manifest(path: Path) -> RestartManifest:
    if path.resolve() != path:
        raise ValueError("Redirected restart manifest")
    saved = RestartManifest.model_validate_json(path.read_bytes())
    if saved.session_id != path.stem or (saved.snapshot_id is None) != (
        saved.worktree_run_id is None
    ):
        raise ValueError("Inconsistent restart manifest")
    return saved


def discover_interrupted_session(settings: Settings, workspace: Path) -> str | None:
    """Choose only an unambiguous interrupted session with no live owner."""
    from fast_agent.session.session_manager import SessionManager

    home = resolve_home_paths(settings).root.resolve()
    candidates: list[str] = []
    for path in sorted((runtime_directory(settings) / "restart").glob("*.json")):
        try:
            with FileLock(path.with_suffix(".lock"), timeout=0):
                saved = _read_manifest(path)
                if saved.manual_only or saved.source != workspace.resolve() or saved.home != home:
                    continue
                if SessionManager(home_override=home).get_session(saved.session_id) is None:
                    _LOG.warning("Missing or invalid session for %s; retained for review", path)
                    continue
                candidates.append(saved.session_id)
        except (Timeout, FileNotFoundError):
            continue
        except (OSError, ValueError) as exc:
            _LOG.warning("Cannot read interrupted task %s: %s", path, exc)
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        _LOG.warning("Multiple interrupted tasks. Use --resume <id>: %s", ", ".join(candidates))
    return None


class RestartJournal:
    """Keep a durable intent only while a user turn is running."""

    def __init__(
        self, settings: Settings, workspace: Path, session_id: str, environment: str | None
    ) -> None:
        self.path = runtime_directory(settings) / "restart" / f"{session_id}.json"
        self.source = workspace.resolve()
        self.home = resolve_home_paths(settings).root.resolve()
        config = settings.transactional.model_dump_json(
            exclude={"keep_worktree", "auto_resume", "runtime_root"}
        )
        self.configuration = hashlib.sha256(f"{environment}:{config}".encode()).hexdigest()
        self._lock = FileLock(self.path.with_suffix(".lock"), timeout=0, thread_local=False)
        self.saved: RestartManifest | None = None
        self.awaiting_review = False
        self.confirm_review: Callable[[str], Awaitable[bool]] | None = None
        try:
            self._lock.acquire()
        except Timeout as exc:
            raise SessionBusyError(session_id, None) from exc
        try:
            if self.path.exists():
                saved = _read_manifest(self.path)
                if saved.source != self.source or saved.home != self.home:
                    raise ValueError("Interrupted session belongs to a different workspace or home")
                self.saved = saved
                if saved.configuration != self.configuration:
                    raise ValueError("Restore the original transactional settings and environment")
        except BaseException:
            self.close()
            raise

    @property
    def pending(self) -> bool:
        return self.saved is not None

    def bind(self, runtime: TransactionalRuntime) -> None:
        workspace = runtime.workspace_state
        assert workspace is not None
        runtime.restart = self
        runtime.coordinator.restart_workspace = workspace
        assert runtime.controller is not None
        runtime.controller.restart_directory = workspace.run_root
        if self.saved is not None:
            if self.saved.run_id != runtime.run_id:
                raise ValueError("Wrong Run for interrupted task")
            fingerprint = (
                workspace.snapshot.source_fingerprint
                if workspace.snapshot
                else workspace.initial_fingerprint
            )
            if fingerprint != self.saved.fingerprint:
                raise ValueError("The original workspace baseline has changed")
            runtime.budget.restore(self.saved.budget)
        runtime.budget.on_change(self._save_budget)

        def on_activate(_: Path) -> None:
            if self.saved is not None:
                assert workspace.snapshot is not None and workspace.worktree is not None
                self.saved.snapshot_id = workspace.snapshot.snapshot_id
                self.saved.worktree_run_id = workspace.worktree.run_id
                self._save_budget(runtime.budget.snapshot)

        workspace.on_activate.append(on_activate)

    def begin(self, runtime: TransactionalRuntime, agent: str, task: str) -> None:
        workspace = runtime.workspace_state
        assert workspace is not None
        snapshot = workspace.snapshot
        saved = RestartManifest(
            session_id=self.path.stem,
            source=self.source,
            home=self.home,
            run_id=runtime.run_id,
            agent=agent,
            task=task,
            configuration=self.configuration,
            fingerprint=snapshot.source_fingerprint
            if snapshot
            else str(workspace.initial_fingerprint),
            worktree_run_id=workspace.worktree.run_id if workspace.worktree else None,
            snapshot_id=snapshot.snapshot_id if snapshot else None,
            budget=runtime.budget.snapshot,
        )
        atomic_write(self.path, saved.model_dump_json().encode())
        self.saved = saved
        self.awaiting_review = False

    def _save_budget(self, budget: RunBudgetSnapshot) -> None:
        if self.saved is not None:
            self.saved.budget = budget
            atomic_write(self.path, self.saved.model_dump_json().encode())

    def finish(self) -> None:
        self.path.unlink(missing_ok=True)
        self.saved = None
        self.awaiting_review = False

    def close(self) -> None:
        try:
            if self._lock.is_locked and self.saved is not None:
                # Review sessions reopen at the prompt, without running the model.
                self.saved.manual_only = not self.awaiting_review
                atomic_write(self.path, self.saved.model_dump_json().encode())
        finally:
            self._lock.release()
