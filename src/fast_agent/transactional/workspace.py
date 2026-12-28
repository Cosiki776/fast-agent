from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from fast_agent.transactional.checkpoint._git import WorkspaceError
from fast_agent.transactional.checkpoint.checkpoint import CheckpointManager, CheckpointMetadata
from fast_agent.transactional.checkpoint.promotion import WorkspacePromoter
from fast_agent.transactional.checkpoint.snapshot import (
    WorkspaceChangedError,
    WorkspaceSnapshot,
    WorkspaceSnapshotManager,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from fast_agent.transactional.checkpoint.worktree import WorktreeManager, WorktreeMetadata
    from fast_agent.transactional.models import RunId
    from fast_agent.transactional.storage.artifact_store import FileArtifactStore


class RunWorkspace:
    """One source baseline and at most one candidate, activated after tool admission."""

    def __init__(
        self,
        run_id: RunId,
        run_root: Path,
        artifacts: FileArtifactStore,
        *,
        worktree: WorktreeMetadata | None,
        snapshot_manager: WorkspaceSnapshotManager | None,
        snapshot: WorkspaceSnapshot | None,
        worktree_manager: WorktreeManager | None,
        checkpoint_enabled: bool = True,
    ) -> None:
        self.run_id = run_id
        self.run_root = run_root
        self.artifacts = artifacts
        self.worktree = worktree
        self.snapshot_manager = snapshot_manager
        self.snapshot = snapshot
        self.worktree_manager = worktree_manager
        self.checkpoints: dict[str, CheckpointMetadata] = {}
        self.checkpoint_enabled = checkpoint_enabled
        self.checkpoint_labels: dict[str, str] = {}
        self._pinned_checkpoints: set[str] = set()
        self.checkpoint_manager = (
            CheckpointManager(worktree, run_root / "checkpoints") if worktree else None
        )
        self.on_activate: list[Callable[[Path], None]] = []
        self.source_changed = False
        self.initial_fingerprint = (
            snapshot_manager.current_fingerprint()
            if worktree is None and snapshot_manager
            else None
        )
        if worktree is None and (snapshot_manager is None or worktree_manager is None):
            raise ValueError("Deferred workspace requires snapshot and worktree managers")

    @property
    def path(self) -> Path:
        if self.worktree is not None:
            return self.worktree.worktree_path
        assert self.snapshot_manager is not None
        return self.snapshot_manager.source_root

    def activate(self) -> None:
        if self.worktree is not None:
            return
        manager = self.snapshot_manager
        trees = self.worktree_manager
        assert manager is not None and trees is not None
        message = (
            "Source workspace changed during this task; previous reads may be stale. "
            "The pending operation was not executed. Please start a new task."
        )
        if manager.current_fingerprint() != self.initial_fingerprint:
            self.source_changed = True
            raise WorkspaceChangedError(message)
        try:
            snapshot = manager.capture()
        except WorkspaceChangedError:
            self.source_changed = True
            raise
        if snapshot.source_fingerprint != self.initial_fingerprint:
            self.source_changed = True
            raise WorkspaceChangedError(message)
        worktree = trees.create(self.run_id, baseline=snapshot.base_commit)
        try:
            manager.materialize(snapshot, worktree)
            manager.assert_source_unchanged(snapshot)
            checkpoints = CheckpointManager(worktree, self.run_root / "checkpoints")
        except BaseException as exc:
            if isinstance(exc, WorkspaceChangedError):
                self.source_changed = True
            trees.cleanup(worktree)
            raise
        self.snapshot = snapshot
        self.worktree = worktree
        self.checkpoint_manager = checkpoints
        for callback in self.on_activate:
            callback(worktree.worktree_path)

    def version(self) -> str:
        if self.worktree is None:
            assert self.snapshot_manager is not None
            return str(self.snapshot_manager.current_fingerprint())
        if self.snapshot_manager is not None and self.snapshot is not None:
            return str(self.snapshot_manager.worktree_version(self.snapshot, self.worktree))
        assert self.checkpoint_manager is not None
        return str(self.checkpoint_manager.current_version())

    def save_checkpoint(self, tool_name: str | None = None) -> str:
        if self.checkpoint_manager is None:
            raise RuntimeError("Cannot checkpoint the user's source workspace")
        label = (
            f"{datetime.now(UTC).isoformat()}  before {tool_name}"
            if tool_name is not None
            else None
        )
        checkpoint = self.checkpoint_manager.create(label=label)
        key = str(checkpoint.checkpoint_id)
        self.checkpoints[key] = checkpoint
        if label is not None:
            self.checkpoint_labels[key] = label
            self._pinned_checkpoints.add(key)
            self._trim_checkpoints()
        return key

    def load_checkpoints(self) -> None:
        if self.checkpoint_manager is None:
            return
        for checkpoint in self.checkpoint_manager.load_retained():
            key = str(checkpoint.checkpoint_id)
            self.checkpoints[key] = checkpoint
            if checkpoint.label is not None:
                self.checkpoint_labels[key] = checkpoint.label

    def require_checkpoint(self, checkpoint_id: str) -> CheckpointMetadata:
        if checkpoint_id not in self.checkpoint_labels:
            raise ValueError("Unknown or released checkpoint; use /tx-checkpoints for retained IDs")
        return self.checkpoints[checkpoint_id]

    def _trim_checkpoints(self) -> None:
        # Keep ten recent tool checkpoints, plus any still needed by automatic recovery.
        for key in list(self.checkpoint_labels)[:-10]:
            if key not in self._pinned_checkpoints:
                self._delete_checkpoint(key)

    def restore_checkpoint(self, checkpoint_id: str) -> str:
        if self.checkpoint_manager is None:
            raise RuntimeError("Cannot restore the user's source workspace")
        return str(self.checkpoint_manager.restore(self.checkpoints[checkpoint_id]))

    def release_checkpoint(self, checkpoint_id: str) -> None:
        if checkpoint_id in self.checkpoint_labels:
            self._pinned_checkpoints.discard(checkpoint_id)
            self._trim_checkpoints()
        else:
            self._delete_checkpoint(checkpoint_id)

    def _delete_checkpoint(self, checkpoint_id: str) -> None:
        if self.checkpoint_manager is None:
            raise RuntimeError("Cannot release a checkpoint for the user's source workspace")
        checkpoint = self.checkpoints[checkpoint_id]
        self.checkpoint_manager.release(checkpoint)
        del self.checkpoints[checkpoint_id]
        self.checkpoint_labels.pop(checkpoint_id, None)
        self._pinned_checkpoints.discard(checkpoint_id)

    def release_all_checkpoints(self) -> None:
        """Best-effort cleanup for rollback points at the end of a Run."""

        for checkpoint_id in tuple(self.checkpoints):
            try:
                self._delete_checkpoint(checkpoint_id)
            except (OSError, WorkspaceError):
                continue

    def promoter(self) -> WorkspacePromoter:
        if self.snapshot_manager is None or self.snapshot is None or self.worktree is None:
            raise RuntimeError("Promotion requires an initialized candidate")
        return WorkspacePromoter(
            self.snapshot_manager, self.snapshot, self.worktree, self.artifacts
        )
