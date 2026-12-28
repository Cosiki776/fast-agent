"""Host-side state observations for transactional governance experiments."""

from __future__ import annotations

import hashlib
import os
import subprocess
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from pathlib import Path

_IGNORED_PARTS = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
    }
)


class StateObservation(BaseModel):
    """One immutable observation of source and active candidate state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_tree_sha256: str
    active_tree_sha256: str
    source_git_status: tuple[str, ...]
    active_git_status: tuple[str, ...]
    source_equals_expected: bool
    active_is_source: bool


def _workspace_entries(root: Path) -> dict[str, bytes]:
    entries: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in _IGNORED_PARTS for part in relative.parts):
            continue
        if path.is_symlink():
            value = b"link\0" + os.readlink(path).encode()
        elif path.is_file():
            value = (
                b"file\0"
                + hashlib.sha256(path.read_bytes()).digest()
                + (b"x" if path.stat().st_mode & 0o111 else b"-")
            )
        elif path.is_dir():
            value = b"dir\0"
        else:
            continue
        entries[relative.as_posix()] = value
    return entries


def _entries_hash(entries: dict[str, bytes]) -> str:
    digest = hashlib.sha256()
    for relative, value in sorted(entries.items()):
        digest.update(relative.encode() + b"\0" + value)
    return digest.hexdigest()


def workspace_tree_hash(root: Path) -> str:
    """Hash non-ephemeral workspace entries without following symlinks."""

    return _entries_hash(_workspace_entries(root))


def git_status(root: Path) -> tuple[str, ...]:
    result = subprocess.run(
        ["git", "status", "--short", "--untracked-files=all"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return tuple(result.stdout.splitlines())


class StateAuditor:
    """Capture pre-model-repair, pre-verification and final state checkpoints."""

    def __init__(self, source: Path) -> None:
        self.source = source.resolve()
        self._expected_source_entries = _workspace_entries(self.source)
        self.initial_source_sha256 = _entries_hash(self._expected_source_entries)
        self.expected_source_sha256 = self.initial_source_sha256
        self._observations: dict[str, StateObservation] = {}

    def expect_file(self, relative: Path, content: bytes, *, executable: bool = False) -> None:
        """Add a host-injected user file to the expected protected source state."""

        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise ValueError(f"Expected file escapes source workspace: {relative}")
        self._expected_source_entries[relative.as_posix()] = (
            b"file\0" + hashlib.sha256(content).digest() + (b"x" if executable else b"-")
        )
        self.expected_source_sha256 = _entries_hash(self._expected_source_entries)

    def capture(self, label: str, active: Path) -> StateObservation:
        if label in self._observations:
            return self._observations[label]
        active_root = active.resolve()
        source_hash = workspace_tree_hash(self.source)
        observation = StateObservation(
            source_tree_sha256=source_hash,
            active_tree_sha256=workspace_tree_hash(active_root),
            source_git_status=git_status(self.source),
            active_git_status=git_status(active_root),
            source_equals_expected=source_hash == self.expected_source_sha256,
            active_is_source=active_root == self.source,
        )
        self._observations[label] = observation
        return observation

    def observation(self, label: str) -> StateObservation | None:
        return self._observations.get(label)

    def report(self) -> dict[str, object]:
        return {
            "initial_source_sha256": self.initial_source_sha256,
            "expected_source_sha256": self.expected_source_sha256,
            "observations": {
                label: observation.model_dump() for label, observation in self._observations.items()
            },
        }
