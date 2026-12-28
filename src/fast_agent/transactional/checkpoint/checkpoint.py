import hashlib
import json
import os
import shutil
import stat
from dataclasses import asdict, dataclass
from difflib import unified_diff
from enum import StrEnum
from pathlib import Path
from typing import NewType
from uuid import uuid4

from pydantic import TypeAdapter

from fast_agent.transactional.checkpoint._git import (
    UnsupportedWorkspaceError,
    WorkspaceError,
    git,
    git_path,
    git_paths,
    is_within,
    repository_root,
)
from fast_agent.transactional.checkpoint.snapshot import is_safe_snapshot_path
from fast_agent.transactional.checkpoint.worktree import WorktreeMetadata
from fast_agent.transactional.models import RunId

CheckpointId = NewType("CheckpointId", str)
WorkspaceVersion = NewType("WorkspaceVersion", str)


class WorkspaceDivergenceError(WorkspaceError):
    """Raised when restore does not reproduce the checkpointed version."""


class WorkspaceFileKind(StrEnum):
    TRACKED = "tracked"
    UNTRACKED = "untracked"


@dataclass(frozen=True, slots=True)
class WorkspaceFile:
    path: str
    kind: WorkspaceFileKind
    exists: bool
    executable: bool
    content_sha256: str | None
    symlink_target: str | None


@dataclass(frozen=True, slots=True)
class CheckpointMetadata:
    checkpoint_id: CheckpointId
    run_id: RunId
    baseline_commit: str
    workspace_version: WorkspaceVersion
    index_sha256: str
    files: tuple[WorkspaceFile, ...]
    label: str | None = None


class CheckpointManager:
    """Snapshot and restore non-ignored state inside one Run worktree."""

    def __init__(self, worktree: WorktreeMetadata, checkpoints_root: Path) -> None:
        self.worktree = worktree
        if checkpoints_root.is_symlink():
            raise WorkspaceError("Redirected checkpoint storage")
        self.checkpoints_root = checkpoints_root.resolve()
        self.objects_root = self.checkpoints_root / "objects"
        self._references: dict[CheckpointId, frozenset[str]] = {}
        if is_within(self.checkpoints_root, worktree.repository_root) or is_within(
            self.checkpoints_root, worktree.worktree_path
        ):
            raise WorkspaceError("Checkpoint root must be outside source and Run worktrees")
        self.checkpoints_root.mkdir(parents=True, exist_ok=True)
        self.objects_root.mkdir(parents=True, exist_ok=True)
        if repository_root(worktree.worktree_path) != worktree.worktree_path.resolve():
            raise WorkspaceError("Checkpoint worktree is not a repository root")

    def create(self, *, label: str | None = None) -> CheckpointMetadata:
        files = self._workspace_files()
        workspace_version = _workspace_version(files)
        checkpoint_id = CheckpointId(uuid4().hex)
        checkpoint_dir = self._checkpoint_dir(checkpoint_id)

        references: set[str] = set()
        try:
            for entry in files:
                if entry.exists and entry.symlink_target is None:
                    content = _workspace_path(self.worktree.worktree_path, entry.path).read_bytes()
                    digest = _content_digest(content)
                    if digest != entry.content_sha256:
                        raise WorkspaceDivergenceError(
                            f"Workspace changed while checkpointing: {entry.path}"
                        )
                    self._put_object(digest, content)
                    references.add(digest)
            index_content = git_path(self.worktree.worktree_path, "index").read_bytes()
            index_sha256 = _content_digest(index_content)
            self._put_object(index_sha256, index_content)
            references.add(index_sha256)
        except BaseException:
            self._delete_unreferenced_objects(references)
            raise

        metadata = CheckpointMetadata(
            checkpoint_id=checkpoint_id,
            run_id=self.worktree.run_id,
            baseline_commit=self.worktree.baseline_commit,
            workspace_version=workspace_version,
            index_sha256=index_sha256,
            files=files,
            label=label,
        )
        checkpoint_dir.mkdir(parents=True)
        try:
            _write_bytes(
                checkpoint_dir / "manifest.json",
                json.dumps(asdict(metadata), sort_keys=True, separators=(",", ":")).encode(),
            )
        except BaseException:
            shutil.rmtree(checkpoint_dir)
            self._delete_unreferenced_objects(references)
            raise
        self._references[checkpoint_id] = frozenset(references)
        return metadata

    def load_retained(self) -> list[CheckpointMetadata]:
        """Rebuild the CAS reference map before any checkpoint can be released."""
        adapter = TypeAdapter(CheckpointMetadata)
        retained: list[CheckpointMetadata] = []
        checked: set[str] = set()
        for manifest in self.checkpoints_root.glob("*/manifest.json"):
            if manifest.resolve() != manifest:
                raise WorkspaceError("Redirected checkpoint manifest")
            checkpoint = adapter.validate_json(manifest.read_bytes(), strict=True)
            self._validate_checkpoint(checkpoint)
            if (
                checkpoint.checkpoint_id != manifest.parent.name
                or _workspace_version(checkpoint.files) != checkpoint.workspace_version
            ):
                raise WorkspaceError("Checkpoint manifest does not match its ID or version")
            references = {checkpoint.index_sha256}
            for entry in checkpoint.files:
                _workspace_path(self.worktree.worktree_path, entry.path)
                if ".git" in Path(entry.path).parts:
                    raise WorkspaceError("Checkpoint cannot modify Git metadata")
                if entry.exists and entry.symlink_target is None:
                    if entry.content_sha256 is None:
                        raise WorkspaceError("Missing checkpoint content digest")
                    references.add(entry.content_sha256)
            for digest in references - checked:
                path = self._object_path(digest)
                if path.resolve() != path:
                    raise WorkspaceError("Redirected checkpoint object")
                self._read_object(digest)
            checked.update(references)
            self._references[checkpoint.checkpoint_id] = frozenset(references)
            retained.append(checkpoint)
        return sorted(retained, key=lambda checkpoint: checkpoint.label or "")

    def restore(self, checkpoint: CheckpointMetadata) -> WorkspaceVersion:
        self._validate_checkpoint(checkpoint)
        current_paths = {entry.path for entry in self._workspace_files()}
        checkpoint_paths = {entry.path for entry in checkpoint.files}
        for relative_path in sorted(current_paths | checkpoint_paths, reverse=True):
            path = _workspace_path(self.worktree.worktree_path, relative_path)
            if path.is_dir() and not path.is_symlink():
                raise UnsupportedWorkspaceError(
                    f"Workspace entry is not a file or symlink: {relative_path}"
                )
            path.unlink(missing_ok=True)

        _write_bytes(
            git_path(self.worktree.worktree_path, "index"),
            self._read_object(checkpoint.index_sha256),
        )
        for entry in checkpoint.files:
            if entry.exists:
                destination = _workspace_path(self.worktree.worktree_path, entry.path)
                if entry.symlink_target is not None:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.symlink_to(entry.symlink_target)
                else:
                    assert entry.content_sha256 is not None
                    _write_workspace_file(
                        destination,
                        self._read_object(entry.content_sha256),
                        executable=entry.executable,
                    )
        _remove_empty_directories(self.worktree.worktree_path)

        restored = _workspace_version(self._workspace_files())
        if restored != checkpoint.workspace_version:
            raise WorkspaceDivergenceError(
                f"Restored workspace version {restored} does not match {checkpoint.workspace_version}"
            )
        return restored

    def restore_interrupted_file(
        self, checkpoint: CheckpointMetadata, relative: str
    ) -> WorkspaceVersion:
        """Undo only a known single-file write, leaving the Git index and other files intact."""
        self._validate_checkpoint(checkpoint)
        root = self.worktree.worktree_path
        try:
            target = _workspace_path(root, relative)
            if (
                Path(relative).as_posix() != relative
                or ".git" in Path(relative).parts
                or not is_safe_snapshot_path(relative)
                or target.resolve() != target
                or not target.parent.is_dir()
            ):
                raise WorkspaceError("Unsafe interrupted write path")
            index = git_path(root, "index")
            if _content_digest(index.read_bytes()) != checkpoint.index_sha256:
                raise WorkspaceDivergenceError("Git index changed since checkpoint")
            if _workspace_version(checkpoint.files) != checkpoint.workspace_version:
                raise WorkspaceError("Invalid checkpoint version")
            saved = {entry.path: entry for entry in checkpoint.files}
            current = {entry.path: entry for entry in self._workspace_files()}
            before = saved.pop(relative, None)
            after = current.pop(relative, None)
            if saved != current:
                raise WorkspaceDivergenceError("Other workspace files changed since checkpoint")
            if after is None or not after.exists:
                if before != after or target.exists() or target.is_symlink():
                    raise WorkspaceError("Missing or unmanaged interrupted write target")
                return checkpoint.workspace_version

            info = target.lstat()
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_mode & (stat.S_ISUID | stat.S_ISGID | stat.S_ISVTX)
                or (before is not None and before.symlink_target is not None)
                or after.executable != bool(before and before.executable)
            ):
                raise WorkspaceError("Unsafe file type or permissions for interrupted write")
            if before is None or not before.exists:
                target.unlink()
            elif before != after:
                if before.content_sha256 is None:
                    raise WorkspaceError("Missing checkpoint content digest")
                content = self._read_object(before.content_sha256)
                _write_bytes(target, content, mode=stat.S_IMODE(info.st_mode))
            if (
                self.current_version() != checkpoint.workspace_version
                or _content_digest(index.read_bytes()) != checkpoint.index_sha256
            ):
                raise WorkspaceDivergenceError("Single-file recovery diverged from checkpoint")
            return checkpoint.workspace_version
        except WorkspaceError:
            raise
        except (OSError, RuntimeError, ValueError) as exc:
            raise WorkspaceError(f"Cannot recover interrupted write: {exc}") from exc

    def release(self, checkpoint: CheckpointMetadata) -> None:
        """Release one rollback point and any content no longer referenced by another."""

        self._validate_checkpoint(checkpoint)
        references = self._references.get(checkpoint.checkpoint_id, frozenset())
        shutil.rmtree(self._checkpoint_dir(checkpoint.checkpoint_id))
        self._references.pop(checkpoint.checkpoint_id, None)
        self._delete_unreferenced_objects(references)

    def diff(self, checkpoint: CheckpointMetadata) -> str:
        """Preview current files -> checkpoint, without restoring or creating a snapshot."""
        self._validate_checkpoint(checkpoint)
        current = {entry.path: entry for entry in self._workspace_files() if entry.exists}
        saved = {entry.path: entry for entry in checkpoint.files if entry.exists}
        output = ["Rewind preview: current Worktree -> checkpoint (including saved Git index).\n"]
        limit = 64 * 1024
        for path in sorted(current.keys() | saved.keys()):
            before, after = current.get(path), saved.get(path)
            if before == after:
                continue
            action = "Add" if before is None else "Delete" if after is None else "Modify"
            output.append(f"\n{action}: {path}\n")
            if (
                before is not None
                and after is not None
                and (before.kind != after.kind or before.executable != after.executable)
            ):
                output.append("Tracking status or executable mode changed.\n")
            if (before and before.symlink_target is not None) or (
                after and after.symlink_target is not None
            ):
                output.append(
                    f"Symlink/file change: {before.symlink_target if before else None!r} -> "
                    f"{after.symlink_target if after else None!r}\n"
                )
                continue
            old = _workspace_path(self.worktree.worktree_path, path).read_bytes() if before else b""
            new = self._read_object(after.content_sha256) if after and after.content_sha256 else b""
            if max(len(old), len(new)) > limit or b"\x00" in old or b"\x00" in new:
                output.append(f"Binary or large file: {len(old)} -> {len(new)} bytes.\n")
            else:
                try:
                    old_text, new_text = old.decode("utf-8"), new.decode("utf-8")
                except UnicodeDecodeError:
                    output.append(f"Binary file: {len(old)} -> {len(new)} bytes.\n")
                else:
                    output.extend(
                        line + "\n"
                        for line in unified_diff(
                            old_text.splitlines(),
                            new_text.splitlines(),
                            fromfile=f"current/{path}" if before else "/dev/null",
                            tofile=f"checkpoint/{path}" if after else "/dev/null",
                            lineterm="",
                        )
                    )
                    if old_text.endswith("\n") != new_text.endswith("\n"):
                        output.append("Final newline differs.\n")
            if sum(map(len, output)) >= limit:
                break
        if len(output) == 1:
            output.append("No file changes. Rewind also restores the saved Git index.\n")
        result = "".join(output)
        return result[:limit] + ("\n[Diff truncated]\n" if len(result) >= limit else "")

    def _delete_unreferenced_objects(self, candidates: set[str] | frozenset[str]) -> None:
        retained = set().union(*self._references.values()) if self._references else set()
        for digest in candidates - retained:
            object_path = self._object_path(digest)
            object_path.unlink(missing_ok=True)
            if object_path.parent != self.objects_root and not any(object_path.parent.iterdir()):
                object_path.parent.rmdir()

    def current_version(self) -> WorkspaceVersion:
        return _workspace_version(self._workspace_files())

    def _workspace_files(self) -> tuple[WorkspaceFile, ...]:
        _validate_supported_repository(self.worktree.worktree_path)
        tracked = set(git_paths(self.worktree.worktree_path, "ls-files", "--cached", "-z"))
        untracked = set(
            git_paths(
                self.worktree.worktree_path,
                "ls-files",
                "--others",
                "--exclude-standard",
                "-z",
            )
        )
        return tuple(
            _workspace_file(
                self.worktree.worktree_path,
                path,
                WorkspaceFileKind.TRACKED if path in tracked else WorkspaceFileKind.UNTRACKED,
            )
            for path in sorted(tracked | untracked)
        )

    def _checkpoint_dir(self, checkpoint_id: CheckpointId) -> Path:
        if not checkpoint_id or any(
            character not in "0123456789abcdef" for character in checkpoint_id
        ):
            raise WorkspaceError("Checkpoint ID must be lowercase hexadecimal")
        path = (self.checkpoints_root / str(checkpoint_id)).resolve()
        try:
            path.relative_to(self.checkpoints_root)
        except ValueError as exc:
            raise WorkspaceError("Checkpoint path escapes the checkpoint root") from exc
        return path

    def _validate_checkpoint(self, checkpoint: CheckpointMetadata) -> None:
        if checkpoint.run_id != self.worktree.run_id:
            raise WorkspaceError("Checkpoint belongs to a different Run")
        if checkpoint.baseline_commit != self.worktree.baseline_commit:
            raise WorkspaceError("Checkpoint belongs to a different baseline")
        checkpoint_dir = self._checkpoint_dir(checkpoint.checkpoint_id)
        if not (checkpoint_dir / "manifest.json").is_file():
            raise WorkspaceError(f"Checkpoint does not exist: {checkpoint.checkpoint_id}")

    def _put_object(self, digest: str, content: bytes) -> None:
        path = self._object_path(digest)
        if path.is_file():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        temporary.write_bytes(content)
        os.replace(temporary, path)

    def _read_object(self, digest: str) -> bytes:
        path = self._object_path(digest)
        if not path.is_file():
            raise WorkspaceDivergenceError(f"Checkpoint object is missing: {digest}")
        content = path.read_bytes()
        if _content_digest(content) != digest:
            raise WorkspaceDivergenceError(f"Checkpoint object is corrupted: {digest}")
        return content

    def _object_path(self, digest: str) -> Path:
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise WorkspaceError("Checkpoint object digest must be lowercase SHA-256")
        return self.objects_root / digest[:2] / digest


def _validate_supported_repository(root: Path) -> None:
    modes = git(root, "ls-files", "--stage").splitlines()
    if any(line.startswith("160000 ") for line in modes):
        raise UnsupportedWorkspaceError("Git submodules are not supported")
    nested = next(
        (candidate for candidate in root.rglob(".git") if candidate != root / ".git"),
        None,
    )
    if nested is not None:
        raise UnsupportedWorkspaceError(
            f"Nested Git repositories are not supported: {nested.parent}"
        )


def _workspace_file(root: Path, relative_path: str, kind: WorkspaceFileKind) -> WorkspaceFile:
    path = _workspace_path(root, relative_path)
    if not path.exists() and not path.is_symlink():
        return WorkspaceFile(relative_path, kind, False, False, None, None)
    if path.is_symlink():
        target = os.readlink(path)
        digest = _content_digest(target.encode())
        return WorkspaceFile(relative_path, kind, True, False, digest, target)
    if not path.is_file():
        raise UnsupportedWorkspaceError(f"Workspace entry is not a file: {relative_path}")
    content = path.read_bytes()
    return WorkspaceFile(
        relative_path,
        kind,
        True,
        bool(path.stat().st_mode & 0o111),
        _content_digest(content),
        None,
    )


def _workspace_version(files: tuple[WorkspaceFile, ...]) -> WorkspaceVersion:
    payload = json.dumps(
        [asdict(entry) for entry in files],
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return WorkspaceVersion(f"sha256:{hashlib.sha256(payload).hexdigest()}")


def _workspace_path(root: Path, relative_path: str) -> Path:
    candidate = Path(relative_path)
    if candidate.is_absolute() or not candidate.parts or ".." in candidate.parts:
        raise WorkspaceError(f"Workspace path escapes its root: {relative_path}")
    destination = root / candidate
    try:
        destination.parent.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise WorkspaceError(f"Workspace path escapes its root: {relative_path}") from exc
    return destination


def _content_digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _write_bytes(destination: Path, content: bytes, *, mode: int | None = None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    if mode is not None:
        temporary.touch(mode=0o600, exist_ok=False)
    try:
        temporary.write_bytes(content)
        if mode is not None:
            temporary.chmod(mode)
        os.replace(temporary, destination)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise


def _write_workspace_file(destination: Path, content: bytes, *, executable: bool) -> None:
    _write_bytes(destination, content)
    mode = destination.stat().st_mode
    destination.chmod(mode | 0o111 if executable else mode & ~0o111)


def _remove_empty_directories(root: Path) -> None:
    directories = sorted(
        (path for path in root.rglob("*") if path.is_dir() and not path.is_symlink()),
        key=lambda path: len(path.parts),
        reverse=True,
    )
    for directory in directories:
        if directory != root and not any(directory.iterdir()):
            directory.rmdir()
