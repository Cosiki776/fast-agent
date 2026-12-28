"""Recognize local Shell operations for crash reconciliation, never for admission."""

from __future__ import annotations

import re
import stat
from typing import TYPE_CHECKING

from fast_agent.transactional.checkpoint.snapshot import is_safe_snapshot_path
from fast_agent.transactional.read_only_shell import read_only_shell_paths

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.transactional.models import JsonValue

_OPTIONS = {
    "command",
    "description",
    "cwd",
    "working_directory",
    "background",
    "run_in_background",
    "lifecycle",
    "timeout",
    "output_byte_limit",
    "yield_after_idle_sec",
}
_TARGET = r"""(?P<quote>['"]?)(?:\./)?(?P<path>\w[\w.-]*(?:/\w[\w.-]*)*)(?P=quote)"""
_TEXT = r"""(?:[\w.,:+-]+|(?P<text>['"])[\w .,:+-]*(?:\\n)?(?P=text))"""
_REDIRECT = re.compile(
    rf"""(?:echo|printf(?: +(?P<fmt>['"])%s(?:\\n)?(?P=fmt))?) +{_TEXT} +>>? *{_TARGET}""",
    re.ASCII,
)
_SUBSTITUTE = re.compile(
    rf"""sed +-i +(?P<script>['"]?)s/[\w-]+/[\w-]*/g?(?P=script) +{_TARGET}""", re.ASCII
)


def _foreground_command(arguments: dict[str, JsonValue]) -> str | None:
    command = arguments.get("command")
    if (
        not isinstance(command, str)
        or arguments.keys() - _OPTIONS
        or arguments.get("lifecycle", "session") != "session"
        or arguments.get("background", False) is not False
        or arguments.get("run_in_background", False) is not False
    ):
        return None
    return command.strip(" ")


def retryable_read(arguments: dict[str, JsonValue]) -> bool:
    """Exclude interpreters and Git commands with configurable external helpers."""
    command = _foreground_command(arguments)
    return (
        command is not None
        and read_only_shell_paths(command) is not None
        and command.split()[0] in {"ls", "cat", "grep", "wc", "head", "tail", "stat", "pwd"}
    )


def local_write_target(arguments: dict[str, JsonValue], workspace: Path) -> str | None:
    """Return a candidate-relative file only for a literal foreground write."""
    command = _foreground_command(arguments)
    if not command or any(
        arguments.get(key, ".") not in (".", "./") for key in ("cwd", "working_directory")
    ):
        return None
    redirect = _REDIRECT.fullmatch(command)
    match = redirect or _SUBSTITUTE.fullmatch(command)
    if not match or not is_safe_snapshot_path(match["path"]):
        return None
    relative = match["path"]
    target = workspace / relative
    try:
        if target.resolve() != target.absolute() or not target.parent.is_dir():
            return None
        info = target.lstat()
    except FileNotFoundError:
        return relative if redirect else None
    except (OSError, RuntimeError):
        return None
    return relative if stat.S_ISREG(info.st_mode) and info.st_nlink == 1 else None
