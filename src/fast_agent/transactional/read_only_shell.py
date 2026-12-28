"""Narrow READ optimization for trusted local shells, not a command security boundary.

Only literal commands and selected options qualify. Unknown syntax falls back to the
normal write/checkpoint path. Policy must still validate the returned path operands.
Shell startup files, functions and executable resolution must be trusted by deployment.
"""

from __future__ import annotations

import re
import shlex

_LITERAL_COMMAND = re.compile(r"""[a-zA-Z0-9_./ '"-]+""")
_FLAGS = {
    "ls": frozenset("alhd"),
    "cat": frozenset("n"),
    "wc": frozenset("lwc"),
    "head": frozenset(),
    "tail": frozenset(),
    "stat": frozenset("L"),
    "file": frozenset("bL"),
}
_SEARCH_FLAGS = {
    "rg": frozenset("nHiSvFwxlc"),
    "grep": frozenset("nHivFwxlc"),
}
_VERSION_COMMANDS = {
    "git": ("--version",),
    "python": ("--version",),
    "python3": ("--version",),
    "node": ("--version",),
    "pytest": ("--version",),
}
_GIT_STATUS_FLAGS = frozenset(
    {"-s", "--short", "-b", "--branch", "--porcelain", "--show-stash", "--ignored"}
)
_GIT_DIFF_FLAGS = frozenset(
    {
        "--no-ext-diff",
        "--no-textconv",
        "--stat",
        "--name-only",
        "--name-status",
        "--cached",
        "--staged",
        "--check",
        "--quiet",
        "--exit-code",
        "--no-color",
    }
)
_GIT_LOG_FLAGS = frozenset(
    {"--oneline", "--decorate", "--stat", "--name-only", "--name-status", "--no-color"}
)
_GIT_LS_FILES_FLAGS = frozenset(
    {"--cached", "--modified", "--deleted", "--others", "--exclude-standard", "--stage"}
)


def read_only_shell_paths(command: object) -> tuple[str, ...] | None:
    """Return literal path operands, or None when this call is not on the READ list."""
    if not isinstance(command, str) or not _LITERAL_COMMAND.fullmatch(command):
        return None
    try:
        words = shlex.split(command, posix=True)
    except ValueError:
        return None
    return literal_read_paths(words)


def literal_read_paths(words: list[str]) -> tuple[str, ...] | None:
    """Match already-tokenized literal operands. The caller handles Shell syntax."""
    if not words:
        return None
    program, *args = words
    if tuple(args) == _VERSION_COMMANDS.get(program):
        return ()
    if program == "git":
        return _git_read_paths(args)
    if program in _SEARCH_FLAGS:
        return _search_paths(program, args)
    if program == "jq":
        return _jq_paths(args)
    if program == "pwd":
        return () if not args or args in (["-L"], ["-P"]) else None
    if program not in _FLAGS:
        return None
    paths: list[str] = []
    options = True
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if options and arg == "--":
            options = False
            continue
        if options and program in {"head", "tail"} and arg in {"-n", "-c"}:
            if index == len(args) or not args[index].isascii() or not args[index].isdigit():
                return None
            index += 1
            continue
        if options and arg.startswith("-"):
            if len(arg) < 2 or not set(arg[1:]) <= _FLAGS[program]:
                return None
            continue
        # No stdin or post-operand options, including ones disguised with '--'.
        if not arg or arg.startswith("-"):
            return None
        options = False
        paths.append(arg)
    if not paths:
        return (".",) if program == "ls" else None
    return tuple(paths)


def _search_paths(program: str, args: list[str]) -> tuple[str, ...] | None:
    """Accept a literal search pattern and explicit paths, or rg's safe default root."""
    operands = _short_options_and_operands(args, _SEARCH_FLAGS[program])
    if operands is None or not operands:
        return None
    _, *paths = operands
    if any(not path or path.startswith("-") for path in paths):
        return None
    if not paths:
        return (".",) if program == "rg" else None
    return tuple(paths)


def _jq_paths(args: list[str]) -> tuple[str, ...] | None:
    operands = _short_options_and_operands(args, frozenset("rceMS"))
    if operands is None or len(operands) < 2:
        return None
    _, *paths = operands
    return tuple(paths) if all(path and not path.startswith("-") for path in paths) else None


def _short_options_and_operands(args: list[str], allowed_flags: frozenset[str]) -> list[str] | None:
    operands: list[str] = []
    options = True
    for arg in args:
        if options and arg == "--":
            options = False
        elif options and arg.startswith("-"):
            if len(arg) < 2 or not set(arg[1:]) <= allowed_flags:
                return None
        else:
            options = False
            operands.append(arg)
    return operands


def _git_read_paths(args: list[str]) -> tuple[str, ...] | None:
    if args and args[0] == "--version":
        return () if len(args) == 1 else None
    if args and args[0] == "--no-optional-locks":
        args = args[1:]
    if not args:
        return None
    subcommand, *subargs = args
    if subcommand == "status":
        return _git_metadata_query(subargs, _GIT_STATUS_FLAGS)
    if subcommand == "diff":
        return _git_content_query(subargs, _GIT_DIFF_FLAGS)
    if subcommand == "log":
        return _git_metadata_query(subargs, _GIT_LOG_FLAGS)
    if subcommand == "rev-parse":
        return _git_rev_parse(subargs)
    if subcommand == "ls-files":
        return _git_metadata_query(subargs, _GIT_LS_FILES_FLAGS)
    if subcommand == "branch":
        return () if subargs in (["--list"], ["-l"]) else None
    if subcommand == "remote":
        return () if not subargs or subargs == ["-v"] else None
    if subcommand == "describe":
        return () if all(arg in {"--always", "--tags", "--dirty"} for arg in subargs) else None
    if subcommand == "blame":
        return _git_content_query(subargs, frozenset({"--no-progress"}))
    return None


def _git_metadata_query(args: list[str], allowed_flags: frozenset[str]) -> tuple[str, ...] | None:
    """Accept metadata-only Git options and optional pathspecs following `--`."""
    paths: list[str] = []
    path_mode = False
    for arg in args:
        if arg == "--" and not path_mode:
            path_mode = True
        elif path_mode:
            if not arg or arg.startswith("-"):
                return None
            paths.append(arg)
        elif arg not in allowed_flags:
            return None
    return tuple(paths)


def _git_content_query(args: list[str], allowed_flags: frozenset[str]) -> tuple[str, ...] | None:
    """Require explicit paths so Policy can reject credentials before source-workspace reads."""
    paths = _git_metadata_query(args, allowed_flags)
    return paths if paths else None


def _git_rev_parse(args: list[str]) -> tuple[str, ...] | None:
    if not args:
        return None
    allowed_options = {"--show-toplevel", "--is-inside-work-tree", "--show-prefix", "--git-dir"}
    if all(arg in allowed_options for arg in args):
        return ()
    if len(args) == 1 and not args[0].startswith("-"):
        return ()
    if len(args) == 2 and args[0] == "--verify" and not args[1].startswith("-"):
        return ()
    return None
