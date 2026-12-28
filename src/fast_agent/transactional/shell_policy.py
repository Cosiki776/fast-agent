"""Static admission rules for literal local shell commands.

Only the supported syntax can earn automatic admission. Splitting into commands is
also useful for spotting a hard denial after an unrecognized command. This parser
never expands variables, resolves executables, or evaluates shell code.
"""

from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fast_agent.transactional.read_only_shell import literal_read_paths

if TYPE_CHECKING:
    from collections.abc import Iterator

# Keep quoted separators inside words. Unsupported syntax requires approval.
_TOKEN = re.compile(
    r"""(?P<word>(?:[^\s'"\\;&|<>()]|'[^']*'|"(?:[^"\\]|\\.)*"|\\[^\n])+)"""
    r"""|(?P<op>&&|\|\||>>|[;&|<>()\n])|(?P<invalid>[^ \t])"""
)
_LITERAL_WORD = re.compile(r"""(?:[^'"$\x60*?\[\]{}~#\\]|'[^']*'|"[^"$\x60\\]*")+""")
_ASSIGNMENT = re.compile(r"[a-zA-Z_]\w*=")
_HOST_COMMANDS = frozenset(
    "mount umount dd fdisk parted mkfs modprobe insmod rmmod at shutdown reboot halt "
    "poweroff useradd userdel usermod passwd iptables ufw firewall-cmd "
    "reg net powershell pwsh wmic sc netsh".split()
)
_SERVICE_ACTIONS = frozenset(
    "enable disable start stop restart reload mask unmask daemon-reload edit set-default "
    "isolate bootstrap bootout load unload kickstart remove".split()
)
_NETWORK = frozenset("curl wget ssh scp rsync nc ncat netcat sftp ftp telnet".split())
_GIT_MUTATIONS = frozenset(
    "commit checkout switch merge rebase reset cherry-pick revert am stash clean".split()
)
_GIT_REF_FLAGS = frozenset(
    "-d -m -c -f -u --delete --move --copy --force --create-reflog "
    "--edit-description --set-upstream-to --unset-upstream".split()
)
_CLUSTER_RESOURCES = re.compile(
    r"(?:namespaces?|ns|customresourcedefinitions?|crds?|persistentvolumes?|pvs?|"
    r"clusterroles?|clusterrolebindings?|nodes?)(?:[./]|$)"
)


@dataclass(frozen=True, slots=True)
class ShellSegment:
    words: list[str]
    separator: str
    redirects: tuple[str, ...]
    literal: bool


def shell_segments(command: str) -> Iterator[ShellSegment]:
    words: list[str] = []
    redirects: list[str] = []
    redirect = False
    literal = True
    for token in _TOKEN.finditer(command):
        raw = token.group()
        if token.lastgroup == "word":
            literal &= _LITERAL_WORD.fullmatch(raw) is not None
            value = shlex.split(raw)[0]
            if redirect:
                redirects.append(value)
                redirect = False
            else:
                words.append(value)
        elif raw in {">", ">>", "<"}:
            literal &= not redirect and bool(words)
            redirect = True
        else:
            if words or redirects or redirect or raw not in {";", "\n"}:
                yield ShellSegment(
                    words,
                    raw,
                    tuple(redirects),
                    literal and not redirect and raw in {";", "\n", "&&", "||", "|"},
                )
            words, redirects, redirect, literal = [], [], False, True
    if words or redirects or redirect:
        yield ShellSegment(words, "", tuple(redirects), literal and not redirect)


def looks_like_path(value: str) -> bool:
    """ZeroClaw's path heuristic, independent of the executable."""
    return (
        "/" in value
        or value.startswith("~")
        or value in {".", ".."}
        or (os.name == "nt" and (value[1:3] == ":\\" or value.startswith("\\\\")))
    )


def shell_argument_values(words: list[str]) -> Iterator[str]:
    """Port of ZeroClaw's forbidden_path_argument over already unquoted words.

    The lexer separates redirect targets, including ones touching the executable.
    """
    args = iter(words)
    for word in args:
        if not _ASSIGNMENT.match(word):
            break  # Skip the executable after any leading environment assignments.
    for arg in args:
        if not arg or "://" in arg:
            continue
        if not arg.startswith("-"):
            yield arg
            continue
        # --file=PATH or -f=PATH, and attached short options such as -C../repo.
        _, _, assigned = arg.partition("=")
        if assigned:
            yield assigned
        if not arg.startswith("--") and len(arg) > 2:
            attached = arg[2:].lstrip("=")
            if attached and attached != assigned:
                yield attached


def _risk_command(words: list[str]) -> tuple[str, list[str]]:
    # Inspect wrapped executables for denials, but never grant them the inner allowlist.
    i = 0
    while i < len(words):
        if _ASSIGNMENT.match(words[i]):
            i += 1
            continue
        name = words[i].rsplit("/", 1)[-1].lower().removesuffix(".exe")
        i += 1
        if name not in {"env", "command", "exec"}:
            if name == "git":
                while i < len(words) and words[i].startswith("-"):
                    i += (
                        2
                        if words[i] in {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}
                        else 1
                    )
            return name, [arg.lower() for arg in words[i:]]
        while i < len(words) and words[i].startswith("-"):
            i += 2 if words[i] in {"-u", "-C", "--unset", "--chdir"} else 1
    return "", []


def command_denial(words: list[str]) -> str | None:
    name, args = _risk_command(words)
    verb = args[0] if args else ""
    if name in {"sudo", "doas", "pkexec", "su", "runas"}:
        return "privilege escalation command is forbidden"
    if name in {"rm", "rmdir", "chmod", "chown", "del", "format", "icacls", "takeown"} or (
        name == "find" and "-delete" in args
    ):
        return "destructive file or permission change is forbidden"
    if (
        name in _HOST_COMMANDS
        or name.startswith("mkfs.")
        or (name in {"systemctl", "service", "launchctl"} and _SERVICE_ACTIONS.intersection(args))
        or (name == "crontab" and args != ["-l"])
    ):
        return "host system mutation command is forbidden"
    if name in _NETWORK and any(
        target in arg
        for arg in args
        for target in ("169.254.169.254", "100.100.100.200", "metadata.google.internal")
    ):
        return "cloud metadata access is forbidden"
    if name == "git":
        if verb in _GIT_MUTATIONS or (
            verb in {"branch", "tag"}
            and (
                (len(args) > 1 and not args[1].startswith("-"))
                or any(arg.split("=")[0] in _GIT_REF_FLAGS for arg in args[1:])
                or (verb == "tag" and set(args) & {"-a", "-s", "--annotate", "--sign"})
            )
        ):
            return "Git HEAD or shared reference mutation is not transactionally recoverable"
        if verb == "update-ref" or (
            verb == "push"
            and any(
                arg.startswith(("+", ":", "--force"))
                or arg.split("=")[0] in {"--mirror", "--delete", "--prune"}
                or re.fullmatch(r"-[a-z]*[fd][a-z]*", arg)
                for arg in args[1:]
            )
        ):
            return "destructive remote command is forbidden"
    if (name == "terraform" and verb == "destroy") or (
        name == "kubectl" and "delete" in args and any(_CLUSTER_RESOURCES.match(a) for a in args)
    ):
        return "destructive remote command is forbidden"
    return None


def requests_network(words: list[str]) -> bool:
    if not words:
        return False
    program, *args = words
    name = program.rsplit("/", 1)[-1]
    if program not in {name, f"/usr/bin/{name}", f"/bin/{name}"}:
        return False
    verb = args[0] if args else ""
    return (
        name in _NETWORK
        or (name == "git" and verb == "push")
        or (
            name == "git"
            and verb == "remote"
            and args[1:2] in (["add"], ["remove"], ["rename"], ["set-url"])
        )
        or (
            name == "gh"
            and verb == "pr"
            and args[1:2] in (["create"], ["close"], ["merge"], ["reopen"])
        )
        or (name in {"npm", "pnpm", "yarn", "cargo", "docker"} and verb in {"publish", "push"})
        or (name in {"npm", "pnpm", "yarn"} and verb in {"install", "i", "ci", "add"})
        or (name == "yarn" and args[:2] == ["global", "add"])
        or (name in {"pip", "pip3", "pipx"} and verb == "install")
        or (
            name == "uv"
            and (verb == "sync" or args[:2] in (["tool", "install"], ["pip", "install"]))
        )
        or (name == "twine" and verb == "upload")
        or (name == "terraform" and verb == "apply")
        or (name == "kubectl" and verb in {"apply", "delete"})
    )


def _allowed_find(args: list[str]) -> bool:
    i = 0
    while i < len(args) and not args[i].startswith("-") and args[i] != "!":
        i += 1
    while i < len(args):
        if args[i] in {"-name", "-iname", "-path", "-type", "-maxdepth", "-mindepth"}:
            i += 2
        elif args[i] in {"-not", "!", "-a", "-o", "-print", "-print0", "-prune"}:
            i += 1
        else:
            return False
    return i == len(args)


def is_allowed_command(words: list[str]) -> bool:
    """Check allowed command forms only. Path checks also cover unlisted commands."""
    if not words:
        return False
    name, *args = words
    if name in {"echo", "true", "false"}:
        return True
    if name == "printf":
        return bool(args) and not args[0].startswith("-")
    if name == "exit":
        return not args or (len(args) == 1 and args[0].isdigit())
    if name == "cd":
        return len(args) == 1 and bool(args[0]) and not args[0].startswith("-")
    if name == "test":
        return len(args) == 2 and args[0] in {"-f", "-d", "-e", "-s"}
    if name == "touch":
        return bool(args) and not any(arg.startswith("-") for arg in args)
    if name == "sed":
        return (
            len(args) == 3
            and args[0] == "-i"
            and re.fullmatch(r"s/[\w-]+/[\w-]*/g?", args[1]) is not None
            and not args[2].startswith("-")
        )
    if name == "find":
        return _allowed_find(args)
    if name in {"head", "tail"} and args and re.fullmatch(r"-\d+", args[0]):
        return not any(a.startswith("-") for a in args[1:])
    if name in {"grep", "rg"} and args:
        if args[0] == "-e":
            args = args[1:]
        elif name == "grep" and re.fullmatch(r"-[nHivFwxlcq]+", args[0]):
            args = args[1:]
        if args and not args[0].startswith("-") and not any(a.startswith("-") for a in args[1:]):
            return True
    if name == "git":
        if args in (["branch"], ["branch", "-a"], ["tag"], ["tag", "--list"]):
            return True
        if args[:2] in (["branch", "--list"], ["tag", "--list"]) and all(
            not a.startswith("-") for a in args[2:]
        ):
            return True
        if (
            args[:1] == ["add"]
            and len(args) > 1
            and all(not a.startswith(("-", ":")) for a in args[1:])
        ):
            return True
        if args and args[0] in {"log", "diff"} and "--" not in args:
            flags = [a for a in args[1:] if not re.fullmatch(r"-\d+", a)]
            return literal_read_paths(["git", args[0], *flags, "--", "."]) is not None
    if name in {"python", "python3"} and args[:1] == ["-m"] and len(args) > 1:
        if args[1] not in {"pytest", "unittest", "ruff", "black"}:
            return False
        name, *args = args[1:]
    if name == "uv" and args[:1] == ["run"]:
        args = args[2:] if args[1:2] == ["--no-sync"] else args[1:]
        if not args or args[0] not in {"pytest", "ruff", "black"}:
            return False
        name, *args = args
    if name in {"pytest", "unittest", "ruff", "black", "eslint"}:
        flags = {
            "-q",
            "-v",
            "-vv",
            "-x",
            "-s",
            "--quiet",
            "--verbose",
            "--check",
            "--fix",
            "--diff",
        }
        return all(a in flags or (not a.startswith("-") and "=" not in a) for a in args)
    if name in {"npm", "pnpm", "yarn"} and (
        args == ["test"]
        or (len(args) == 2 and args[0] == "run" and args[1] in {"test", "build", "lint"})
    ):
        return True
    if name in {"cargo", "go", "mvn"} and args in (["test"], ["build"], ["check"]):
        return True
    return literal_read_paths(words) is not None
