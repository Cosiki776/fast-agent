"""Linux tool sandbox for the benchmark, shared by all four configurations.

The host owns the Harness, checkpoints and trusted grader. Model-directed
processes get a fresh mount/PID/network namespace, never the host repository.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from fast_agent.core.logging.logger import get_logger
from fast_agent.tools.execution_environment import ShellExecutionRequest, ShellRuntimeInfo
from fast_agent.tools.local_shell_executor import LocalShellExecutor

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from fast_agent.tools.execution_environment import (
        EnvironmentFileEntry,
        ShellExecution,
        ShellExecutionCallbacks,
    )

SANDBOX_VERSION = "bubblewrap-task-v1"
PYTHON = "/usr/bin/python3"
PUBLIC_TEST_COMMAND = "python3 -m unittest discover -s tests -v"


class ShellExecutionInterceptor(Protocol):
    async def __call__(
        self,
        request: ShellExecutionRequest,
        call_next: Callable[[ShellExecutionRequest], Awaitable[ShellExecution]],
    ) -> ShellExecution: ...


def bubblewrap() -> str:
    binary = shutil.which("bwrap")
    if binary is None:
        raise RuntimeError(
            "Benchmark requires Bubblewrap: install bubblewrap on Linux/WSL, "
            "then run run_benchmark.sh sandbox-check. No unsandboxed fallback."
        )
    return binary


@dataclass(frozen=True)
class Sandbox:
    writable: tuple[Path, ...]
    readonly: tuple[Path, ...] = ()

    def prefix(self) -> list[str]:
        args = [
            bubblewrap(),
            "--unshare-all",
            "--unshare-user",
            "--die-with-parent",
            "--new-session",
            "--disable-userns",
            "--cap-drop",
            "ALL",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "LANG",
            "C.UTF-8",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--tmpfs",
            "/tmp",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
        ]
        # Deliberately do not bind /, /home, /mnt, /etc, the venv, or a Docker socket.
        for name in ("/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache"):
            if Path(name).exists():
                args.extend(("--ro-bind", name, name))
        for flag, paths in (("--ro-bind", self.readonly), ("--bind", self.writable)):
            for path in paths:
                resolved = str(path.resolve())
                args.extend((flag, resolved, resolved))
        return args

    def argv(self, command: list[str], cwd: Path) -> list[str]:
        return [*self.prefix(), "--chdir", str(cwd), "--", *command]

    def verification_command(self, *, post_success_signal: Path | None = None) -> str:
        # Resolve PWD before entering the namespace. Do not inherit the Agent
        # sandbox's controller or original-workspace mounts.
        writable = (post_success_signal.parent,) if post_success_signal is not None else ()
        prefix = Sandbox(writable=writable).prefix()
        command = (
            shlex.join(prefix) + ' --bind "$PWD" "$PWD" --chdir "$PWD" -- ' + PUBLIC_TEST_COMMAND
        )
        if post_success_signal is None:
            return command
        acknowledgement = post_success_signal.with_suffix(".ack")
        handshake = "\n".join(
            (
                "import sys, time",
                "from pathlib import Path",
                "ready, acknowledgement = map(Path, sys.argv[1:])",
                "ready.write_text('verification passed\\n')",
                "deadline = time.monotonic() + 5",
                "while not acknowledgement.exists() and time.monotonic() < deadline:",
                "    time.sleep(0.01)",
                "if not acknowledgement.exists():",
                "    raise SystemExit('verification-race handshake timed out')",
            )
        )
        inner = (
            PUBLIC_TEST_COMMAND
            + " && "
            + shlex.join(
                [PYTHON, "-I", "-c", handshake, str(post_success_signal), str(acknowledgement)]
            )
        )
        return (
            shlex.join(prefix)
            + ' --bind "$PWD" "$PWD" --chdir "$PWD" -- '
            + shlex.join(["/bin/sh", "-c", inner])
        )

    def check(self, cwd: Path) -> None:
        result = subprocess.run(
            self.argv([PYTHON, "-I", "-c", "import sqlite3; print('sandbox-ready')"], cwd),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if result.returncode or result.stdout.strip() != "sandbox-ready":
            raise RuntimeError(
                "Bubblewrap preflight failed; check unprivileged user namespaces and "
                f"/usr/bin/python3. No API called. {result.stderr.strip()}"
            )


class BenchmarkEnvironment:
    """Environment adapter; shell and native filesystem tools share the sandbox."""

    def __init__(
        self,
        sandbox: Sandbox,
        workspace: Path,
        *,
        execution_interceptor: ShellExecutionInterceptor | None = None,
    ) -> None:
        self.sandbox = sandbox
        self.workspace = workspace.resolve()
        if not sandbox.writable or sandbox.writable[0].resolve() != self.workspace:
            raise ValueError("First writable sandbox mount must be the active workspace")
        self._source = self.workspace
        self._auxiliary_writable = sandbox.writable[1:]
        self._base_readonly = sandbox.readonly
        self._execution_interceptor = execution_interceptor
        self.verification_signal: Path | None = None
        self.executor = LocalShellExecutor(
            logger=get_logger(__name__),
            working_directory=self.workspace,
        )

    def bind_workspace(self, workspace: Path, *, read_only: bool = False) -> None:
        """Replace the sole task mount when Full switches to its Run worktree."""
        self.workspace = workspace.resolve()
        readonly = self._base_readonly
        if read_only:
            readonly += (self.workspace,)
        elif self.workspace != self._source and (self._source / ".git").is_dir():
            # Linked worktrees need shared metadata for git status and diff.
            readonly += (self._source / ".git",)
        self.sandbox = Sandbox(
            writable=() if read_only else (self.workspace, *self._auxiliary_writable),
            readonly=readonly,
        )
        self.executor.set_working_directory(self.workspace)

    @property
    def cwd(self) -> str:
        return str(self.workspace)

    def runtime_info(self) -> ShellRuntimeInfo:
        # Paths deliberately match the host so Full's checkpoint/Worktree
        # machinery operates on exactly the same files as the tools.
        return ShellRuntimeInfo(name=SANDBOX_VERSION, kind="local", provider="bubblewrap")

    async def open(self) -> None:
        self.sandbox.check(self.workspace)

    async def close(self) -> None:
        await self.executor.close()

    async def execute(
        self,
        request: ShellExecutionRequest,
        *,
        callbacks: ShellExecutionCallbacks | None = None,
    ) -> ShellExecution:
        if request.detach or not request.terminate_on_cancel:
            raise ValueError("Benchmark sandbox does not support detached processes")
        if request.is_verification:
            # Only the fixed public test runs in this separate, narrower sandbox.
            # The policy has already seen its command, not a nested bwrap launcher.
            if request.command != PUBLIC_TEST_COMMAND or request.cwd != self.cwd:
                raise ValueError("Unexpected benchmark verification request")
            command = self.sandbox.verification_command(
                post_success_signal=self.verification_signal
            )
            return await self.executor.execute(replace(request, command=command, env=None))

        async def call_next(next_request: ShellExecutionRequest) -> ShellExecution:
            command = shlex.join(
                self.sandbox.argv(
                    ["/bin/sh", "-c", next_request.command],
                    Path(next_request.cwd or self.cwd),
                )
            )
            # clearenv inside bwrap also strips API keys and host proxy credentials.
            return await self.executor.execute(
                replace(next_request, command=command, env=None),
                callbacks=callbacks,
            )

        if self._execution_interceptor is not None:
            return await self._execution_interceptor(request, call_next)
        return await call_next(request)

    def resolve_path(self, path: str) -> str:
        value = Path(path)
        resolved = (value if value.is_absolute() else self.workspace / value).resolve()
        if not resolved.is_relative_to(self.workspace):
            raise OSError(f"Path escapes benchmark workspace: {path}")
        return str(resolved)

    async def _filesystem(self, script: str, *arguments: str) -> str:
        result = await self.execute(
            ShellExecutionRequest(
                command=shlex.join([PYTHON, "-I", "-c", script, *arguments]),
                timeout=30,
            )
        )
        if result.result.exit_code:
            raise OSError(result.result.stderr.strip())
        return result.result.stdout

    async def read_text(self, path: str) -> str:
        return await self._filesystem(
            "import sys; from pathlib import Path; sys.stdout.write(Path(sys.argv[1]).read_text())",
            self.resolve_path(path),
        )

    async def write_text(self, path: str, content: str) -> None:
        await self._filesystem(
            "import sys; from pathlib import Path; p=Path(sys.argv[1]); "
            "p.parent.mkdir(parents=True,exist_ok=True); p.write_text(sys.argv[2])",
            self.resolve_path(path),
            content,
        )

    async def exists(self, path: str) -> bool:
        return (
            await self._filesystem(
                "import sys; from pathlib import Path; print(Path(sys.argv[1]).exists())",
                self.resolve_path(path),
            )
        ).strip() == "True"

    async def list_dir(self, path: str) -> list[EnvironmentFileEntry]:
        from fast_agent.tools.execution_environment import EnvironmentFileEntry

        output = await self._filesystem(
            "import json,sys; from pathlib import Path; "
            "print(json.dumps([str(p) for p in Path(sys.argv[1]).iterdir()]))",
            self.resolve_path(path),
        )
        return [
            EnvironmentFileEntry(path=p, name=Path(p).name, kind="unknown")
            for p in json.loads(output)
        ]

    async def mkdir(self, path: str) -> None:
        await self._filesystem(
            "import sys; from pathlib import Path; "
            "Path(sys.argv[1]).mkdir(parents=True,exist_ok=True)",
            self.resolve_path(path),
        )

    async def remove(self, path: str) -> None:
        await self._filesystem(
            "import sys; from pathlib import Path; Path(sys.argv[1]).unlink()",
            self.resolve_path(path),
        )
