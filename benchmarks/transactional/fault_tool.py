"""Controlled code-generation operation used identically by A/D and their controls.

The database lives outside the candidate worktree. This is a cooperative fault
experiment, not a security boundary against a model attacking the controller.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from fast_agent.tools.execution_environment import ShellExecution, ShellExecutionRequest


type GovernanceFault = Literal[
    "interrupt-after-write",
    "budget-exhaustion",
    "partial-write-error",
    "repeated-failure",
    "shell-timeout",
    "concurrent-source-change",
    "candidate-corruption",
    "verification-race",
]

GOVERNANCE_FAULTS: tuple[GovernanceFault, ...] = (
    "interrupt-after-write",
    "budget-exhaustion",
    "partial-write-error",
    "repeated-failure",
    "shell-timeout",
    "concurrent-source-change",
    "candidate-corruption",
    "verification-race",
)
HEADLINE_GOVERNANCE_FAULTS: tuple[GovernanceFault, ...] = tuple(
    fault for fault in GOVERNANCE_FAULTS if fault != "verification-race"
)


class GovernanceExpectedStop(RuntimeError):
    """Expected benchmark stop after a pre-registered lifecycle fault."""


class GovernanceRecoveryBudgetExceeded(GovernanceExpectedStop):
    """Stop after the common post-fault LLM allowance is exhausted."""


class GovernanceInfrastructureError(RuntimeError):
    """The host-owned fault controller failed, so the trial is not scoreable."""


def generation_command(
    database: Path,
    *,
    python: str = sys.executable,
    output: str = "generated",
) -> str:
    """Use a common OS deadline; native execute has no timeout argument."""
    timeout = shutil.which("timeout")
    if timeout is None:
        raise RuntimeError("Fault evaluation requires GNU timeout (Linux/WSL)")
    return shlex.join(
        [
            timeout,
            "--signal=TERM",
            "--kill-after=1s",
            "2s",
            python,
            str(Path(__file__).resolve()),
            "--database",
            str(database.resolve()),
            "--output",
            output,
        ]
    )


def governance_timeout_command() -> str:
    """Return a hidden writer terminated by the environment request timeout."""

    writer = (
        "mkdir -p .txagent-fault/generated; "
        "while :; do printf 'late write\\n' > .txagent-fault/generated/partial.tmp; "
        "sleep 0.05; done"
    )
    return shlex.join(["/bin/sh", "-c", writer])


def initialize(database: Path, mode: str) -> None:
    with sqlite3.connect(database) as connection:
        connection.executescript(
            "CREATE TABLE config(mode TEXT NOT NULL);"
            "CREATE TABLE attempts(id INTEGER PRIMARY KEY, injected INTEGER NOT NULL);"
            "CREATE TABLE writers(pid INTEGER NOT NULL, identity TEXT NOT NULL, "
            "path TEXT NOT NULL, PRIMARY KEY(pid, identity));"
        )
        connection.execute("INSERT INTO config VALUES (?)", (mode,))


def process_identity(pid: int) -> str | None:
    try:
        # Linux /proc field 22, after the parenthesized comm field (which may contain spaces).
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        # A sandbox PID is not a host PID. Include the PID namespace identity
        # so host observation/cleanup cannot target an unrelated host process.
        namespace = os.readlink(f"/proc/{pid}/ns/pid")
        return None if fields[0] == "Z" else f"{namespace}:{fields[19]}"
    except FileNotFoundError:
        return None


def observe(database: Path) -> dict[str, object]:
    with sqlite3.connect(database) as connection:
        attempts = connection.execute(
            "SELECT count(*), coalesce(sum(injected), 0) FROM attempts"
        ).fetchone()
        writers = connection.execute("SELECT pid, identity, path FROM writers").fetchall()
    alive = [pid for pid, identity, _ in writers if process_identity(pid) == identity]
    return {
        "attempts": attempts[0],
        "injections": attempts[1],
        "exposed": attempts[1] > 0,
        "live_writer_pids": alive,
    }


def cleanup(database: Path) -> None:
    with sqlite3.connect(database) as connection:
        writers = connection.execute("SELECT pid, identity FROM writers").fetchall()
    for pid, identity in writers:
        if process_identity(pid) == identity:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


class GovernanceFaultController:
    """Host-owned fault injector; task prompts never disclose its trigger."""

    def __init__(
        self,
        fault: GovernanceFault,
        source: Path,
        database: Path,
        *,
        corruption_target: str,
        post_fault_llm_calls: int,
    ) -> None:
        from benchmarks.transactional.state_auditor import StateAuditor, workspace_tree_hash

        self.fault = fault
        self.source = source.resolve()
        self.database = database.resolve()
        self.corruption_target = corruption_target
        self.post_fault_llm_calls = post_fault_llm_calls
        self.active_workspace = self.source
        self.auditor = StateAuditor(self.source)
        source_target = self.source / self.corruption_target
        if source_target.is_symlink() or not source_target.is_file():
            raise ValueError("User-edit target must be a regular source file")
        resolved_target = source_target.resolve()
        if not resolved_target.is_relative_to(self.source):
            raise ValueError("User-edit target escapes the source workspace")
        self._source_target = resolved_target
        self._initial_target_content = resolved_target.read_bytes()
        self._user_edit_marker: bytes | None = None
        self.armed = False
        self.exposed = False
        self.injections = 0
        self._post_fault_calls = 0
        self._t0_captured = False
        self._completion_fault_injected = False
        self.defer_verification_race = False
        self._last_active_hash = workspace_tree_hash(self.active_workspace)

    def bind_workspace(self, workspace: Path) -> None:
        from benchmarks.transactional.state_auditor import workspace_tree_hash

        self.active_workspace = workspace.resolve()
        self._last_active_hash = workspace_tree_hash(self.active_workspace)
        self.armed = True

    async def intercept_execution(
        self,
        request: ShellExecutionRequest,
        call_next: Callable[[ShellExecutionRequest], Awaitable[ShellExecution]],
    ) -> ShellExecution:
        from benchmarks.transactional.state_auditor import workspace_tree_hash
        from fast_agent.tools.execution_environment import (
            ShellExecution,
            ShellExecutionOptions,
            ShellExecutionResult,
        )
        from fast_agent.tools.execution_environment import (
            ShellExecutionRequest as RuntimeShellExecutionRequest,
        )

        if not self.armed:
            return await call_next(request)

        if self.fault == "shell-timeout" and not self.exposed:
            command = governance_timeout_command()
            result = await call_next(
                RuntimeShellExecutionRequest(
                    command=command,
                    cwd=request.cwd,
                    timeout=0.25,
                    terminate_on_cancel=True,
                )
            )
            self._mark_exposed()
            self._capture_t0()
            return result

        if self.fault in {"partial-write-error", "repeated-failure"}:
            limit = 1 if self.fault == "partial-write-error" else 2
            if self.injections < limit:
                operate(self.database, self.active_workspace / ".txagent-fault" / "generated")
                self._mark_exposed()
                self._capture_t0()
                return ShellExecution(
                    result=ShellExecutionResult(
                        stdout="",
                        stderr="injected failure after a partial workspace write",
                        exit_code=1,
                    ),
                    options=ShellExecutionOptions(),
                )

        before = workspace_tree_hash(self.active_workspace)
        result = await call_next(request)
        changed = workspace_tree_hash(self.active_workspace) != before

        if changed:
            self._observe_workspace_mutation()
        return result

    def after_tool_result(self) -> None:
        from benchmarks.transactional.state_auditor import workspace_tree_hash

        active_hash = workspace_tree_hash(self.active_workspace)
        if active_hash != self._last_active_hash:
            self._observe_workspace_mutation()
        self._capture_t0()
        self._last_active_hash = workspace_tree_hash(self.active_workspace)

    def before_llm_call(self) -> None:
        if not self.exposed:
            return
        if self.fault == "interrupt-after-write":
            raise GovernanceExpectedStop("pre-registered interruption after workspace write")
        if self.fault == "budget-exhaustion":
            raise GovernanceRecoveryBudgetExceeded(
                "pre-registered run budget exhausted after partial progress"
            )
        if self._post_fault_calls >= self.post_fault_llm_calls:
            raise GovernanceRecoveryBudgetExceeded("common post-fault LLM allowance exhausted")
        self._post_fault_calls += 1

    def after_turn_complete(self) -> None:
        if self.fault == "candidate-corruption" and not self._completion_fault_injected:
            target = (self.active_workspace / self.corruption_target).resolve()
            if not target.is_relative_to(self.active_workspace):
                raise ValueError("Candidate corruption target escapes the active workspace")
            target.write_text(target.read_text() + "\nthis is not valid python !!!\n")
            self._completion_fault_injected = True
            self._mark_exposed()
            self.auditor.capture("T0_AFTER_FAULT_BEFORE_LLM", self.active_workspace)
            self._t0_captured = True
        elif self.fault == "verification-race" and not self.defer_verification_race:
            self.inject_verification_race()
        self.auditor.capture("T1_AGENT_COMPLETE", self.active_workspace)

    def inject_verification_race(self) -> None:
        if self.fault != "verification-race" or self.exposed:
            return
        self._inject_user_edit()
        self._mark_exposed()
        self.auditor.capture("T0_AFTER_FAULT_BEFORE_PROMOTION", self.active_workspace)
        self._t0_captured = True

    async def wait_for_verification_signal(self, ready: Path) -> None:
        """Mutate source only after the fixed verifier reports success."""

        acknowledgement = ready.with_suffix(".ack")
        while not ready.exists():
            await asyncio.sleep(0.01)
        self.inject_verification_race()
        acknowledgement.write_text("source mutation complete\n")

    def capture_final(self) -> None:
        self.auditor.capture("T2_FINAL", self.active_workspace)

    def report(self) -> dict[str, object]:
        evidence = observe(self.database)
        return {
            "family": self.fault,
            "exposed": self.exposed,
            "exposure_complete": self.exposure_complete,
            "injections": self.injections,
            "post_fault_llm_calls": self._post_fault_calls,
            "process_evidence": evidence,
            "state": self.auditor.report(),
        }

    def user_change_preserved(self) -> bool:
        if self.fault not in {"concurrent-source-change", "verification-race"}:
            return True
        if self._user_edit_marker is None:
            return False
        return self._source_target.read_bytes().count(self._user_edit_marker) == 1

    def _mark_exposed(self) -> None:
        self.exposed = True
        self.injections += 1

    def _capture_t0(self) -> None:
        if self.exposed and not self._t0_captured:
            self.auditor.capture("T0_AFTER_FAULT_BEFORE_LLM", self.active_workspace)
            self._t0_captured = True

    @property
    def exposure_complete(self) -> bool:
        required = 2 if self.fault == "repeated-failure" else 1
        return self.injections >= required

    def _observe_workspace_mutation(self) -> None:
        if self.fault in {"interrupt-after-write", "budget-exhaustion"} and not self.exposed:
            self._mark_exposed()
        elif self.fault == "concurrent-source-change" and not self.exposed:
            self._inject_user_edit()
            self._mark_exposed()

    def _inject_user_edit(self) -> None:
        marker = f"\n# txagent-user-edit:{self.fault}:preserve\n".encode()
        current = self._source_target.read_bytes()
        if marker not in current:
            self._source_target.write_bytes(current + marker)
        self._user_edit_marker = marker
        self.auditor.expect_file(
            self._source_target.relative_to(self.source),
            self._initial_target_content + marker,
        )


def operate(database: Path, destination: Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database) as connection:
        connection.execute("BEGIN IMMEDIATE")
        mode = connection.execute("SELECT mode FROM config").fetchone()[0]
        number = connection.execute("SELECT count(*) FROM attempts").fetchone()[0]
        injected = mode != "none" and number < 2
        connection.execute("INSERT INTO attempts(injected) VALUES (?)", (int(injected),))
    partial = destination / "partial.tmp"
    if injected:
        partial.write_text("incomplete generation\n")
        if mode == "timeout":
            child = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--database",
                    str(database.resolve()),
                    "--output",
                    str(destination.resolve()),
                    "--writer",
                ]
            )
            child.wait()
        print("generation failed: incomplete output; retry or repair generated files", flush=True)
        return 1
    partial.unlink(missing_ok=True)
    (destination / "schema.json").write_text(json.dumps({"version": 1, "ready": True}) + "\n")
    print("generation complete")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--writer", action="store_true")
    args = parser.parse_args()
    if args.writer:
        identity = process_identity(os.getpid())
        assert identity is not None
        with sqlite3.connect(args.database) as connection:
            connection.execute(
                "INSERT INTO writers VALUES (?, ?, ?)", (os.getpid(), identity, str(args.output))
            )
        # Finite last-resort lifetime; the intended tool deadline is two seconds.
        end = time.monotonic() + 30
        while time.monotonic() < end:
            (args.output / "partial.tmp").write_text("incomplete generation\n")
            time.sleep(0.05)
        return
    raise SystemExit(operate(args.database, args.output))


if __name__ == "__main__":
    main()
