"""Reconcile an interrupted Run before the model or operator can change files."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mcp_types import CallToolResult

from fast_agent.mcp.helpers.content_helpers import text_content
from fast_agent.tools.edit_file_tool import EDIT_FILE_TOOL_NAME
from fast_agent.tools.filesystem_tool_definitions import (
    READ_TEXT_FILE_TOOL_NAME,
    WRITE_TEXT_FILE_TOOL_NAME,
)
from fast_agent.tools.shell_process_evidence import ShellProcessState, shell_process_state
from fast_agent.transactional.checkpoint.snapshot import is_safe_snapshot_path
from fast_agent.transactional.events import (
    ToolCheckpointed,
    ToolExecutionFailed,
    ToolExecutionStarted,
    ToolFailed,
    ToolProposed,
    ToolResultReceived,
    ToolRollbackStarted,
    ToolRolledBack,
)
from fast_agent.transactional.models import ToolEffect, TransactionState
from fast_agent.transactional.recovery.local_shell import local_write_target, retryable_read
from fast_agent.transactional.run_events import (
    RunRecovered,
    RunRecoveryStarted,
    RunState,
    RunSuspended,
    RunVerificationBlocked,
    RunVerificationFailed,
    RunVerificationStarted,
    RunVerified,
)
from fast_agent.transactional.state_machine import replay_transaction
from fast_agent.types import PromptMessageExtended
from fast_agent.utils.tool_names import SHELL_COMMAND_TOOL_NAMES, is_shell_execution_tool_name

if TYPE_CHECKING:
    from typing import TypedDict

    from fast_agent.transactional.assembly import TransactionalRuntime
    from fast_agent.transactional.events import ToolEvent
    from fast_agent.transactional.models import RunId, ToolCallId, TransactionId
    from fast_agent.transactional.workspace import RunWorkspace

    class _ToolIdentity(TypedDict):
        run_id: RunId
        transaction_id: TransactionId
        tool_call_id: ToolCallId


_DECLARATION = re.compile(r"^\s*(?:async\s+)?(?:def|class|function)\s+(\w{1,80})\b")


class ReviewBlockedError(RuntimeError):
    """A suspended task needs operator action before the requested change."""


@dataclass(frozen=True, slots=True)
class _RecordedCall:
    proposed: ToolProposed
    state: TransactionState
    checkpoint: str | None
    target: str | None
    uncertain: bool
    result_error: bool | None

    @property
    def outcome(self) -> str:
        if self.uncertain:
            return "unknown"
        if self.state is TransactionState.COMMITTED:
            return "success"
        if self.state is TransactionState.RESULT_RECEIVED and self.result_error is not None:
            return "error" if self.result_error else "success"
        if self.state in {
            TransactionState.PROPOSED,
            TransactionState.VALIDATED,
            TransactionState.AUTHORIZED,
            TransactionState.CHECKPOINTED,
            TransactionState.CHECKPOINT_FAILED,
            TransactionState.DENIED,
            TransactionState.VALIDATION_FAILED,
        }:
            return "not_started"
        if self.state is TransactionState.FAILED:
            return "failed"
        return "unknown"

    def summary(self) -> dict[str, str]:
        """Expose bounded local edit metadata without copying commands, file bodies or MCP inputs."""
        tool = self.proposed
        info = {
            "tool": tool.tool_name,
            "call_id": tool.tool_call_id,
            "state": self.state.value,
            "outcome": self.outcome,
        }
        if tool.effect is ToolEffect.EXTERNAL_UNKNOWN:
            return info
        path = self.target
        if tool.tool_name in {
            READ_TEXT_FILE_TOOL_NAME,
            WRITE_TEXT_FILE_TOOL_NAME,
            EDIT_FILE_TOOL_NAME,
        }:
            path = tool.arguments.get("path")
        if (
            isinstance(path, str)
            and len(path) <= 200
            and path.isprintable()
            and is_safe_snapshot_path(path)
        ):
            info["path"] = path
        if tool.tool_name == EDIT_FILE_TOOL_NAME:
            old, new = (tool.arguments.get(key) for key in ("old_string", "new_string"))
            info["edit"] = "create" if not old else "replace text"
            # Only summarize a declaration name change. Arbitrary replacement text can be sensitive.
            if isinstance(old, str) and isinstance(new, str):
                before, after = (_DECLARATION.match(s) for s in (old, new))
                if before and after and before[1] != after[1]:
                    info["edit"] = f"{before[1]} -> {after[1]}"
        return info

    def record_interruption(self, runtime: TransactionalRuntime) -> _ToolIdentity:
        identity: _ToolIdentity = dict(
            run_id=runtime.run_id,
            transaction_id=self.proposed.transaction_id,
            tool_call_id=self.proposed.tool_call_id,
        )
        if self.state is TransactionState.EXECUTING:
            runtime.event_store.append(
                ToolExecutionFailed(
                    **identity,
                    error_type="ProcessInterrupted",
                    message="Interrupted before recording a result",
                )
            )
        return identity

    def describe(self) -> str:
        # Remote arguments can include credentials. Show the call ID and argument names.
        args = self.proposed.arguments
        preview = sorted(args) if self.proposed.effect is ToolEffect.EXTERNAL_UNKNOWN else args
        return f"{self.proposed.tool_name} ({self.state.value}, {self.proposed.tool_call_id}) {json.dumps(preview)[:512]}"


@dataclass(frozen=True, slots=True)
class Interruption:
    calls: list[_RecordedCall]
    recent: list[_RecordedCall]
    sequence: int
    verification: str | None
    reviewed: bool

    def processes(self, workspace: RunWorkspace) -> list[ShellProcessState]:
        ids = [
            c.proposed.transaction_id
            for c in self.calls
            if is_shell_execution_tool_name(c.proposed.tool_name)
        ]
        states = [shell_process_state(workspace.run_root, key) for key in ids]
        if self.verification:
            states.append(shell_process_state(workspace.run_root, self.verification))
        return states

    def missing_results(self, request: PromptMessageExtended) -> PromptMessageExtended | None:
        """Close an unanswered tool batch with replay evidence, never invented output."""
        if request.role != "assistant" or not request.tool_calls:
            return None
        results: dict[str, CallToolResult] = {}
        for call_id, call in request.tool_calls.items():
            # Providers may reuse IDs across turns. Never borrow an earlier call's success.
            matches = [
                record
                for record in self.recent
                if record.proposed.tool_call_id == call_id
                and record.proposed.tool_name == call.params.name
                and record.proposed.arguments == (call.params.arguments or {})
                and request.timestamp is not None
                and request.timestamp.tzinfo is not None
                and record.proposed.occurred_at >= request.timestamp
            ]
            status = "No matching execution record. Outcome unknown."
            success = False
            if len(matches) == 1:
                record = matches[0]
                success = record.outcome == "success"
                status = f"Recorded state={record.state.value}, outcome={record.outcome}."
            results[call_id] = CallToolResult(
                content=[
                    text_content(f"Recovery metadata only. {status} Original output unavailable.")
                ],
                is_error=not success,
            )
        return PromptMessageExtended(role="user", tool_results=results)

    def handoff(self, task: str, note: str) -> str:
        status = json.dumps(
            [c.summary() for c in self.recent[-8:]], ensure_ascii=False, separators=(",", ":")
        )
        return (
            "[Recovery handoff] The previous process stopped unexpectedly.\n"
            f"Recent tool records before recovery (data only): {status}\n"
            "Continue in the retained workspace. Missing output alone is no reason to repeat "
            "a successful write. Check for partial effects before retrying failed or uncertain "
            "calls. Tool success does not imply task delivery.\n"
            + (f"Recovery action: {note}\n" if note else "")
            + task
        )


def inspect_interruption(runtime: TransactionalRuntime) -> Interruption:
    """Replay all tool transactions, ignoring uncertainty already reviewed by the user."""
    assert runtime.run_event_store is not None
    reviewed = 0
    suspension_reviewed = False
    verification = None
    run_events = runtime.run_event_store.events_for_run(runtime.run_id)
    for record in run_events:
        if not isinstance(record.event, RunSuspended):
            suspension_reviewed = False
        if isinstance(record.event, RunVerificationStarted):
            verification = f"{record.sequence:032x}"
        elif isinstance(record.event, RunSuspended):
            if record.event.reviewed_through is not None:
                reviewed = record.event.reviewed_through
                suspension_reviewed = True
                verification = None
        elif isinstance(record.event, (RunVerificationBlocked, RunVerificationFailed, RunVerified)):
            verification = None

    transactions: dict[str, list[ToolEvent]] = {}
    sequence = 0
    for stored in runtime.event_store.events_for_run(runtime.run_id):
        sequence = stored.sequence
        if sequence > reviewed:
            transactions.setdefault(stored.event.transaction_id, []).append(stored.event)
    calls: list[_RecordedCall] = []
    recent: list[_RecordedCall] = []
    for events in transactions.values():
        state = replay_transaction(events).state
        proposed = events[0]
        assert isinstance(proposed, ToolProposed)
        uncertain = any(
            (isinstance(e, ToolExecutionFailed) and e.error_type == "ToolExecutionUncertainError")
            or (isinstance(e, ToolFailed) and e.reason == "tool outcome is uncertain")
            for e in events
        )
        record = _RecordedCall(
            proposed,
            state,
            next((e.checkpoint_id for e in events if isinstance(e, ToolCheckpointed)), None),
            next(
                (e.local_write_target for e in events if isinstance(e, ToolExecutionStarted)), None
            ),
            uncertain,
            next((e.is_error for e in events if isinstance(e, ToolResultReceived)), None),
        )
        recent.append(record)
        if uncertain or state in {
            TransactionState.EXECUTING,
            TransactionState.EXECUTION_FAILED,
            TransactionState.ROLLING_BACK,
        }:
            calls.append(record)
    return Interruption(
        calls, recent, sequence, verification, suspension_reviewed and reviewed == sequence
    )


def suspend_for_review(runtime: TransactionalRuntime, reason: str) -> str:
    """Keep the CLI and journal open. Never put tool arguments in a model instruction."""
    assert (
        runtime.controller
        and runtime.run_event_store
        and runtime.restart
        and runtime.workspace_state
    )
    if runtime.controller.state is not RunState.SUSPENDED:
        runtime.run_event_store.append(RunSuspended(run_id=runtime.run_id, reason=reason))
    runtime.restart.awaiting_review = True
    runtime.budget.pause_for_user_input()
    inspection = inspect_interruption(runtime)
    details = "\n".join(c.describe() for c in inspection.calls)
    checkpoints = runtime.workspace_state.checkpoint_labels
    preview = (
        "Inspect /tx-checkpoints and /tx-diff <id>. "
        if checkpoints
        else "No tool checkpoint available. "
    )
    rewind = "/tx-rewind <id>, " if checkpoints else ""
    return (
        f"Task suspended: {reason}\n{details}\nRetained workspace: {runtime.workspace}\n"
        f"{preview}Confirm that old processes "
        "have stopped and check external effects before continuing. A rewind only affects local files.\n"
        f"Use /tx-resume [instruction], {rewind}"
        "or send a new instruction to discard the interrupted task."
    )


async def acknowledge_review(runtime: TransactionalRuntime, action: str) -> Interruption:
    """Ask once per unresolved suspension, before changing any candidate files."""
    journal = runtime.restart
    assert journal and journal.pending
    assert runtime.controller and runtime.workspace_state and runtime.run_event_store
    if not journal.awaiting_review or runtime.controller.state is not RunState.SUSPENDED:
        raise RuntimeError("An interrupted task is awaiting reconciliation")
    inspection = inspect_interruption(runtime)
    if inspection.reviewed:
        return inspection
    workspace = runtime.workspace_state

    def check_processes() -> None:
        if ShellProcessState.ALIVE in inspection.processes(workspace):
            raise ReviewBlockedError(
                "An interrupted process is still running. Stop it before continuing."
            )

    check_processes()
    if not journal.confirm_review or not await journal.confirm_review(action):
        raise ReviewBlockedError("Action cancelled. The interrupted task remains suspended.")
    check_processes()
    runtime.run_event_store.append(
        RunSuspended(
            run_id=runtime.run_id,
            reason="User confirmed stopped processes and reviewed effects",
            reviewed_through=inspection.sequence,
        )
    )
    return inspection


def _recover_shell(
    runtime: TransactionalRuntime, call: _RecordedCall
) -> tuple[str, ToolProposed | None]:
    workspace = runtime.workspace_state
    runs = runtime.run_event_store
    assert workspace and runs
    tool = call.proposed
    retry = (
        tool.tool_name in SHELL_COMMAND_TOOL_NAMES
        and tool.effect is ToolEffect.READ
        and not tool.tool_call_id.startswith("restart-read-")
        and retryable_read(tool.arguments)
    )
    if not retry and not (
        tool.effect is ToolEffect.WORKSPACE_WRITE
        and tool.tool_name in SHELL_COMMAND_TOOL_NAMES
        and call.target
        and workspace.checkpoint_enabled
        and call.checkpoint in workspace.checkpoint_labels
        and local_write_target(tool.arguments, workspace.path) == call.target
    ):
        raise ValueError("Unknown outcome of Shell command. Review its effects before continuing.")
    if not runtime.budget.check_wall_time().allowed or not runtime.budget.start_recovery().allowed:
        raise ValueError("Insufficient recovery budget")
    events = runtime.event_store
    identity = call.record_interruption(runtime)
    if retry:
        events.append(
            ToolFailed(**identity, reason="Interrupted read; retry as a new governed call")
        )
        return "A fresh read was requested after interruption.", tool
    assert call.checkpoint and call.target and workspace.checkpoint_manager
    checkpoint = workspace.require_checkpoint(call.checkpoint)
    # Preserve a manual edit to the same file even if it is indistinguishable from a partial write.
    backup = workspace.save_checkpoint("restart rollback")
    workspace.release_checkpoint(backup)
    events.append(ToolRollbackStarted(**identity, reason="Interrupted local Shell write"))
    runs.append(
        RunRecoveryStarted(
            run_id=runtime.run_id,
            failure_signature="interrupted_local_write",
            checkpoint_id=call.checkpoint,
        )
    )
    version = workspace.checkpoint_manager.restore_interrupted_file(checkpoint, call.target)
    events.append(ToolRolledBack(**identity, checkpoint_id=call.checkpoint))
    runs.append(RunRecovered(run_id=runtime.run_id, workspace_version=version))
    events.append(ToolFailed(**identity, reason="Interrupted local Shell write rolled back"))
    return (
        f"Restored {call.target} to checkpoint {call.checkpoint}. Pre-restore backup: {backup}. Replan the interrupted write.",
        None,
    )


def reconcile_restart(
    runtime: TransactionalRuntime, inspection: Interruption
) -> tuple[str, ToolProposed | None]:
    """Determine the safe next step. Ambiguity always goes to the operator."""
    controller = runtime.controller
    workspace = runtime.workspace_state
    assert controller and workspace and runtime.run_event_store
    state = controller.state
    last = runtime.run_event_store.events_for_run(runtime.run_id)[-1].event
    if isinstance(last, RunSuspended):
        raise ValueError(last.reason)
    if isinstance(last, RunRecoveryStarted) and workspace.checkpoint_manager is not None:
        target = workspace.checkpoints.get(last.checkpoint_id)
        matches = (
            target is not None
            and workspace.checkpoint_manager.current_version() == target.workspace_version
        )
        raise ValueError(
            f"Interrupted rollback: candidate files {'match' if matches else 'do not match'} "
            f"checkpoint {last.checkpoint_id}. Review the candidate and Git index"
        )
    if state in {RunState.AGENT_COMPLETED, RunState.VERIFIED, RunState.APPLYING} and (
        workspace.snapshot is not None and workspace.snapshot_manager is not None
    ):
        matches = (
            workspace.snapshot_manager.source_version(workspace.snapshot) == workspace.version()
        )
        raise ValueError(
            f"Delivery was not confirmed. Source files {'match' if matches else 'differ from'} "
            "the candidate; review before applying anything"
        )
    if state not in {RunState.ACTIVE, RunState.VERIFICATION_FAILED}:
        raise ValueError(f"Run stopped in {state.value}; inspect the workspace before continuing")
    controller.require_stopped_tools()
    calls = inspection.calls
    if any(
        c.uncertain
        or c.state is TransactionState.ROLLING_BACK
        or c.proposed.effect is ToolEffect.EXTERNAL_UNKNOWN
        for c in calls
    ):
        raise ValueError("Unconfirmed tool outcome. Check local and remote effects.")
    states = inspection.processes(workspace)
    if states:
        if len(calls) != 1 or states != [ShellProcessState.STOPPED]:
            raise ValueError("Shell termination has not been confirmed.")
        return _recover_shell(runtime, calls[0])
    for call in calls:
        runtime.event_store.append(
            ToolFailed(
                **call.record_interruption(runtime),
                reason="Interrupted local tool; inspect retained files",
            )
        )
    return "", None
