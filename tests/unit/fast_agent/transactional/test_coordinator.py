from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

import pytest
from mcp.types import CallToolResult, TextContent

from fast_agent.tools.execution_permissions import network_access_approved
from fast_agent.transactional.budget import RunBudgetLimits, RunBudgetTracker
from fast_agent.transactional.context.reducers import (
    CodingToolResultReducer,
    ReducerLimits,
    ToolResultReducer,
)
from fast_agent.transactional.coordinator import (
    TransactionCoordinator,
    classify_tool_effect,
    serialize_tool_result,
)
from fast_agent.transactional.events import (
    ToolCheckpointed,
    ToolCheckpointFailed,
    ToolEventKind,
    ToolProposed,
    ToolResultStored,
)
from fast_agent.transactional.execution import (
    ToolExecutionAbortedError,
    ToolExecutionOutcome,
    ToolExecutionRequest,
    ToolExecutionUncertainError,
)
from fast_agent.transactional.models import (
    RunId,
    ToolCallId,
    ToolEffect,
    TransactionId,
    TransactionState,
)
from fast_agent.transactional.recovery.controller import RecoveryController
from fast_agent.transactional.run_events import RunEventKind, RunStarted
from fast_agent.transactional.storage.artifact_store import ArtifactId, FileArtifactStore
from fast_agent.transactional.storage.event_store import SQLiteEventStore
from fast_agent.transactional.storage.run_event_store import SQLiteRunEventStore

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from fast_agent.transactional.coordinator import ToolDenialResolver
    from fast_agent.transactional.events import ToolEvent
    from fast_agent.transactional.governance import ToolGovernanceGate
    from fast_agent.transactional.recovery.classifier import ToolEffectClassifier


RUN_ID = RunId("run-1")
TOOL_CALL_ID = ToolCallId("call-1")
TRANSACTION_ID = TransactionId("transaction-1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,needs_checkpoint", [("cat notes.txt", False), ("cat notes.txt > out", True)]
)
async def test_shell_read_optimization_controls_checkpoint_creation(
    tmp_path: Path, command: str, needs_checkpoint: bool
) -> None:
    checkpoints: list[str] = []

    def checkpoint(request: ToolExecutionRequest) -> str:
        checkpoints.append(request.tool_name)
        return "cp-1"

    coordinator, events, _ = _coordinator(tmp_path, checkpoint_creator=checkpoint)
    call = ToolExecutionRequest(
        run_id=RUN_ID,
        tool_call_id=TOOL_CALL_ID,
        tool_name="execute",
        arguments={"command": command},
    )

    async def execute() -> ToolExecutionOutcome:
        return ToolExecutionOutcome(result=_result("contents"))

    try:
        await coordinator.coordinate(call, execute)
        assert bool(checkpoints) is needs_checkpoint
        assert (
            any(isinstance(event, ToolCheckpointed) for event in _events(events))
            is needs_checkpoint
        )
    finally:
        events.close()


def _request(tool_name: str = "write_text_file") -> ToolExecutionRequest:
    return ToolExecutionRequest(
        run_id=RUN_ID,
        tool_call_id=TOOL_CALL_ID,
        tool_name=tool_name,
        arguments={"path": "notes.txt", "content": "hello"},
    )


def _result(text: str, *, is_error: bool = False) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structured_content={"text": text},
        is_error=is_error,
    )


def _coordinator(
    tmp_path: Path,
    *,
    denial_reason: ToolDenialResolver | None = None,
    result_reducer: ToolResultReducer | None = None,
    run_budget: RunBudgetTracker | None = None,
    checkpoint_creator: Callable[[ToolExecutionRequest], str] | None = None,
    effect_classifier: ToolEffectClassifier | None = None,
    recovery_controller: RecoveryController | None = None,
    checkpoint_restorer: Callable[[str], str] | None = None,
    checkpoint_releaser: Callable[[str], None] | None = None,
    run_event_store: SQLiteRunEventStore | None = None,
    governance_gate: ToolGovernanceGate | None = None,
    transaction_id_factory: Callable[[], TransactionId] = lambda: TRANSACTION_ID,
) -> tuple[TransactionCoordinator, SQLiteEventStore, FileArtifactStore]:
    event_store = SQLiteEventStore(tmp_path / "events.sqlite3")
    artifact_store = FileArtifactStore(tmp_path / "artifacts")
    coordinator = TransactionCoordinator(
        event_store,
        artifact_store,
        denial_reason=denial_reason,
        checkpoint_creator=checkpoint_creator,
        checkpoint_restorer=checkpoint_restorer,
        checkpoint_releaser=checkpoint_releaser,
        result_reducer=result_reducer,
        run_budget=run_budget,
        effect_classifier=effect_classifier,
        recovery_controller=recovery_controller,
        run_event_store=run_event_store,
        governance_gate=governance_gate,
        transaction_id_factory=transaction_id_factory,
    )
    return coordinator, event_store, artifact_store


@pytest.mark.asyncio
async def test_approved_network_capability_is_scoped_to_one_execution(tmp_path: Path) -> None:
    from fast_agent.transactional.governance import GovernanceDecision

    class Gate:
        async def evaluate(
            self, request: ToolExecutionRequest, effect: ToolEffect, /
        ) -> GovernanceDecision:
            del request, effect
            return GovernanceDecision.allow(network_access=True)

    coordinator, event_store, _ = _coordinator(tmp_path, governance_gate=Gate())

    async def call_next() -> ToolExecutionOutcome:
        assert network_access_approved() is True
        return ToolExecutionOutcome(result=_result("done"))

    try:
        assert network_access_approved() is False
        await coordinator.coordinate(_request(), call_next)
        assert network_access_approved() is False
    finally:
        event_store.close()


def _events(event_store: SQLiteEventStore) -> list[ToolEvent]:
    return [item.event for item in event_store.events_for_transaction(TRANSACTION_ID)]


@pytest.mark.asyncio
async def test_success_persists_intent_result_and_commit_in_order(tmp_path: Path) -> None:
    coordinator, event_store, artifact_store = _coordinator(tmp_path)
    expected_result = _result("written")
    executions = 0

    async def call_next() -> ToolExecutionOutcome:
        nonlocal executions
        executions += 1
        # Intent and the execution boundary must be durable before the side effect starts.
        assert [event.kind for event in _events(event_store)] == [
            ToolEventKind.PROPOSED,
            ToolEventKind.EXECUTION_STARTED,
        ]
        return ToolExecutionOutcome(result=expected_result)

    outcome = await coordinator.coordinate(_request(), call_next)
    events = _events(event_store)

    assert executions == 1
    assert outcome.result is expected_result
    assert [event.kind for event in events] == [
        ToolEventKind.PROPOSED,
        ToolEventKind.EXECUTION_STARTED,
        ToolEventKind.RESULT_STORED,
        ToolEventKind.COMMITTED,
    ]
    proposed = events[0]
    assert isinstance(proposed, ToolProposed)
    assert proposed.effect is ToolEffect.WORKSPACE_WRITE
    stored = events[2]
    assert isinstance(stored, ToolResultStored)
    assert artifact_store.read(ArtifactId(stored.artifact_id)) == serialize_tool_result(
        expected_result
    )
    assert event_store.replay(TRANSACTION_ID).state is TransactionState.COMMITTED
    event_store.close()


@pytest.mark.asyncio
async def test_error_result_is_stored_before_transaction_fails(tmp_path: Path) -> None:
    coordinator, event_store, artifact_store = _coordinator(tmp_path)
    expected_result = _result("missing file", is_error=True)

    async def call_next() -> ToolExecutionOutcome:
        return ToolExecutionOutcome(result=expected_result)

    outcome = await coordinator.coordinate(_request("execute"), call_next)
    events = _events(event_store)

    assert outcome.result is expected_result
    assert [event.kind for event in events] == [
        ToolEventKind.PROPOSED,
        ToolEventKind.EXECUTION_STARTED,
        ToolEventKind.RESULT_STORED,
        ToolEventKind.FAILED,
    ]
    stored = events[2]
    assert isinstance(stored, ToolResultStored)
    assert stored.is_error is True
    assert artifact_store.read(ArtifactId(stored.artifact_id)) == serialize_tool_result(
        expected_result
    )
    assert event_store.replay(TRANSACTION_ID).state is TransactionState.FAILED
    event_store.close()


@pytest.mark.asyncio
async def test_denial_returns_synthetic_result_without_execution(tmp_path: Path) -> None:
    coordinator, event_store, _ = _coordinator(
        tmp_path,
        denial_reason=lambda request: "write access disabled",
    )
    executed = False

    async def call_next() -> ToolExecutionOutcome:
        nonlocal executed
        executed = True
        return ToolExecutionOutcome(result=_result("unexpected"))

    outcome = await coordinator.coordinate(_request(), call_next)

    assert executed is False
    assert outcome.result.is_error is True
    assert outcome.result.structured_content == {
        "status": "denied",
        "reason": "write access disabled",
    }
    assert [event.kind for event in _events(event_store)] == [
        ToolEventKind.PROPOSED,
        ToolEventKind.DENIED,
        ToolEventKind.FAILED,
    ]
    event_store.close()


@pytest.mark.asyncio
async def test_exception_becomes_explicit_failed_tool_result(tmp_path: Path) -> None:
    coordinator, event_store, _ = _coordinator(tmp_path)

    async def call_next() -> ToolExecutionOutcome:
        raise OSError("disk unavailable")

    outcome = await coordinator.coordinate(_request(), call_next)

    assert outcome.result.is_error is True
    assert outcome.result.structured_content == {
        "status": "failed",
        "error_type": "OSError",
        "message": "disk unavailable",
    }
    assert [event.kind for event in _events(event_store)] == [
        ToolEventKind.PROPOSED,
        ToolEventKind.EXECUTION_STARTED,
        ToolEventKind.EXECUTION_FAILED,
        ToolEventKind.FAILED,
    ]
    event_store.close()


@pytest.mark.asyncio
async def test_uncertain_tool_outcome_fails_run_without_restore(tmp_path: Path) -> None:
    restored: list[str] = []
    run_events = SQLiteRunEventStore(tmp_path / "events.sqlite3")
    run_events.append(RunStarted(run_id=RUN_ID, profile="full"))
    coordinator, event_store, _ = _coordinator(
        tmp_path,
        checkpoint_creator=lambda request: f"checkpoint-{request.tool_call_id}",
        checkpoint_restorer=lambda checkpoint_id: restored.append(checkpoint_id) or "version-1",
        recovery_controller=RecoveryController(repeated_failure_threshold=2),
        run_event_store=run_events,
    )

    async def call_next() -> ToolExecutionOutcome:
        raise ToolExecutionUncertainError("shell process termination could not be confirmed")

    with pytest.raises(ToolExecutionUncertainError):
        await coordinator.coordinate(_request("bash"), call_next)

    assert restored == []
    assert [event.kind for event in _events(event_store)] == [
        ToolEventKind.PROPOSED,
        ToolEventKind.VALIDATED,
        ToolEventKind.AUTHORIZED,
        ToolEventKind.CHECKPOINTED,
        ToolEventKind.EXECUTION_STARTED,
        ToolEventKind.EXECUTION_FAILED,
        ToolEventKind.FAILED,
    ]
    assert [item.event.kind for item in run_events.events_for_run(RUN_ID)] == [
        RunEventKind.STARTED,
        RunEventKind.FAILED,
    ]
    run_events.close()
    event_store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["budget_exhausted", "workspace_divergence"])
async def test_recovery_abort_is_terminal_and_preserves_error_evidence(
    tmp_path: Path, status: str
) -> None:
    run_events = SQLiteRunEventStore(tmp_path / "events.sqlite3")
    run_events.append(RunStarted(run_id=RUN_ID, profile="full"))
    coordinator, event_store, artifacts = _coordinator(
        tmp_path,
        recovery_controller=RecoveryController(
            run_budget=RunBudgetTracker(RunBudgetLimits(max_recovery_attempts=0))
        ),
        run_event_store=run_events,
    )

    async def call_next() -> ToolExecutionOutcome:
        return ToolExecutionOutcome(
            result=CallToolResult(
                content=[TextContent(type="text", text="failure evidence")],
                structured_content={"status": status},
                is_error=True,
            )
        )

    try:
        with pytest.raises(ToolExecutionAbortedError):
            await coordinator.coordinate(_request("read_text_file"), call_next)
        events = _events(event_store)
        assert events[-1].kind is ToolEventKind.FAILED
        stored = next(event for event in events if isinstance(event, ToolResultStored))
        assert b"failure evidence" in artifacts.read(ArtifactId(stored.artifact_id))
        assert list(run_events.events_for_run(RUN_ID))[-1].event.kind is RunEventKind.FAILED
    finally:
        run_events.close()
        event_store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["read_text_file", "poll_process"])
async def test_read_failures_return_original_error_without_handoff_or_recovery(
    tmp_path: Path,
    tool_name: str,
) -> None:
    budget = RunBudgetTracker(RunBudgetLimits(max_tool_calls=2, max_recovery_attempts=0))
    ids = iter((TransactionId("read-1"), TransactionId("read-2"), TransactionId("read-3")))
    coordinator, events, _ = _coordinator(
        tmp_path,
        run_budget=budget,
        recovery_controller=RecoveryController(run_budget=budget),
        transaction_id_factory=lambda: next(ids),
    )
    error = _result("unable to read file", is_error=True)
    calls = 0

    async def execute() -> ToolExecutionOutcome:
        nonlocal calls
        calls += 1
        return ToolExecutionOutcome(result=error)

    try:
        for _ in range(2):
            outcome = await coordinator.coordinate(_request(tool_name), execute)
            assert outcome.result == error
        assert budget.snapshot.recovery_attempts == 0
        assert budget.snapshot.tool_calls == 2
        outcome = await coordinator.coordinate(_request(tool_name), execute)
        assert outcome.result.is_error
        assert calls == 2
        assert not any(isinstance(event, ToolCheckpointed) for event in _events(events))
    finally:
        events.close()


def test_effect_classifier_uses_explicit_first_phase_rules() -> None:
    assert classify_tool_effect("read_text_file") is ToolEffect.READ
    assert classify_tool_effect("write_text_file") is ToolEffect.WORKSPACE_WRITE
    assert classify_tool_effect("edit_file") is ToolEffect.WORKSPACE_WRITE
    assert classify_tool_effect("apply_patch") is ToolEffect.WORKSPACE_WRITE
    assert classify_tool_effect("execute") is ToolEffect.WORKSPACE_WRITE
    assert classify_tool_effect("process") is ToolEffect.WORKSPACE_WRITE
    assert classify_tool_effect("remote_tool") is ToolEffect.EXTERNAL_UNKNOWN


@pytest.mark.asyncio
async def test_write_executes_only_after_checkpoint_event_is_persisted(tmp_path: Path) -> None:
    coordinator, event_store, _ = _coordinator(
        tmp_path,
        checkpoint_creator=lambda request: "checkpoint-1",
    )
    executions = 0

    async def call_next() -> ToolExecutionOutcome:
        nonlocal executions
        executions += 1
        assert [event.kind for event in _events(event_store)] == [
            ToolEventKind.PROPOSED,
            ToolEventKind.VALIDATED,
            ToolEventKind.AUTHORIZED,
            ToolEventKind.CHECKPOINTED,
            ToolEventKind.EXECUTION_STARTED,
        ]
        return ToolExecutionOutcome(result=_result("written"))

    await coordinator.coordinate(_request(), call_next)

    assert executions == 1
    checkpointed = _events(event_store)[3]
    assert isinstance(checkpointed, ToolCheckpointed)
    assert checkpointed.checkpoint_id == "checkpoint-1"
    event_store.close()


@pytest.mark.asyncio
async def test_checkpoint_creation_failure_is_fail_closed(tmp_path: Path) -> None:
    def fail_checkpoint(request: ToolExecutionRequest) -> str:
        raise OSError("snapshot disk unavailable")

    coordinator, event_store, _ = _coordinator(
        tmp_path,
        checkpoint_creator=fail_checkpoint,
    )
    executions = 0

    async def call_next() -> ToolExecutionOutcome:
        nonlocal executions
        executions += 1
        return ToolExecutionOutcome(result=_result("unexpected"))

    outcome = await coordinator.coordinate(_request(), call_next)

    assert executions == 0
    assert outcome.result.structured_content == {
        "status": "checkpoint_failed",
        "error_type": "OSError",
        "message": "snapshot disk unavailable",
    }
    assert [event.kind for event in _events(event_store)] == [
        ToolEventKind.PROPOSED,
        ToolEventKind.VALIDATED,
        ToolEventKind.AUTHORIZED,
        ToolEventKind.CHECKPOINT_FAILED,
        ToolEventKind.FAILED,
    ]
    failed = _events(event_store)[3]
    assert isinstance(failed, ToolCheckpointFailed)
    event_store.close()


@pytest.mark.asyncio
async def test_checkpoint_event_persistence_failure_is_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator, event_store, _ = _coordinator(
        tmp_path,
        checkpoint_creator=lambda request: "checkpoint-1",
    )
    real_append = event_store.append

    def fail_checkpoint_event(event: ToolEvent) -> object:
        if isinstance(event, ToolCheckpointed):
            raise OSError("event store unavailable")
        return real_append(event)

    monkeypatch.setattr(event_store, "append", fail_checkpoint_event)
    executions = 0

    async def call_next() -> ToolExecutionOutcome:
        nonlocal executions
        executions += 1
        return ToolExecutionOutcome(result=_result("unexpected"))

    outcome = await coordinator.coordinate(_request(), call_next)

    assert executions == 0
    assert outcome.result.structured_content == {
        "status": "checkpoint_failed",
        "error_type": "OSError",
        "message": "event store unavailable",
    }
    assert [event.kind for event in _events(event_store)] == [
        ToolEventKind.PROPOSED,
        ToolEventKind.VALIDATED,
        ToolEventKind.AUTHORIZED,
        ToolEventKind.CHECKPOINT_FAILED,
        ToolEventKind.FAILED,
    ]
    event_store.close()


@pytest.mark.asyncio
async def test_unknown_effect_is_denied_without_execution(tmp_path: Path) -> None:
    coordinator, event_store, _ = _coordinator(tmp_path)
    executions = 0

    async def call_next() -> ToolExecutionOutcome:
        nonlocal executions
        executions += 1
        return ToolExecutionOutcome(result=_result("unexpected"))

    outcome = await coordinator.coordinate(_request("unknown_local_tool"), call_next)

    assert executions == 0
    assert outcome.result.structured_content == {
        "status": "denied",
        "reason": "tool effect is unknown: unknown_local_tool",
    }
    event_store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["raises", "invalid"])
async def test_effect_classifier_failure_is_denied_fail_closed(
    tmp_path: Path,
    mode: str,
) -> None:
    def raises(request: ToolExecutionRequest) -> ToolEffect:
        del request
        raise RuntimeError("classifier unavailable")

    def invalid(request: ToolExecutionRequest) -> str:
        del request
        return "read"

    classifier = raises if mode == "raises" else cast("ToolEffectClassifier", invalid)
    coordinator, event_store, _ = _coordinator(tmp_path, effect_classifier=classifier)
    executions = 0

    async def call_next() -> ToolExecutionOutcome:
        nonlocal executions
        executions += 1
        return ToolExecutionOutcome(result=_result("unexpected"))

    outcome = await coordinator.coordinate(_request("remote_tool"), call_next)

    assert executions == 0
    assert outcome.result.structured_content == {
        "status": "denied",
        "reason": "tool effect is unknown: remote_tool",
    }
    proposed = _events(event_store)[0]
    assert isinstance(proposed, ToolProposed)
    assert proposed.effect is ToolEffect.EXTERNAL_UNKNOWN
    event_store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("changing_traceback", [False, True])
async def test_repeated_write_failure_rolls_back_and_returns_handoff(
    tmp_path: Path, changing_traceback: bool
) -> None:
    transaction_ids = iter((TransactionId("transaction-1"), TransactionId("transaction-2")))
    restored: list[str] = []
    released: list[str] = []
    run_events = SQLiteRunEventStore(tmp_path / "events.sqlite3")
    run_events.append(RunStarted(run_id=RUN_ID, profile="full"))
    coordinator, event_store, _ = _coordinator(
        tmp_path,
        checkpoint_creator=lambda request: f"checkpoint-{request.tool_call_id}",
        checkpoint_restorer=lambda checkpoint_id: restored.append(checkpoint_id) or "version-1",
        checkpoint_releaser=released.append,
        recovery_controller=RecoveryController(),
        run_event_store=run_events,
        transaction_id_factory=lambda: next(transaction_ids),
    )

    line_numbers = iter((45, 91))

    async def call_next() -> ToolExecutionOutcome:
        message = "same assertion failed"
        if changing_traceback:
            message = f'  File "src/main.py", line {next(line_numbers)}, in run\n{message}'
        return ToolExecutionOutcome(result=_result(message, is_error=True))

    await coordinator.coordinate(_request(), call_next)
    second_request = ToolExecutionRequest(
        run_id=RUN_ID,
        tool_call_id=ToolCallId("call-2"),
        tool_name="write_text_file",
        arguments={"path": "notes.txt", "content": "second attempt"},
    )
    outcome = await coordinator.coordinate(second_request, call_next)

    assert restored == ["checkpoint-call-1"]
    assert released == ["checkpoint-call-2", "checkpoint-call-1"]
    assert outcome.result.structured_content is not None
    assert outcome.result.structured_content["status"] == "recovery_handoff"
    assert [
        item.event.kind
        for item in event_store.events_for_transaction(TransactionId("transaction-2"))
    ] == [
        ToolEventKind.PROPOSED,
        ToolEventKind.VALIDATED,
        ToolEventKind.AUTHORIZED,
        ToolEventKind.CHECKPOINTED,
        ToolEventKind.EXECUTION_STARTED,
        ToolEventKind.RESULT_STORED,
        ToolEventKind.ROLLBACK_STARTED,
        ToolEventKind.ROLLED_BACK,
        ToolEventKind.FAILED,
    ]
    assert [item.event.kind for item in run_events.events_for_run(RUN_ID)] == [
        RunEventKind.STARTED,
        RunEventKind.RECOVERY_STARTED,
        RunEventKind.RECOVERED,
    ]
    run_events.close()
    event_store.close()


@pytest.mark.asyncio
async def test_successful_write_releases_current_and_retained_failure_checkpoints(
    tmp_path: Path,
) -> None:
    transaction_ids = iter(TransactionId(f"transaction-{index}") for index in range(2))
    released: list[str] = []
    coordinator, events, _ = _coordinator(
        tmp_path,
        checkpoint_creator=lambda request: f"checkpoint-{request.tool_call_id}",
        checkpoint_releaser=released.append,
        recovery_controller=RecoveryController(),
        transaction_id_factory=lambda: next(transaction_ids),
    )

    async def fail() -> ToolExecutionOutcome:
        return ToolExecutionOutcome(result=_result("same assertion failed", is_error=True))

    async def succeed() -> ToolExecutionOutcome:
        return ToolExecutionOutcome(result=_result("done"))

    try:
        await coordinator.coordinate(_request(), fail)
        assert released == []
        await coordinator.coordinate(
            ToolExecutionRequest(
                run_id=RUN_ID,
                tool_call_id=ToolCallId("call-2"),
                tool_name="write_text_file",
                arguments={"path": "notes.txt", "content": "fixed"},
            ),
            succeed,
        )
        assert released == ["checkpoint-call-2", "checkpoint-call-1"]
    finally:
        events.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("successful_tool", ["write_text_file", "read_text_file"])
async def test_successful_write_ends_failure_episode_but_read_preserves_it(
    tmp_path: Path, successful_tool: str
) -> None:
    transaction_ids = iter(TransactionId(f"transaction-{i}") for i in range(4))
    restored: list[str] = []
    coordinator, events, _ = _coordinator(
        tmp_path,
        checkpoint_creator=lambda request: f"checkpoint-{request.tool_call_id}",
        checkpoint_restorer=lambda checkpoint_id: restored.append(checkpoint_id) or "restored",
        recovery_controller=RecoveryController(),
        transaction_id_factory=lambda: next(transaction_ids),
    )

    async def fail() -> ToolExecutionOutcome:
        return ToolExecutionOutcome(result=_result("same assertion failed", is_error=True))

    async def succeed() -> ToolExecutionOutcome:
        return ToolExecutionOutcome(result=_result("done"))

    try:
        await coordinator.coordinate(_request(), fail)
        await coordinator.coordinate(_request(successful_tool), succeed)
        later = ToolExecutionRequest(
            run_id=RUN_ID,
            tool_call_id=ToolCallId("later"),
            tool_name="write_text_file",
            arguments={"path": "notes.txt", "content": "retry"},
        )
        outcome = await coordinator.coordinate(later, fail)
        if successful_tool == "read_text_file":
            assert restored == ["checkpoint-call-1"]
            assert outcome.result.structured_content is not None
            assert outcome.result.structured_content["status"] == "recovery_handoff"
        else:
            assert restored == []
            assert outcome.result.structured_content == {"text": "same assertion failed"}
            await coordinator.coordinate(later, fail)
            assert restored == ["checkpoint-later"]
        assert events.events_for_transaction(TransactionId("transaction-0"))
    finally:
        events.close()


@pytest.mark.asyncio
async def test_successful_rollback_starts_new_episode_without_resetting_budget(
    tmp_path: Path,
) -> None:
    transaction_ids = iter(TransactionId(f"transaction-{i}") for i in range(6))
    restored: list[str] = []
    budget = RunBudgetTracker(RunBudgetLimits(max_recovery_attempts=2))
    coordinator, events, _ = _coordinator(
        tmp_path,
        checkpoint_creator=lambda request: f"checkpoint-{request.tool_call_id}",
        checkpoint_restorer=lambda checkpoint_id: restored.append(checkpoint_id) or "restored",
        recovery_controller=RecoveryController(run_budget=budget),
        transaction_id_factory=lambda: next(transaction_ids),
    )

    async def fail() -> ToolExecutionOutcome:
        return ToolExecutionOutcome(result=_result("same assertion failed", is_error=True))

    try:
        for i in range(5):
            request = ToolExecutionRequest(
                run_id=RUN_ID,
                tool_call_id=ToolCallId(f"attempt-{i}"),
                tool_name="write_text_file",
                arguments={"path": "notes.txt", "content": "retry"},
            )
            outcome = await coordinator.coordinate(request, fail)
            if i % 2 == 0:
                assert outcome.result.structured_content == {"text": "same assertion failed"}
            assert len(restored) == (i + 1) // 2
        assert restored == ["checkpoint-attempt-0", "checkpoint-attempt-2"]
        assert budget.snapshot.recovery_attempts == 2
        with pytest.raises(ToolExecutionAbortedError, match="recovery attempts"):
            await coordinator.coordinate(request, fail)
        assert len(restored) == 2
    finally:
        events.close()


@pytest.mark.asyncio
async def test_restore_mismatch_stops_with_workspace_divergence(tmp_path: Path) -> None:
    transaction_ids = iter((TransactionId("transaction-1"), TransactionId("transaction-2")))

    def fail_restore(checkpoint_id: str) -> str:
        del checkpoint_id
        raise RuntimeError("hash mismatch")

    coordinator, event_store, _ = _coordinator(
        tmp_path,
        checkpoint_creator=lambda request: f"checkpoint-{request.tool_call_id}",
        checkpoint_restorer=fail_restore,
        recovery_controller=RecoveryController(),
        transaction_id_factory=lambda: next(transaction_ids),
    )

    async def call_next() -> ToolExecutionOutcome:
        return ToolExecutionOutcome(result=_result("same assertion failed", is_error=True))

    await coordinator.coordinate(_request(), call_next)
    with pytest.raises(ToolExecutionAbortedError, match="workspace divergence: hash mismatch"):
        await coordinator.coordinate(
            ToolExecutionRequest(
                run_id=RUN_ID,
                tool_call_id=ToolCallId("call-2"),
                tool_name="write_text_file",
                arguments={},
            ),
            call_next,
        )
    assert [
        item.event.kind
        for item in event_store.events_for_transaction(TransactionId("transaction-2"))
    ][-2:] == [ToolEventKind.ROLLBACK_STARTED, ToolEventKind.FAILED]
    event_store.close()


def test_raw_result_serialization_preserves_standard_mcp_fields() -> None:
    payload = json.loads(serialize_tool_result(_result("完成")))

    assert payload == {
        "content": [{"type": "text", "text": "完成"}],
        "structuredContent": {"text": "完成"},
        "isError": False,
        "resultType": "complete",
    }


@pytest.mark.asyncio
async def test_reducer_returns_bounded_result_after_raw_artifact_is_stored(tmp_path: Path) -> None:
    reducer = CodingToolResultReducer(ReducerLimits(max_result_bytes=512, max_items=4))
    coordinator, event_store, artifact_store = _coordinator(tmp_path, result_reducer=reducer)
    raw_text = "\n".join(f"log line {index}" for index in range(2_000))
    expected_result = _result(raw_text)

    async def call_next() -> ToolExecutionOutcome:
        return ToolExecutionOutcome(result=expected_result)

    outcome = await coordinator.coordinate(
        ToolExecutionRequest(
            run_id=RUN_ID,
            tool_call_id=TOOL_CALL_ID,
            tool_name="execute",
            arguments={"command": "python noisy_job.py"},
        ),
        call_next,
    )
    events = _events(event_store)
    stored = events[2]
    assert isinstance(stored, ToolResultStored)

    assert artifact_store.read(ArtifactId(stored.artifact_id)) == serialize_tool_result(
        expected_result
    )
    content = outcome.result.content[0]
    assert isinstance(content, TextContent)
    assert len(content.text.encode("utf-8")) <= 512
    assert raw_text not in content.text
    assert f"output_artifact: {stored.artifact_id}" in content.text
    event_store.close()


@pytest.mark.asyncio
async def test_reducer_preserves_short_exact_result_after_storing_artifact(tmp_path: Path) -> None:
    reducer = CodingToolResultReducer(ReducerLimits(max_result_bytes=512))
    coordinator, event_store, _ = _coordinator(tmp_path, result_reducer=reducer)
    expected_result = _result("source line one\nsource line two")

    async def call_next() -> ToolExecutionOutcome:
        return ToolExecutionOutcome(result=expected_result)

    outcome = await coordinator.coordinate(_request("read_text_file"), call_next)

    assert outcome.result is expected_result
    event_store.close()


@pytest.mark.asyncio
async def test_reducer_failure_returns_bounded_fallback_with_artifact_reference(
    tmp_path: Path,
) -> None:
    def failing_reducer(
        request: ToolExecutionRequest,
        result: CallToolResult,
        artifact_id: ArtifactId,
        /,
    ) -> CallToolResult:
        raise RuntimeError("reducer bug")

    coordinator, event_store, _ = _coordinator(tmp_path, result_reducer=failing_reducer)

    async def call_next() -> ToolExecutionOutcome:
        return ToolExecutionOutcome(result=_result("x" * 20_000))

    outcome = await coordinator.coordinate(_request("execute"), call_next)
    stored = _events(event_store)[2]
    assert isinstance(stored, ToolResultStored)
    content = outcome.result.content[0]
    assert isinstance(content, TextContent)
    assert len(content.text.encode("utf-8")) <= 8 * 1024
    assert f"output_artifact: {stored.artifact_id}" in content.text
    event_store.close()


@pytest.mark.asyncio
async def test_exhausted_tool_budget_returns_explicit_result_without_execution(
    tmp_path: Path,
) -> None:
    budget = RunBudgetTracker(RunBudgetLimits(max_tool_calls=0))
    coordinator, event_store, _ = _coordinator(tmp_path, run_budget=budget)
    executed = False

    async def call_next() -> ToolExecutionOutcome:
        nonlocal executed
        executed = True
        return ToolExecutionOutcome(result=_result("unexpected"))

    outcome = await coordinator.coordinate(_request(), call_next)

    assert executed is False
    assert outcome.result.is_error is True
    assert outcome.result.structured_content == {
        "status": "budget_exhausted",
        "dimensions": ["tool_calls"],
    }
    assert [event.kind for event in _events(event_store)] == [
        ToolEventKind.PROPOSED,
        ToolEventKind.DENIED,
        ToolEventKind.FAILED,
    ]
    event_store.close()


@pytest.mark.asyncio
async def test_coordinator_records_serialized_artifact_bytes_in_run_budget(tmp_path: Path) -> None:
    budget = RunBudgetTracker(RunBudgetLimits(max_artifact_output_bytes=10_000))
    coordinator, event_store, _ = _coordinator(tmp_path, run_budget=budget)
    expected_result = _result("stored output")

    async def call_next() -> ToolExecutionOutcome:
        return ToolExecutionOutcome(result=expected_result)

    await coordinator.coordinate(_request(), call_next)

    assert budget.snapshot.tool_calls == 1
    assert budget.snapshot.artifact_output_bytes == len(serialize_tool_result(expected_result))
    event_store.close()
