from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest

from fast_agent.tools.local_shell_executor import LocalShellExecutor
from fast_agent.transactional.budget import RunBudgetLimits, RunBudgetTracker
from fast_agent.transactional.models import RunId
from fast_agent.transactional.run_controller import (
    TransactionalCodingRun,
    TransactionalRunTerminatedError,
)
from fast_agent.transactional.run_events import RunStarted, RunState
from fast_agent.transactional.storage.artifact_store import FileArtifactStore
from fast_agent.transactional.storage.run_event_store import SQLiteRunEventStore
from fast_agent.transactional.verification import (
    CompletionVerificationError,
    CompletionVerifier,
    VerificationSpec,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_manual_rewind_failure_stays_suspended_and_is_auditable(tmp_path: Path) -> None:
    from fast_agent.transactional.run_events import RunSuspended

    run_id = RunId("manual-rewind")
    with SQLiteRunEventStore(tmp_path / "events.sqlite3") as events:
        events.append(RunStarted(run_id=run_id, profile="full"))
        controller = TransactionalCodingRun(run_id, events, RunBudgetTracker(RunBudgetLimits()))

        def fail_restore(checkpoint_id: str) -> str:
            assert controller.state is RunState.SUSPENDED
            raise OSError("missing CAS object")

        with pytest.raises(OSError, match="CAS"):
            controller.rewind("cp-1", fail_restore)
        assert controller.state is RunState.SUSPENDED
        event = events.events_for_run(run_id)[-1].event
        assert isinstance(event, RunSuspended) and "cp-1" in event.reason
        assert "completed" not in event.reason


@pytest.mark.asyncio
async def test_controller_reuses_run_and_stops_after_wall_time_budget(tmp_path: Path) -> None:
    now = 0.0

    def clock() -> float:
        return now

    run_id = RunId("run-1")
    budget = RunBudgetTracker(RunBudgetLimits(max_wall_time_seconds=5), clock=clock)
    with SQLiteRunEventStore(tmp_path / "events.sqlite3") as events:
        events.append(RunStarted(run_id=run_id, profile="full"))
        controller = TransactionalCodingRun(run_id, events, budget)

        async def call() -> str:
            return "done"

        assert await controller.call_agent_once(call) == "done"
        now = 5.0
        with pytest.raises(TransactionalRunTerminatedError, match="wall-time"):
            await controller.call_agent_once(call)

        assert controller.state is RunState.FAILED


@pytest.mark.asyncio
async def test_agent_exception_marks_run_failed(tmp_path: Path) -> None:
    run_id = RunId("run-1")
    budget = RunBudgetTracker(RunBudgetLimits())
    with SQLiteRunEventStore(tmp_path / "events.sqlite3") as events:
        events.append(RunStarted(run_id=run_id, profile="full"))
        controller = TransactionalCodingRun(run_id, events, budget)

        async def fail() -> str:
            raise RuntimeError("provider unavailable")

        with pytest.raises(RuntimeError, match="provider unavailable"):
            await controller.call_agent_once(fail)

        assert controller.state is RunState.FAILED


@pytest.mark.asyncio
async def test_controller_verifies_completion_and_allows_retry_after_failure(
    tmp_path: Path,
) -> None:
    run_id = RunId("run-1")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    budget = RunBudgetTracker(RunBudgetLimits())
    verifier = CompletionVerifier(
        LocalShellExecutor(logger=logging.getLogger(__name__), working_directory=workspace),
        FileArtifactStore(tmp_path / "artifacts"),
    )
    spec = VerificationSpec(command="test -f complete", timeout_seconds=5)
    checkpoint_ids = iter(("checkpoint-1", "checkpoint-2"))
    released: list[str] = []
    with SQLiteRunEventStore(tmp_path / "events.sqlite3") as events:
        events.append(RunStarted(run_id=run_id, profile="full"))
        controller = TransactionalCodingRun(
            run_id,
            events,
            budget,
            verifier=verifier,
            verification_spec=spec,
            workspace=workspace,
            workspace_version=lambda: "version-1",
            create_verification_checkpoint=lambda: next(checkpoint_ids),
            restore_verification_checkpoint=lambda checkpoint_id: checkpoint_id,
            release_verification_checkpoint=released.append,
        )

        async def call() -> str:
            return "done"

        with pytest.raises(CompletionVerificationError, match="exit_code: 1"):
            await controller.call_agent_once(call)
        assert controller.state is RunState.VERIFICATION_FAILED
        assert released == ["checkpoint-1"]

        workspace.joinpath("complete").touch()
        assert await controller.call_agent_once(call) == "done"
        assert controller.state is RunState.VERIFIED
        assert released == ["checkpoint-1", "checkpoint-2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("revert_changes", [False, True])
async def test_controller_returns_verifier_evidence_to_agent_before_retry(
    tmp_path: Path, revert_changes: bool
) -> None:
    run_id = RunId("run-feedback")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    budget = RunBudgetTracker(RunBudgetLimits())
    verifier = CompletionVerifier(
        LocalShellExecutor(logger=logging.getLogger(__name__), working_directory=workspace),
        FileArtifactStore(tmp_path / "artifacts"),
    )
    feedback: list[str] = []
    version = "changed"
    with SQLiteRunEventStore(tmp_path / "events.sqlite3") as events:
        events.append(RunStarted(run_id=run_id, profile="full"))
        controller = TransactionalCodingRun(
            run_id,
            events,
            budget,
            verifier=verifier,
            verification_spec=VerificationSpec(
                command="test -f complete",
                timeout_seconds=5,
            ),
            workspace=workspace,
            workspace_version=lambda: version,
            initial_workspace_version="initial",
        )

        async def initial_call() -> str:
            return "incorrect completion"

        async def retry(evidence: str) -> str:
            nonlocal version
            feedback.append(evidence)
            if revert_changes:
                version = "initial"
            else:
                workspace.joinpath("complete").touch()
            return "corrected completion"

        result = await controller.call_agent_until_verified(initial_call, retry)

        assert result == "corrected completion"
        assert len(feedback) == 1
        assert "Completion verification failed" in feedback[0]
        assert controller.state is (
            RunState.AGENT_COMPLETED if revert_changes else RunState.VERIFIED
        )
