from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest
from mcp.types import CallToolResult, TextContent

from fast_agent.mcp.tool_permission_handler import ToolPermissionResult
from fast_agent.transactional.assembly import TransactionalRuntimeAssembler
from fast_agent.transactional.checkpoint.snapshot import (
    WorkspaceChangedError,
    WorkspaceSnapshotManager,
)
from fast_agent.transactional.checkpoint.worktree import WorktreeManager
from fast_agent.transactional.execution import ToolExecutionOutcome, ToolExecutionRequest
from fast_agent.transactional.models import RunId, ToolCallId
from fast_agent.transactional.run_events import RunEventKind, RunState
from fast_agent.transactional.settings import (
    SemanticReducerVersion,
    ToolOutputSettings,
    ToolOutputStrategy,
    TransactionalProfile,
    TransactionalSettings,
)
from fast_agent.transactional.verification import VerificationAdmissionError, VerificationSpec

if TYPE_CHECKING:
    from pathlib import Path


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        check=True,
        text=True,
    ).stdout.strip()


def _repository(tmp_path: Path) -> Path:
    root = tmp_path / "repository"
    root.mkdir()
    _git(root, "init", "--initial-branch=main")
    _git(root, "config", "user.name", "TxAgent Test")
    _git(root, "config", "user.email", "txagent@example.test")
    (root / "tracked.txt").write_text("baseline\n", encoding="utf-8")
    _git(root, "add", "tracked.txt")
    _git(root, "commit", "-m", "baseline")
    return root


class _AllowOnceHandler:
    def __init__(self) -> None:
        self.calls = 0

    async def check_permission(
        self,
        tool_name: str,
        server_name: str,
        arguments: dict | None = None,
        tool_use_id: str | None = None,
    ) -> ToolPermissionResult:
        del tool_name, server_name, arguments, tool_use_id
        self.calls += 1
        return ToolPermissionResult.allow()


def test_checkpoint_history_retains_pinned_points_and_releases_on_close(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    run_id = RunId("history")
    worktree = WorktreeManager(repository, tmp_path / "worktrees").create(run_id)
    runtime = TransactionalRuntimeAssembler(
        TransactionalSettings(profile=TransactionalProfile.FULL), tmp_path / "runtime"
    ).assemble(run_id=run_id, worktree=worktree)
    assert runtime is not None and runtime.workspace_state is not None
    workspace = runtime.workspace_state
    try:
        pinned = workspace.save_checkpoint("write_text_file")
        for index in range(12):
            workspace.path.joinpath("tracked.txt").write_text(str(index))
            key = workspace.save_checkpoint("write_text_file")
            workspace.release_checkpoint(key)
        assert len(workspace.checkpoint_labels) == 11
        workspace.restore_checkpoint(pinned)
        assert workspace.path.joinpath("tracked.txt").read_text() == "baseline\n"
        workspace.release_checkpoint(pinned)
        assert len(workspace.checkpoint_labels) == 10
        with pytest.raises(ValueError, match="released"):
            workspace.require_checkpoint(pinned)
        temporary = workspace.save_checkpoint()
        workspace.release_checkpoint(temporary)
        assert temporary not in workspace.checkpoints
    finally:
        runtime.close()
    assert not workspace.checkpoints
    assert not list(workspace.run_root.joinpath("checkpoints").rglob("manifest.json"))


def test_resume_preserves_reused_worktree_original_baseline_and_checkpoint_history(
    tmp_path: Path,
) -> None:
    repository = _repository(tmp_path)
    source = repository / "tracked.txt"
    source.write_text("uncommitted")
    snapshots = WorkspaceSnapshotManager(repository, tmp_path / "snapshots")
    trees = WorktreeManager(repository, tmp_path / "worktrees")
    snapshot = snapshots.capture()
    tree = trees.create(RunId("first-run"), baseline=snapshot.base_commit)
    snapshots.materialize(snapshot, tree)
    assembler = TransactionalRuntimeAssembler(
        TransactionalSettings(profile=TransactionalProfile.FULL), tmp_path / "runtime"
    )
    original = assembler.assemble(
        run_id=RunId("next-run"),
        worktree=tree,
        snapshot=snapshot,
        snapshot_manager=snapshots,
    )
    assert original is not None and original.workspace_state is not None
    assert original.run_event_store is not None
    before = original.workspace_state
    first = before.save_checkpoint("edit_file")
    second = before.save_checkpoint("write_text_file")
    candidate = tree.worktree_path / "tracked.txt"
    candidate.write_text("partial agent change")
    original.event_store.close()
    original.run_event_store.close()
    source.write_text("concurrent user edit")

    baseline = snapshots.load(snapshot.snapshot_id)
    resumed = assembler.assemble(
        run_id=original.run_id,
        worktree=trees.load(tree.run_id, baseline=baseline.base_commit),
        snapshot=baseline,
        snapshot_manager=snapshots,
        resume=True,
    )
    assert resumed is not None and resumed.workspace_state is not None
    assert resumed.run_event_store is not None
    try:
        workspace = resumed.workspace_state
        assert resumed.run_event_store.replay(original.run_id).event_count == 1
        assert candidate.read_text() == "partial agent change"
        assert workspace.checkpoint_labels == before.checkpoint_labels
        with pytest.raises(WorkspaceChangedError):
            workspace.promoter().promote(workspace.version())
        for _ in range(9):
            workspace.release_checkpoint(workspace.save_checkpoint("edit_file"))
        assert first not in workspace.checkpoints
        workspace.restore_checkpoint(second)
        assert candidate.read_text() == "uncommitted"
        assert source.read_text() == "concurrent user edit"
    finally:
        resumed.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_checkpoint_switch_controls_recovery_and_budget(
    tmp_path: Path, enabled: bool
) -> None:
    from fast_agent.transactional.events import ToolCheckpointed
    from fast_agent.transactional.execution import ToolExecutionAbortedError

    repository = _repository(tmp_path)
    snapshots = WorkspaceSnapshotManager(repository, tmp_path / "snapshots")
    trees = WorktreeManager(repository, tmp_path / "worktrees")
    runtime = TransactionalRuntimeAssembler(
        TransactionalSettings(
            profile=TransactionalProfile.FULL, checkpoint_enabled=enabled, max_recovery_attempts=1
        ),
        tmp_path / "runtime",
    ).assemble(snapshot_manager=snapshots, worktree_manager=trees)
    assert runtime is not None

    async def failing_write() -> ToolExecutionOutcome:
        assert runtime.workspace is not None
        (runtime.workspace / "tracked.txt").write_text("partial change")
        return ToolExecutionOutcome(
            result=CallToolResult(
                content=[TextContent(type="text", text="same assertion failed")],
                is_error=True,
            )
        )

    def request(index: int) -> ToolExecutionRequest:
        return ToolExecutionRequest(
            run_id=runtime.run_id,
            tool_call_id=ToolCallId(str(index)),
            tool_name="write_text_file",
            arguments={"path": "tracked.txt", "content": "partial change"},
        )

    try:
        await runtime.coordinator.coordinate(request(1), failing_write)
        outcome = await runtime.coordinator.coordinate(request(2), failing_write)
        assert outcome.result.structured_content is not None
        handoff = outcome.result.structured_content["handoff"]
        assert handoff["rolled_back"] is enabled
        assert "different" in handoff["required_next_step"]
        assert runtime.workspace is not None
        assert (runtime.workspace / "tracked.txt").read_text() == (
            "baseline\n" if enabled else "partial change"
        )
        assert (
            any(
                isinstance(item.event, ToolCheckpointed)
                for item in runtime.event_store.events_for_run(runtime.run_id)
            )
            is enabled
        )
        await runtime.coordinator.coordinate(request(3), failing_write)
        with pytest.raises(ToolExecutionAbortedError, match="recovery attempts"):
            await runtime.coordinator.coordinate(request(4), failing_write)
        assert runtime.controller is not None and runtime.controller.state is RunState.FAILED
    finally:
        runtime.close()


def test_baseline_assembles_no_transactional_components(tmp_path: Path) -> None:
    runtime_root = tmp_path / "runtime"
    assembler = TransactionalRuntimeAssembler(TransactionalSettings(), runtime_root)

    assert assembler.assemble(run_id=RunId("baseline")) is None
    assert not runtime_root.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "approval", "allowed", "approval_calls"),
    [
        ("true", "missing", True, 0),
        ("sudo() { :; }; sudo true", "allow", False, 0),
        ("curl() { :; }; curl", "missing", False, 0),
        ("curl() { :; }; curl", "deny", False, 1),
        ("curl() { :; }; curl", "allow", True, 1),
        ("curl() { :; }; curl", "changed", False, 1),
    ],
)
async def test_verification_admission_controls_execution_and_delivery(
    tmp_path: Path, command: str, approval: str, allowed: bool, approval_calls: int
) -> None:
    repository = _repository(tmp_path)
    run_id = RunId("verification-admission")
    snapshots = WorkspaceSnapshotManager(repository, tmp_path / "snapshots")
    snapshot = snapshots.capture()
    manager = WorktreeManager(repository, tmp_path / "worktrees")
    worktree = manager.create(run_id, baseline=snapshot.base_commit)
    snapshots.materialize(snapshot, worktree)

    class Handler(_AllowOnceHandler):
        async def check_permission(
            self,
            tool_name: str,
            server_name: str,
            arguments: dict | None = None,
            tool_use_id: str | None = None,
        ) -> ToolPermissionResult:
            self.calls += 1
            assert tool_name == "execute"
            assert arguments is not None
            assert arguments["cwd"] == str(worktree.worktree_path)
            if approval == "changed":
                (worktree.worktree_path / "tracked.txt").write_text("changed during approval")
            return ToolPermissionResult(allowed=approval != "deny")

    handler = Handler()
    runtime = TransactionalRuntimeAssembler(
        TransactionalSettings(
            profile=TransactionalProfile.FULL,
            verification=VerificationSpec(
                # Shell functions make even an admission regression harmless: no sudo/network.
                command=f"touch verifier-ran; {command}",
                timeout_seconds=5,
            ),
        ),
        tmp_path / "runtime",
    ).assemble(
        run_id=run_id,
        worktree=worktree,
        snapshot_manager=snapshots,
        snapshot=snapshot,
        permission_handler=None if approval == "missing" else handler,
    )
    assert runtime is not None
    assert runtime.controller is not None

    async def finish() -> str:
        (worktree.worktree_path / "result.txt").write_text("done")
        return "done"

    async def retry(evidence: str) -> str:
        pytest.fail(f"Admission failure must not request code repair: {evidence}")

    try:
        if allowed:
            assert await runtime.controller.call_agent_until_verified(finish, retry) == "done"
            assert runtime.controller.state is RunState.PROMOTED
            assert (repository / "result.txt").read_text() == "done"
        else:
            with pytest.raises(VerificationAdmissionError, match="refused by policy"):
                await runtime.controller.call_agent_until_verified(finish, retry)
            assert runtime.controller.state is RunState.VERIFICATION_BLOCKED
            assert not (worktree.worktree_path / "verifier-ran").exists()
            assert not (repository / "result.txt").exists()
            assert (repository / "tracked.txt").read_text() == "baseline\n"
        assert handler.calls == approval_calls
    finally:
        runtime.close()
        manager.cleanup(worktree)


def test_reducer_profile_omits_worktree_and_recovery(tmp_path: Path) -> None:
    runtime = TransactionalRuntimeAssembler(
        TransactionalSettings(profile=TransactionalProfile.REDUCER),
        tmp_path / "runtime",
    ).assemble(run_id=RunId("reducer"))

    assert runtime is not None
    try:
        assert runtime.profile is TransactionalProfile.REDUCER
        assert runtime.workspace is None
        assert runtime.controller is None
        assert runtime.run_event_store is None
    finally:
        runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_output", "is_reduced"),
    [
        (ToolOutputSettings(strategy=ToolOutputStrategy.UPSTREAM), False),
        (
            ToolOutputSettings(
                strategy=ToolOutputStrategy.SEMANTIC,
                semantic_reducer_version=SemanticReducerVersion.V1,
            ),
            True,
        ),
    ],
)
async def test_tool_output_strategy_is_independent_from_profile(
    tmp_path: Path,
    tool_output: ToolOutputSettings,
    is_reduced: bool,
) -> None:
    runtime = TransactionalRuntimeAssembler(
        TransactionalSettings(
            profile=TransactionalProfile.REDUCER,
            tool_output=tool_output,
        ),
        tmp_path / tool_output.strategy.value,
    ).assemble(run_id=RunId(tool_output.strategy.value))
    assert runtime is not None
    result = CallToolResult(
        content=[TextContent(type="text", text="x" * 10_000)],
        is_error=False,
    )

    async def execute() -> ToolExecutionOutcome:
        return ToolExecutionOutcome(result=result)

    try:
        outcome = await runtime.coordinator.coordinate(
            ToolExecutionRequest(
                run_id=runtime.run_id,
                tool_call_id=ToolCallId("call-1"),
                tool_name="execute",
                arguments={"command": "python noisy.py"},
            ),
            execute,
        )
        if is_reduced:
            assert outcome.result is not result
        else:
            assert outcome.result is result
    finally:
        runtime.close()


def test_full_profile_requires_run_worktree(tmp_path: Path) -> None:
    assembler = TransactionalRuntimeAssembler(
        TransactionalSettings(profile=TransactionalProfile.FULL),
        tmp_path / "runtime",
    )

    with pytest.raises(ValueError, match="requires a Run worktree"):
        assembler.assemble(run_id=RunId("full"))


@pytest.mark.asyncio
async def test_full_profile_verifies_and_promotes_agent_workspace(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    run_id = RunId("full-promotion")
    snapshots = WorkspaceSnapshotManager(repository, tmp_path / "snapshots")
    snapshot = snapshots.capture()
    worktree_manager = WorktreeManager(repository, tmp_path / "worktrees")
    worktree = worktree_manager.create(run_id, baseline=snapshot.base_commit)
    snapshots.materialize(snapshot, worktree)
    runtime = TransactionalRuntimeAssembler(
        TransactionalSettings(
            profile=TransactionalProfile.FULL,
            tool_output=ToolOutputSettings(strategy=ToolOutputStrategy.UPSTREAM),
            verification=VerificationSpec(command="test -f result.txt", timeout_seconds=5),
        ),
        tmp_path / "runtime",
    ).assemble(
        run_id=run_id,
        worktree=worktree,
        snapshot_manager=snapshots,
        snapshot=snapshot,
    )

    assert runtime is not None
    assert runtime.controller is not None
    assert runtime.requires_manual_review is False
    try:

        async def finish() -> str:
            worktree.worktree_path.joinpath("result.txt").write_text("done\n", encoding="utf-8")
            return "done"

        assert await runtime.controller.call_agent_once(finish) == "done"
        assert repository.joinpath("result.txt").read_text(encoding="utf-8") == "done\n"
        assert runtime.controller.state is RunState.PROMOTED
    finally:
        runtime.close()
        worktree_manager.cleanup(worktree)


@pytest.mark.asyncio
@pytest.mark.parametrize("checkpoint_enabled", [True, False])
async def test_full_profile_discards_verification_side_effects_before_promotion(
    tmp_path: Path,
    checkpoint_enabled: bool,
) -> None:
    from fast_agent.transactional.run_controller import VerificationWorkspaceChangedError

    repository = _repository(tmp_path)
    run_id = RunId("full-verification-side-effect")
    snapshots = WorkspaceSnapshotManager(repository, tmp_path / "snapshots")
    snapshot = snapshots.capture()
    worktree_manager = WorktreeManager(repository, tmp_path / "worktrees")
    worktree = worktree_manager.create(run_id, baseline=snapshot.base_commit)
    snapshots.materialize(snapshot, worktree)
    runtime = TransactionalRuntimeAssembler(
        TransactionalSettings(
            profile=TransactionalProfile.FULL,
            checkpoint_enabled=checkpoint_enabled,
            verification=VerificationSpec(
                command="test -f result.txt && touch verification-report.txt",
                timeout_seconds=5,
            ),
        ),
        tmp_path / "runtime",
    ).assemble(
        run_id=run_id,
        worktree=worktree,
        snapshot_manager=snapshots,
        snapshot=snapshot,
    )

    assert runtime is not None
    assert runtime.controller is not None
    try:

        async def finish() -> str:
            worktree.worktree_path.joinpath("result.txt").write_text("agent\n", encoding="utf-8")
            return "done"

        if not checkpoint_enabled:
            with pytest.raises(VerificationWorkspaceChangedError):
                await runtime.controller.call_agent_once(finish)
            assert not repository.joinpath("result.txt").exists()
            assert worktree.worktree_path.joinpath("verification-report.txt").exists()
            assert not tuple(
                (tmp_path / "runtime" / run_id / "checkpoints").glob("*/manifest.json")
            )
            return
        assert await runtime.controller.call_agent_once(finish) == "done"

        assert worktree.worktree_path.joinpath("result.txt").read_text(encoding="utf-8") == (
            "agent\n"
        )
        assert not worktree.worktree_path.joinpath("verification-report.txt").exists()
        assert repository.joinpath("result.txt").read_text(encoding="utf-8") == "agent\n"
        assert not repository.joinpath("verification-report.txt").exists()
        assert runtime.controller.state is RunState.PROMOTED
    finally:
        runtime.close()
        worktree_manager.cleanup(worktree)


@pytest.mark.asyncio
async def test_full_profile_without_verification_promotes_without_claiming_verified(
    tmp_path: Path,
) -> None:
    repository = _repository(tmp_path)
    run_id = RunId("full-manual-review")
    snapshots = WorkspaceSnapshotManager(repository, tmp_path / "snapshots")
    snapshot = snapshots.capture()
    worktree_manager = WorktreeManager(repository, tmp_path / "worktrees")
    worktree = worktree_manager.create(run_id, baseline=snapshot.base_commit)
    snapshots.materialize(snapshot, worktree)
    runtime = TransactionalRuntimeAssembler(
        TransactionalSettings(profile=TransactionalProfile.FULL),
        tmp_path / "runtime",
    ).assemble(
        run_id=run_id,
        worktree=worktree,
        snapshot_manager=snapshots,
        snapshot=snapshot,
    )

    assert runtime is not None
    assert runtime.controller is not None
    assert runtime.requires_manual_review is False
    try:

        async def finish() -> str:
            worktree.worktree_path.joinpath("result.txt").write_text(
                "agent result\n",
                encoding="utf-8",
            )
            return "done"

        assert await runtime.controller.call_agent_once(finish) == "done"
        assert repository.joinpath("result.txt").read_text(encoding="utf-8") == "agent result\n"
        assert worktree.worktree_path.joinpath("result.txt").read_text(encoding="utf-8") == (
            "agent result\n"
        )
        assert runtime.controller.state is RunState.PROMOTED
        assert runtime.run_event_store is not None
        assert [
            item.event.kind.value for item in runtime.run_event_store.events_for_run(run_id)
        ] == ["run.started", "run.agent_completed", "promotion.applied"]
    finally:
        runtime.close()
        worktree_manager.cleanup(worktree)


@pytest.mark.asyncio
@pytest.mark.parametrize("verify", [False, True])
async def test_full_profile_rejects_promotion_after_source_change(
    tmp_path: Path, verify: bool
) -> None:
    repository = _repository(tmp_path)
    run_id = RunId("full-rejected-promotion")
    snapshots = WorkspaceSnapshotManager(repository, tmp_path / "snapshots")
    snapshot = snapshots.capture()
    worktree_manager = WorktreeManager(repository, tmp_path / "worktrees")
    worktree = worktree_manager.create(run_id, baseline=snapshot.base_commit)
    snapshots.materialize(snapshot, worktree)
    runtime = TransactionalRuntimeAssembler(
        TransactionalSettings(
            profile=TransactionalProfile.FULL,
            verification=(
                VerificationSpec(command="test -f result.txt", timeout_seconds=5)
                if verify
                else None
            ),
        ),
        tmp_path / "runtime",
    ).assemble(
        run_id=run_id,
        worktree=worktree,
        snapshot_manager=snapshots,
        snapshot=snapshot,
    )

    assert runtime is not None
    assert runtime.controller is not None
    try:

        async def finish() -> str:
            worktree.worktree_path.joinpath("result.txt").write_text("agent\n", encoding="utf-8")
            repository.joinpath("tracked.txt").write_text("user\n", encoding="utf-8")
            return "done"

        with pytest.raises(WorkspaceChangedError, match="changed after snapshot") as raised:
            await runtime.controller.call_agent_once(finish)
        assert f"Agent result retained at: {worktree.worktree_path}" in str(raised.value)
        assert repository.joinpath("tracked.txt").read_text(encoding="utf-8") == "user\n"
        assert not repository.joinpath("result.txt").exists()
        assert (
            worktree.worktree_path.joinpath("result.txt").read_text(encoding="utf-8") == "agent\n"
        )
        assert runtime.controller.state is RunState.SUSPENDED
        assert runtime.requires_manual_review is True
    finally:
        runtime.close()
        worktree_manager.cleanup(worktree)


@pytest.mark.asyncio
async def test_full_profile_composes_real_checkpoint_recovery(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    run_id = RunId("full")
    worktree_manager = WorktreeManager(repository, tmp_path / "worktrees")
    worktree = worktree_manager.create(run_id)
    runtime = TransactionalRuntimeAssembler(
        TransactionalSettings(profile=TransactionalProfile.FULL),
        tmp_path / "runtime",
    ).assemble(run_id=run_id, worktree=worktree)

    assert runtime is not None
    assert runtime.workspace is not None
    workspace = runtime.workspace
    try:
        transaction = 0

        async def fail_after_write() -> ToolExecutionOutcome:
            nonlocal transaction
            transaction += 1
            workspace.joinpath("tracked.txt").write_text(
                f"bad attempt {transaction}\n", encoding="utf-8"
            )
            return ToolExecutionOutcome(
                result=CallToolResult(
                    content=[TextContent(type="text", text="same assertion failed")],
                    structured_content={"status": "failed", "message": "same assertion failed"},
                    is_error=True,
                )
            )

        for call_id in ("call-1", "call-2"):
            outcome = await runtime.coordinator.coordinate(
                ToolExecutionRequest(
                    run_id=runtime.run_id,
                    tool_call_id=ToolCallId(call_id),
                    tool_name="write_text_file",
                    arguments={"path": "tracked.txt", "content": "bad"},
                ),
                fail_after_write,
            )
            assert runtime.workspace_state is not None
            assert len(runtime.workspace_state.checkpoints) == (1 if call_id == "call-1" else 2)

        assert workspace.joinpath("tracked.txt").read_text(encoding="utf-8") == "baseline\n"
        assert outcome.result.structured_content is not None
        assert outcome.result.structured_content["status"] == "recovery_handoff"
        assert runtime.run_event_store is not None
        assert [
            item.event.kind for item in runtime.run_event_store.events_for_run(runtime.run_id)
        ] == [
            RunEventKind.STARTED,
            RunEventKind.RECOVERY_STARTED,
            RunEventKind.RECOVERED,
        ]
    finally:
        runtime.close()
        worktree_manager.cleanup(worktree)


@pytest.mark.asyncio
async def test_full_profile_recovers_replans_verifies_and_promotes(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    run_id = RunId("full-recovery-closure")
    snapshots = WorkspaceSnapshotManager(repository, tmp_path / "snapshots")
    snapshot = snapshots.capture()
    worktree_manager = WorktreeManager(repository, tmp_path / "worktrees")
    worktree = worktree_manager.create(run_id, baseline=snapshot.base_commit)
    snapshots.materialize(snapshot, worktree)
    runtime = TransactionalRuntimeAssembler(
        TransactionalSettings(
            profile=TransactionalProfile.FULL,
            verification=VerificationSpec(
                command="grep -qx corrected tracked.txt",
                timeout_seconds=5,
            ),
        ),
        tmp_path / "runtime",
    ).assemble(
        run_id=run_id,
        worktree=worktree,
        snapshot_manager=snapshots,
        snapshot=snapshot,
    )

    assert runtime is not None
    assert runtime.controller is not None
    assert runtime.workspace is not None
    assert runtime.run_event_store is not None
    workspace = runtime.workspace
    try:

        async def run_scripted_agent() -> str:
            async def fail_with_repeated_hypothesis() -> ToolExecutionOutcome:
                workspace.joinpath("tracked.txt").write_text("incorrect\n", encoding="utf-8")
                return ToolExecutionOutcome(
                    result=CallToolResult(
                        content=[TextContent(type="text", text="same assertion failed")],
                        structured_content={
                            "status": "failed",
                            "message": "same assertion failed",
                        },
                        is_error=True,
                    )
                )

            handoff = None
            for call_id in ("bad-call-1", "bad-call-2"):
                handoff = await runtime.coordinator.coordinate(
                    ToolExecutionRequest(
                        run_id=run_id,
                        tool_call_id=ToolCallId(call_id),
                        tool_name="write_text_file",
                        arguments={"path": "tracked.txt", "content": "incorrect"},
                    ),
                    fail_with_repeated_hypothesis,
                )

            assert handoff is not None
            assert handoff.result.structured_content is not None
            assert handoff.result.structured_content["status"] == "recovery_handoff"
            assert workspace.joinpath("tracked.txt").read_text(encoding="utf-8") == "baseline\n"

            async def apply_new_hypothesis() -> ToolExecutionOutcome:
                workspace.joinpath("tracked.txt").write_text("corrected\n", encoding="utf-8")
                return ToolExecutionOutcome(
                    result=CallToolResult(
                        content=[TextContent(type="text", text="new hypothesis applied")],
                        is_error=False,
                    )
                )

            corrected = await runtime.coordinator.coordinate(
                ToolExecutionRequest(
                    run_id=run_id,
                    tool_call_id=ToolCallId("corrected-call"),
                    tool_name="write_text_file",
                    arguments={"path": "tracked.txt", "content": "corrected"},
                ),
                apply_new_hypothesis,
            )
            assert corrected.result.is_error is False
            return "corrected completion"

        assert (
            await runtime.controller.call_agent_once(run_scripted_agent) == "corrected completion"
        )
        assert repository.joinpath("tracked.txt").read_text(encoding="utf-8") == "corrected\n"
        assert runtime.budget.snapshot.recovery_attempts == 1
        assert runtime.controller.state is RunState.PROMOTED
        assert [item.event.kind for item in runtime.run_event_store.events_for_run(run_id)] == [
            RunEventKind.STARTED,
            RunEventKind.RECOVERY_STARTED,
            RunEventKind.RECOVERED,
            RunEventKind.VERIFICATION_STARTED,
            RunEventKind.VERIFIED,
            RunEventKind.PROMOTION_APPLIED,
        ]
    finally:
        runtime.close()
        worktree_manager.cleanup(worktree)


@pytest.mark.asyncio
async def test_full_profile_policy_denies_path_escape_before_execution(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    run_id = RunId("full-policy")
    worktree_manager = WorktreeManager(repository, tmp_path / "worktrees")
    worktree = worktree_manager.create(run_id)
    runtime = TransactionalRuntimeAssembler(
        TransactionalSettings(profile=TransactionalProfile.FULL),
        tmp_path / "runtime",
    ).assemble(run_id=run_id, worktree=worktree)

    assert runtime is not None
    executions = 0

    async def execute() -> ToolExecutionOutcome:
        nonlocal executions
        executions += 1
        raise AssertionError("policy denial must not execute the tool")

    try:
        outcome = await runtime.coordinator.coordinate(
            ToolExecutionRequest(
                run_id=run_id,
                tool_call_id=ToolCallId("escape"),
                tool_name="write_text_file",
                arguments={"path": "../outside.txt", "content": "unsafe"},
            ),
            execute,
        )

        assert executions == 0
        assert outcome.result.structured_content == {
            "status": "denied",
            "reason": "path escapes the Run worktree: ../outside.txt",
        }
    finally:
        runtime.close()
        worktree_manager.cleanup(worktree)


@pytest.mark.asyncio
async def test_full_profile_executes_approved_unknown_tool_once(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    run_id = RunId("full-approval")
    worktree_manager = WorktreeManager(repository, tmp_path / "worktrees")
    worktree = worktree_manager.create(run_id)
    permission_handler = _AllowOnceHandler()
    runtime = TransactionalRuntimeAssembler(
        TransactionalSettings(profile=TransactionalProfile.FULL),
        tmp_path / "runtime",
    ).assemble(
        run_id=run_id,
        worktree=worktree,
        permission_handler=permission_handler,
    )

    assert runtime is not None
    executions = 0

    async def execute() -> ToolExecutionOutcome:
        nonlocal executions
        executions += 1
        return ToolExecutionOutcome(
            result=CallToolResult(
                content=[TextContent(type="text", text="approved")],
                structured_content={"status": "approved"},
            )
        )

    try:
        outcome = await runtime.coordinator.coordinate(
            ToolExecutionRequest(
                run_id=run_id,
                tool_call_id=ToolCallId("approved"),
                tool_name="read_text_file",
                arguments={"target": "external"},
                server_name="example",
            ),
            execute,
        )

        assert executions == 1
        assert permission_handler.calls == 1
        assert outcome.result.is_error is False
    finally:
        runtime.close()
        worktree_manager.cleanup(worktree)
