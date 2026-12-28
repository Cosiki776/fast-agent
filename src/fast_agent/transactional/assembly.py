from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from fast_agent.transactional.budget import RunBudgetTracker
from fast_agent.transactional.context.reducers import CodingToolResultReducer, ToolResultReducer
from fast_agent.transactional.coordinator import TransactionCoordinator
from fast_agent.transactional.governance import (
    CodingToolGovernanceGate,
    CodingToolPolicy,
    GovernanceDisposition,
)
from fast_agent.transactional.models import RunId, ToolEffect, new_run_id
from fast_agent.transactional.recovery.classifier import FailureClassifier
from fast_agent.transactional.recovery.controller import RecoveryController
from fast_agent.transactional.run_controller import TransactionalCodingRun
from fast_agent.transactional.run_events import RunStarted, RunState
from fast_agent.transactional.settings import (
    SemanticReducerVersion,
    ToolOutputStrategy,
    TransactionalProfile,
    TransactionalSettings,
)
from fast_agent.transactional.storage.artifact_store import FileArtifactStore
from fast_agent.transactional.storage.event_store import SQLiteEventStore
from fast_agent.transactional.storage.run_event_store import SQLiteRunEventStore
from fast_agent.transactional.verification import CompletionVerifier
from fast_agent.transactional.workspace import RunWorkspace

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.mcp.tool_permission_handler import ToolPermissionHandler
    from fast_agent.tools.execution_environment import ShellEnvironment
    from fast_agent.transactional.checkpoint.snapshot import (
        WorkspaceSnapshot,
        WorkspaceSnapshotManager,
    )
    from fast_agent.transactional.checkpoint.worktree import WorktreeManager, WorktreeMetadata
    from fast_agent.transactional.execution import ToolExecutionRequest
    from fast_agent.transactional.restart import RestartJournal


@dataclass(slots=True)
class TransactionalRuntime:
    """Resources owned by one transactional Harness session."""

    run_id: RunId
    profile: TransactionalProfile
    event_store: SQLiteEventStore
    artifact_store: FileArtifactStore
    budget: RunBudgetTracker
    coordinator: TransactionCoordinator
    shell_terminal_timeout_seconds: float
    run_event_store: SQLiteRunEventStore | None = None
    controller: TransactionalCodingRun | None = None
    worktree: WorktreeMetadata | None = None
    workspace_state: RunWorkspace | None = None
    restart: RestartJournal | None = None
    _closed: bool = field(default=False, init=False)

    @property
    def workspace(self) -> Path | None:
        if self.workspace_state is not None:
            return self.workspace_state.path
        return self.worktree.worktree_path if self.worktree is not None else None

    @property
    def requires_manual_review(self) -> bool:
        """Whether this Run's Worktree must be retained for manual review."""
        if self.restart is not None and self.restart.pending:
            return True
        return self.controller is not None and self.controller.state in {
            RunState.SUSPENDED,
            RunState.FAILED,
            RunState.PROMOTION_REJECTED,
            RunState.VERIFICATION_BLOCKED,
        }

    def close(self) -> None:
        if self._closed:
            return
        if self.workspace_state is not None and not (self.restart and self.restart.pending):
            self.workspace_state.release_all_checkpoints()
        self.event_store.close()
        if self.run_event_store is not None:
            self.run_event_store.close()
        if self.restart is not None:
            self.restart.close()
        self._closed = True


class TransactionalRuntimeAssembler:
    """Build exactly the run-scoped resources selected by one profile."""

    def __init__(
        self,
        settings: TransactionalSettings,
        runtime_root: Path,
    ) -> None:
        self._settings = settings
        self._runtime_root = runtime_root.resolve()

    def assemble(
        self,
        *,
        run_id: RunId | None = None,
        worktree: WorktreeMetadata | None = None,
        permission_handler: ToolPermissionHandler | None = None,
        snapshot_manager: WorkspaceSnapshotManager | None = None,
        snapshot: WorkspaceSnapshot | None = None,
        worktree_manager: WorktreeManager | None = None,
        verification_environment: ShellEnvironment | None = None,
        resume: bool = False,
    ) -> TransactionalRuntime | None:
        if self._settings.profile is TransactionalProfile.BASELINE:
            return None

        active_run_id = run_id or new_run_id()
        run_root = self._runtime_root / str(active_run_id)
        if resume and (
            self._settings.profile is not TransactionalProfile.FULL
            or run_id is None
            or (worktree is None) != (snapshot is None)
            or (run_root / "events.sqlite3").resolve() != run_root / "events.sqlite3"
            or not (run_root / "events.sqlite3").is_file()
        ):
            raise ValueError("Resuming requires an existing Full Run and its original workspace")
        event_store = SQLiteEventStore(run_root / "events.sqlite3")
        artifact_store = FileArtifactStore(run_root / "artifacts")
        budget = RunBudgetTracker(self._settings.budget_limits())
        reducer = self._result_reducer()

        if self._settings.profile is TransactionalProfile.REDUCER:
            coordinator = TransactionCoordinator(
                event_store,
                artifact_store,
                result_reducer=reducer,
                run_budget=budget,
            )
            return TransactionalRuntime(
                run_id=active_run_id,
                profile=self._settings.profile,
                event_store=event_store,
                artifact_store=artifact_store,
                budget=budget,
                coordinator=coordinator,
                shell_terminal_timeout_seconds=self._settings.shell_terminal_timeout_seconds,
            )

        if worktree is None and worktree_manager is None:
            event_store.close()
            raise ValueError("full transactional profile requires a Run worktree")
        try:
            return self._assemble_full(
                active_run_id,
                run_root,
                event_store,
                artifact_store,
                budget,
                reducer,
                worktree,
                permission_handler,
                snapshot_manager,
                snapshot,
                worktree_manager,
                verification_environment,
                resume,
            )
        except BaseException:
            event_store.close()
            raise

    def _assemble_full(
        self,
        run_id: RunId,
        run_root: Path,
        event_store: SQLiteEventStore,
        artifact_store: FileArtifactStore,
        budget: RunBudgetTracker,
        reducer: ToolResultReducer | None,
        worktree: WorktreeMetadata | None,
        permission_handler: ToolPermissionHandler | None,
        snapshot_manager: WorkspaceSnapshotManager | None,
        snapshot: WorkspaceSnapshot | None,
        worktree_manager: WorktreeManager | None,
        verification_environment: ShellEnvironment | None,
        resume: bool,
    ) -> TransactionalRuntime:
        workspace = RunWorkspace(
            run_id,
            run_root,
            artifact_store,
            worktree=worktree,
            snapshot_manager=snapshot_manager,
            snapshot=snapshot,
            worktree_manager=worktree_manager,
            checkpoint_enabled=self._settings.checkpoint_enabled,
        )
        if resume:
            workspace.load_checkpoints()
        policy = CodingToolPolicy(
            workspace.path,
            run_root,
            max_shell_timeout_seconds=self._settings.shell_terminal_timeout_seconds,
        )
        governance_gate = CodingToolGovernanceGate(
            policy,
            current_workspace_version=workspace.version,
            permission_handler=permission_handler,
            run_budget=budget,
        )

        def create_checkpoint(request: ToolExecutionRequest) -> str:
            return workspace.save_checkpoint(request.tool_name)

        def prepare_execution(request: ToolExecutionRequest, effect: ToolEffect) -> str | None:
            if effect is not ToolEffect.READ:
                workspace.activate()
            # Recheck paths against the candidate after switching; approval has
            # already been obtained for the unchanged tool and arguments.
            decision = policy.evaluate(request, effect)
            return decision.reason if decision.disposition is GovernanceDisposition.DENY else None

        run_events = SQLiteRunEventStore(event_store.path)
        try:
            if resume:
                run_events.replay(run_id)
            else:
                run_events.append(RunStarted(run_id=run_id, profile=self._settings.profile.value))
        except BaseException:
            run_events.close()
            raise
        failure_classifier = FailureClassifier(workspace=workspace.path)
        recovery = RecoveryController(run_budget=budget, failure_classifier=failure_classifier)
        coordinator = TransactionCoordinator(
            event_store,
            artifact_store,
            checkpoint_creator=create_checkpoint if self._settings.checkpoint_enabled else None,
            checkpoint_restorer=workspace.restore_checkpoint,
            checkpoint_releaser=workspace.release_checkpoint,
            result_reducer=reducer,
            run_budget=budget,
            governance_gate=governance_gate,
            recovery_controller=recovery,
            run_event_store=run_events,
            prepare_execution=prepare_execution,
        )

        def make_verifier() -> CompletionVerifier | None:
            if self._settings.verification is None:
                return None
            environment = verification_environment
            if environment is None:
                from fast_agent.core.logging.logger import get_logger
                from fast_agent.tools.local_shell_executor import LocalShellExecutor

                environment = LocalShellExecutor(
                    logger=get_logger(__name__),
                    working_directory=workspace.path,
                )
            return CompletionVerifier(
                environment,
                artifact_store,
                governance_gate=governance_gate,
                run_id=run_id,
            )

        if self._settings.verification is not None and snapshot_manager is None:
            event_store.close()
            run_events.close()
            raise ValueError("workspace promotion requires the initial WorkspaceSnapshot")
        controller = TransactionalCodingRun(
            run_id,
            run_events,
            budget,
            verifier=make_verifier() if worktree is not None else None,
            verification_spec=self._settings.verification,
            workspace=workspace.path,
            workspace_version=workspace.version,
            promote=(lambda version: workspace.promoter().promote(version))
            if snapshot_manager is not None
            else None,
            initial_workspace_version=str(snapshot.workspace_version)
            if snapshot is not None
            else str(workspace.initial_fingerprint)
            if workspace.initial_fingerprint
            else None,
            create_verification_checkpoint=workspace.save_checkpoint
            if self._settings.checkpoint_enabled
            else None,
            restore_verification_checkpoint=workspace.restore_checkpoint
            if self._settings.checkpoint_enabled
            else None,
            release_verification_checkpoint=workspace.release_checkpoint
            if self._settings.checkpoint_enabled
            else None,
            has_candidate=lambda: workspace.worktree is not None,
        )
        runtime = TransactionalRuntime(
            run_id=run_id,
            profile=self._settings.profile,
            event_store=event_store,
            artifact_store=artifact_store,
            budget=budget,
            coordinator=coordinator,
            shell_terminal_timeout_seconds=self._settings.shell_terminal_timeout_seconds,
            run_event_store=run_events,
            controller=controller,
            worktree=worktree,
            workspace_state=workspace,
        )

        def activate(path: Path) -> None:
            runtime.worktree = workspace.worktree
            failure_classifier.bind_workspace(path)
            policy.bind_workspace(path)
            assert workspace.snapshot is not None
            controller.bind_candidate(
                path, str(workspace.snapshot.workspace_version), make_verifier()
            )

        workspace.on_activate.append(activate)
        return runtime

    def _result_reducer(self) -> ToolResultReducer | None:
        tool_output = self._settings.tool_output
        if tool_output.strategy is ToolOutputStrategy.UPSTREAM:
            return None
        if tool_output.semantic_reducer_version is SemanticReducerVersion.V1:
            return CodingToolResultReducer()
        raise ValueError(
            f"Unsupported semantic reducer version: {tool_output.semantic_reducer_version}"
        )
