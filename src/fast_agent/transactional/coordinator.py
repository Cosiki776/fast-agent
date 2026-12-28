from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from mcp.types import CallToolResult, TextContent

from fast_agent.tools.execution_permissions import network_access_scope
from fast_agent.tools.shell_process_evidence import discard_shell_process, shell_process_scope
from fast_agent.transactional.context.reducers import (
    ToolResultReducer,
    bounded_fallback_result,
)
from fast_agent.transactional.events import (
    ToolAuthorized,
    ToolCheckpointed,
    ToolCheckpointFailed,
    ToolCommitted,
    ToolDenied,
    ToolExecutionFailed,
    ToolExecutionStarted,
    ToolFailed,
    ToolProposed,
    ToolResultReceived,
    ToolRollbackStarted,
    ToolRolledBack,
    ToolValidated,
)
from fast_agent.transactional.execution import (
    ToolCallNext,
    ToolExecutionAbortedError,
    ToolExecutionOutcome,
    ToolExecutionRequest,
    ToolExecutionUncertainError,
)
from fast_agent.transactional.models import (
    RunId,
    ToolEffect,
    TransactionId,
    new_transaction_id,
)
from fast_agent.transactional.recovery.classifier import (
    LocalCodingEffectClassifier,
    ToolEffectClassifier,
    classify_local_tool_effect,
)
from fast_agent.transactional.recovery.controller import (
    RecoveryAction,
    RecoveryController,
    RecoveryHandoff,
    recovery_handoff_result,
)
from fast_agent.transactional.recovery.local_shell import local_write_target
from fast_agent.transactional.run_events import RunFailed, RunRecovered, RunRecoveryStarted
from fast_agent.utils.tool_names import SHELL_COMMAND_TOOL_NAMES

if TYPE_CHECKING:
    from fast_agent.transactional.budget import BudgetDimension, RunBudgetTracker
    from fast_agent.transactional.governance import ToolGovernanceGate
    from fast_agent.transactional.storage.artifact_store import FileArtifactStore
    from fast_agent.transactional.storage.event_store import SQLiteEventStore
    from fast_agent.transactional.storage.run_event_store import SQLiteRunEventStore
    from fast_agent.transactional.workspace import RunWorkspace

type ToolDenialResolver = Callable[[ToolExecutionRequest], str | None]
type ToolCheckpointCreator = Callable[[ToolExecutionRequest], str]
type ToolCheckpointRestorer = Callable[[str], str]
type ToolCheckpointReleaser = Callable[[str], None]
type TransactionIdFactory = Callable[[], TransactionId]


class TransactionCoordinator:
    """Order one tool call across transaction persistence boundaries."""

    def __init__(
        self,
        event_store: SQLiteEventStore,
        artifact_store: FileArtifactStore,
        *,
        denial_reason: ToolDenialResolver | None = None,
        checkpoint_creator: ToolCheckpointCreator | None = None,
        checkpoint_restorer: ToolCheckpointRestorer | None = None,
        checkpoint_releaser: ToolCheckpointReleaser | None = None,
        result_reducer: ToolResultReducer | None = None,
        run_budget: RunBudgetTracker | None = None,
        effect_classifier: ToolEffectClassifier | None = None,
        governance_gate: ToolGovernanceGate | None = None,
        recovery_controller: RecoveryController | None = None,
        run_event_store: SQLiteRunEventStore | None = None,
        transaction_id_factory: TransactionIdFactory = new_transaction_id,
        prepare_execution: Callable[[ToolExecutionRequest, ToolEffect], str | None] | None = None,
    ) -> None:
        self._event_store = event_store
        # Kept as a constructor argument for existing integrations; tool bodies
        # now live exclusively in the harness conversation history.
        del artifact_store
        self._denial_reason = denial_reason
        self._checkpoint_creator = checkpoint_creator
        self._checkpoint_restorer = checkpoint_restorer
        self._checkpoint_releaser = checkpoint_releaser
        self._result_reducer = result_reducer
        self._run_budget = run_budget
        self._effect_classifier = effect_classifier or LocalCodingEffectClassifier()
        self._governance_gate = governance_gate
        self._recovery_controller = recovery_controller
        self._run_event_store = run_event_store
        self._transaction_id_factory = transaction_id_factory
        self._prepare_execution = prepare_execution
        self.restart_workspace: RunWorkspace | None = None

    def reset_recovery(self) -> None:
        if self._recovery_controller is not None:
            self._release_checkpoints(*self._recovery_controller.reset_failures())

    async def coordinate(
        self,
        request: ToolExecutionRequest,
        call_next: ToolCallNext,
        /,
    ) -> ToolExecutionOutcome:
        transaction_id = self._transaction_id_factory()
        effect = self._classify_effect(request)
        checkpoint_id: str | None = None
        self._event_store.append(
            ToolProposed(
                run_id=request.run_id,
                transaction_id=transaction_id,
                tool_call_id=request.tool_call_id,
                tool_name=request.tool_name,
                arguments=request.arguments,
                effect=effect,
            )
        )

        if self._run_budget is not None:
            budget_decision = self._run_budget.start_tool_call()
            if not budget_decision.allowed:
                exhausted = ", ".join(item.value for item in budget_decision.exhausted)
                reason = f"budget exhausted: {exhausted}"
                self._event_store.append(
                    ToolDenied(
                        run_id=request.run_id,
                        transaction_id=transaction_id,
                        tool_call_id=request.tool_call_id,
                        reason=reason,
                    )
                )
                self._fail_run(request.run_id, "budget exhausted: tool execution")
                self._event_store.append(
                    ToolFailed(
                        run_id=request.run_id,
                        transaction_id=transaction_id,
                        tool_call_id=request.tool_call_id,
                        reason="budget exhausted",
                    )
                )
                return ToolExecutionOutcome(
                    result=_budget_exhausted_result(budget_decision.exhausted)
                )

        denial_reason = self._denial_reason(request) if self._denial_reason is not None else None
        governed = False
        network_access = False
        if denial_reason is None and self._governance_gate is not None:
            from fast_agent.transactional.governance import GovernanceDisposition

            decision = await self._governance_gate.evaluate(request, effect)
            denial_reason = (
                decision.reason if decision.disposition is not GovernanceDisposition.ALLOW else None
            )
            if denial_reason is None and self._classify_effect(request) is not effect:
                denial_reason = "tool effect changed during governance"
            governed = denial_reason is None
            network_access = governed and decision.network_access
        elif denial_reason is None and effect is ToolEffect.EXTERNAL_UNKNOWN:
            denial_reason = f"tool effect is unknown: {request.tool_name}"
        if denial_reason is None and self._prepare_execution is not None:
            try:
                denial_reason = self._prepare_execution(request, effect)
            except Exception as exc:
                reason = f"workspace preparation failed: {exc}"
                self._event_store.append(
                    ToolDenied(
                        run_id=request.run_id,
                        transaction_id=transaction_id,
                        tool_call_id=request.tool_call_id,
                        reason=reason,
                    )
                )
                self._event_store.append(
                    ToolFailed(
                        run_id=request.run_id,
                        transaction_id=transaction_id,
                        tool_call_id=request.tool_call_id,
                        reason=reason,
                    )
                )
                self._fail_run(request.run_id, reason)
                raise ToolExecutionAbortedError(reason) from exc
        if denial_reason is not None:
            self._event_store.append(
                ToolDenied(
                    run_id=request.run_id,
                    transaction_id=transaction_id,
                    tool_call_id=request.tool_call_id,
                    reason=denial_reason,
                )
            )
            self._event_store.append(
                ToolFailed(
                    run_id=request.run_id,
                    transaction_id=transaction_id,
                    tool_call_id=request.tool_call_id,
                    reason="policy denied",
                )
            )
            return ToolExecutionOutcome(result=_denied_result(denial_reason))

        if governed:
            self._event_store.append(
                ToolValidated(
                    run_id=request.run_id,
                    transaction_id=transaction_id,
                    tool_call_id=request.tool_call_id,
                )
            )
            self._event_store.append(
                ToolAuthorized(
                    run_id=request.run_id,
                    transaction_id=transaction_id,
                    tool_call_id=request.tool_call_id,
                )
            )

        if effect is ToolEffect.WORKSPACE_WRITE and self._checkpoint_creator is not None:
            if not governed:
                self._event_store.append(
                    ToolValidated(
                        run_id=request.run_id,
                        transaction_id=transaction_id,
                        tool_call_id=request.tool_call_id,
                    )
                )
                self._event_store.append(
                    ToolAuthorized(
                        run_id=request.run_id,
                        transaction_id=transaction_id,
                        tool_call_id=request.tool_call_id,
                    )
                )
            try:
                checkpoint_id = self._checkpoint_creator(request)
                if not checkpoint_id:
                    raise ValueError("checkpoint creator returned an empty ID")
                self._event_store.append(
                    ToolCheckpointed(
                        run_id=request.run_id,
                        transaction_id=transaction_id,
                        tool_call_id=request.tool_call_id,
                        checkpoint_id=checkpoint_id,
                    )
                )
            except Exception as exc:
                self._release_checkpoints(checkpoint_id)
                self._record_checkpoint_failure(
                    request=request,
                    transaction_id=transaction_id,
                    error=exc,
                )
                return ToolExecutionOutcome(result=_checkpoint_failed_result(exc))

        shell_workspace = (
            self.restart_workspace
            if request.tool_name in SHELL_COMMAND_TOOL_NAMES and request.server_name is None
            else None
        )
        target = (
            local_write_target(request.arguments, shell_workspace.path)
            if shell_workspace and checkpoint_id and not network_access
            else None
        )
        self._event_store.append(
            ToolExecutionStarted(
                run_id=request.run_id,
                transaction_id=transaction_id,
                tool_call_id=request.tool_call_id,
                local_write_target=target,
            )
        )
        try:
            with (
                network_access_scope(network_access),
                shell_process_scope(
                    shell_workspace.run_root if shell_workspace else None, transaction_id
                ),
            ):
                outcome = await call_next()
        except ToolExecutionUncertainError as exc:
            self._event_store.append(
                ToolExecutionFailed(
                    run_id=request.run_id,
                    transaction_id=transaction_id,
                    tool_call_id=request.tool_call_id,
                    error_type=type(exc).__name__,
                    message=str(exc),
                )
            )
            self._event_store.append(
                ToolFailed(
                    run_id=request.run_id,
                    transaction_id=transaction_id,
                    tool_call_id=request.tool_call_id,
                    reason="tool outcome is uncertain",
                )
            )
            self._fail_run(request.run_id, f"tool outcome uncertain: {exc}")
            retained = (
                self._recovery_controller.reset_failures()
                if self._recovery_controller is not None
                else ()
            )
            self._release_checkpoints(checkpoint_id, *retained)
            raise
        except Exception as exc:
            error_type = type(exc).__name__
            message = str(exc)
            self._event_store.append(
                ToolExecutionFailed(
                    run_id=request.run_id,
                    transaction_id=transaction_id,
                    tool_call_id=request.tool_call_id,
                    error_type=error_type,
                    message=message,
                )
            )
            self._event_store.append(
                ToolFailed(
                    run_id=request.run_id,
                    transaction_id=transaction_id,
                    tool_call_id=request.tool_call_id,
                    reason="tool execution raised an exception",
                )
            )
            self._release_checkpoints(checkpoint_id)
            return ToolExecutionOutcome(
                result=_execution_failed_result(error_type=error_type, message=message)
            )

        result = outcome.result
        serialized_result = serialize_tool_result(result)
        if self._run_budget is not None:
            self._run_budget.record_artifact_output(len(serialized_result))
        is_error = result.is_error
        self._event_store.append(
            ToolResultReceived(
                run_id=request.run_id,
                transaction_id=transaction_id,
                tool_call_id=request.tool_call_id,
                is_error=is_error,
            )
        )

        if shell_workspace:
            discard_shell_process(shell_workspace.run_root, transaction_id)
        reduced_result = result
        if self._result_reducer is not None:
            try:
                reduced_result = self._result_reducer(request, result, request.tool_call_id)
            except Exception:
                reduced_result = bounded_fallback_result(result, request.tool_call_id)

        if is_error:
            try:
                recovered_result = self._recover_failed_result(
                    request=request,
                    transaction_id=transaction_id,
                    effect=effect,
                    checkpoint_id=checkpoint_id,
                    result=reduced_result,
                    failure_result=result,
                )
            except ToolExecutionAbortedError as exc:
                self._event_store.append(
                    ToolFailed(
                        run_id=request.run_id,
                        transaction_id=transaction_id,
                        tool_call_id=request.tool_call_id,
                        reason=str(exc),
                    )
                )
                raise
            self._event_store.append(
                ToolFailed(
                    run_id=request.run_id,
                    transaction_id=transaction_id,
                    tool_call_id=request.tool_call_id,
                    reason="tool returned an error result",
                )
            )
            return ToolExecutionOutcome(result=recovered_result)
        else:
            self._event_store.append(
                ToolCommitted(
                    run_id=request.run_id,
                    transaction_id=transaction_id,
                    tool_call_id=request.tool_call_id,
                )
            )
        if effect is ToolEffect.WORKSPACE_WRITE and self._recovery_controller is not None:
            retained = self._recovery_controller.reset_failures()
            self._release_checkpoints(checkpoint_id, *retained)
        else:
            self._release_checkpoints(checkpoint_id)
        return ToolExecutionOutcome(result=reduced_result)

    async def __call__(
        self,
        request: ToolExecutionRequest,
        call_next: ToolCallNext,
        /,
    ) -> ToolExecutionOutcome:
        """Adapt the coordinator to the per-tool execution interceptor contract."""

        return await self.coordinate(request, call_next)

    def _classify_effect(self, request: ToolExecutionRequest) -> ToolEffect:
        try:
            effect = self._effect_classifier(request)
        except Exception:
            return ToolEffect.EXTERNAL_UNKNOWN
        return effect if isinstance(effect, ToolEffect) else ToolEffect.EXTERNAL_UNKNOWN

    def _recover_failed_result(
        self,
        *,
        request: ToolExecutionRequest,
        transaction_id: TransactionId,
        effect: ToolEffect,
        checkpoint_id: str | None,
        result: CallToolResult,
        failure_result: CallToolResult,
    ) -> CallToolResult:
        controller = self._recovery_controller
        if controller is None:
            self._release_checkpoints(checkpoint_id)
            return result
        decision = controller.decide(request, effect, failure_result, checkpoint_id)
        if decision.action is RecoveryAction.CONTINUE:
            if not decision.retain_checkpoint:
                self._release_checkpoints(checkpoint_id)
            return result
        if decision.action is RecoveryAction.ABORT:
            reason = (
                "budget exhausted: recovery attempts"
                if decision.budget_exhausted
                else f"recovery aborted: {decision.failure.kind.value}: {decision.failure.summary}"
            )
            self._release_checkpoints(checkpoint_id, *controller.reset_failures())
            self._fail_run(request.run_id, reason)
            raise ToolExecutionAbortedError(reason)

        if decision.action is RecoveryAction.REPLAN:
            self._release_checkpoints(checkpoint_id, *controller.reset_failures())
            return recovery_handoff_result(
                result,
                RecoveryHandoff(
                    workspace_version=None,
                    rolled_back=False,
                    reverted_files=(),
                    failed_hypothesis=decision.failure.summary,
                    evidence=(f"same failure observed {decision.failure_count} times",),
                    forbidden_repeat=(decision.failure.summary,),
                    required_next_step=(
                        "Files were not rolled back and may contain partial changes. "
                        "Inspect the current workspace, re-localize the cause, and try a different approach."
                    ),
                ),
            )

        restore = self._checkpoint_restorer
        restore_checkpoint = decision.checkpoint_id
        if restore is None or restore_checkpoint is None:
            return result
        self._event_store.append(
            ToolRollbackStarted(
                run_id=request.run_id,
                transaction_id=transaction_id,
                tool_call_id=request.tool_call_id,
                reason=f"repeated failure: {decision.failure.signature}",
            )
        )
        if self._run_event_store is not None:
            self._run_event_store.append(
                RunRecoveryStarted(
                    run_id=request.run_id,
                    failure_signature=decision.failure.signature,
                    checkpoint_id=restore_checkpoint,
                )
            )
        try:
            workspace_version = restore(restore_checkpoint)
        except Exception as exc:
            self._release_checkpoints(checkpoint_id, *controller.reset_failures())
            self._fail_run(request.run_id, f"workspace divergence: {exc}")
            raise ToolExecutionAbortedError(f"workspace divergence: {exc}") from exc
        self._event_store.append(
            ToolRolledBack(
                run_id=request.run_id,
                transaction_id=transaction_id,
                tool_call_id=request.tool_call_id,
                checkpoint_id=restore_checkpoint,
            )
        )
        if self._run_event_store is not None:
            self._run_event_store.append(
                RunRecovered(
                    run_id=request.run_id,
                    workspace_version=workspace_version,
                )
            )
        self._release_checkpoints(checkpoint_id, *controller.reset_failures())
        handoff = RecoveryHandoff(
            workspace_version=workspace_version,
            rolled_back=True,
            reverted_files=(),
            failed_hypothesis=decision.failure.summary,
            evidence=(f"same failure observed {decision.failure_count} times",),
            forbidden_repeat=(decision.failure.summary,),
            required_next_step="Re-localize the cause before making a different edit.",
        )
        return recovery_handoff_result(result, handoff)

    def _release_checkpoints(self, *checkpoint_ids: str | None) -> None:
        if self._checkpoint_releaser is None:
            return
        for checkpoint_id in dict.fromkeys(item for item in checkpoint_ids if item is not None):
            try:
                self._checkpoint_releaser(checkpoint_id)
            except (KeyError, OSError):
                # Cleanup failure may retain storage but must not change the tool outcome.
                continue

    def _fail_run(self, run_id: RunId, reason: str) -> None:
        if self._run_event_store is not None:
            self._run_event_store.append(RunFailed(run_id=run_id, reason=reason))

    def _record_checkpoint_failure(
        self,
        *,
        request: ToolExecutionRequest,
        transaction_id: TransactionId,
        error: Exception,
    ) -> None:
        try:
            self._event_store.append(
                ToolCheckpointFailed(
                    run_id=request.run_id,
                    transaction_id=transaction_id,
                    tool_call_id=request.tool_call_id,
                    error_type=type(error).__name__,
                    message=str(error),
                )
            )
            self._event_store.append(
                ToolFailed(
                    run_id=request.run_id,
                    transaction_id=transaction_id,
                    tool_call_id=request.tool_call_id,
                    reason="checkpoint failed",
                )
            )
        except Exception:
            # Checkpoint failure remains fail-closed even if its event cannot be persisted.
            return


def classify_tool_effect(tool_name: str) -> ToolEffect:
    """Classify the explicit first-phase local coding tool names."""

    return classify_local_tool_effect(tool_name)


def serialize_tool_result(result: CallToolResult) -> bytes:
    """Measure the received MCP result for output-budget accounting."""

    return result.model_dump_json(by_alias=True, exclude_none=True).encode("utf-8")


def _denied_result(reason: str) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=f"Tool execution denied: {reason}")],
        structured_content={"status": "denied", "reason": reason},
        is_error=True,
    )


def _execution_failed_result(*, error_type: str, message: str) -> CallToolResult:
    return CallToolResult(
        content=[
            TextContent(
                type="text",
                text=f"Tool execution failed ({error_type}): {message}",
            )
        ],
        structured_content={
            "status": "failed",
            "error_type": error_type,
            "message": message,
        },
        is_error=True,
    )


def _checkpoint_failed_result(error: Exception) -> CallToolResult:
    return CallToolResult(
        content=[
            TextContent(
                type="text",
                text=f"Tool execution stopped: checkpoint failed ({type(error).__name__}: {error})",
            )
        ],
        structured_content={
            "status": "checkpoint_failed",
            "error_type": type(error).__name__,
            "message": str(error),
        },
        is_error=True,
    )


def _budget_exhausted_result(
    dimensions: tuple[BudgetDimension, ...],
) -> CallToolResult:
    exhausted = [dimension.value for dimension in dimensions]
    return CallToolResult(
        content=[
            TextContent(
                type="text",
                text=f"Tool execution stopped: budget exhausted ({', '.join(exhausted)})",
            )
        ],
        structured_content={"status": "budget_exhausted", "dimensions": exhausted},
        is_error=True,
    )
