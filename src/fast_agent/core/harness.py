"""Headless, session-oriented harness API for fast-agent."""

from __future__ import annotations

import asyncio
import re
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar

from mcp_types import PromptMessage
from pydantic import BaseModel

from fast_agent.core.agent_instance_factory import (
    AgentInstanceFactory,
    CallableAgentInstanceFactory,
)
from fast_agent.core.exceptions import EnvironmentStartupError, PromptExitError
from fast_agent.core.harness_persistence import (
    CallbackHarnessSessionPersistence,
    FileHarnessSessionPersistence,
    HarnessSessionPersistence,
)
from fast_agent.core.live_session_registry import InMemoryLiveSessionRegistry
from fast_agent.core.run_lifecycle import FastAgentRunLifecycle, FastAgentRunLifecycleState
from fast_agent.core.shutdown import TUI_SHUTDOWN_TIMEOUT_SECONDS, ShutdownBudget
from fast_agent.tools.environment_registry import environment_name
from fast_agent.types import (
    AgentAuth,
    AgentRequest,
    AgentResponse,
    PromptMessageExtended,
    RequestParams,
)

if TYPE_CHECKING:
    from pathlib import Path
    from types import TracebackType

    from fast_agent.a2a.task_api import A2ATaskHandle
    from fast_agent.config import CompactionSettings
    from fast_agent.core.agent_app import AgentApp
    from fast_agent.core.fastagent import AgentInstance, FastAgent, RunRuntime, RunSettings
    from fast_agent.core.harness_app import HarnessApp
    from fast_agent.history.compaction import CompactionResult
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.mcp.tool_permission_handler import ToolPermissionHandler
    from fast_agent.session.session_manager import Session, SessionManager
    from fast_agent.tools.environment_registry import EnvironmentSelection
    from fast_agent.tools.execution_environment import ShellEnvironment, ShellExecutionResult
    from fast_agent.tools.local_shell_executor import LocalEnvironment
    from fast_agent.transactional.assembly import TransactionalRuntime
    from fast_agent.transactional.checkpoint.worktree import WorktreeManager
    from fast_agent.transactional.events import ToolProposed
    from fast_agent.transactional.restart import RestartJournal

ModelT = TypeVar("ModelT", bound=BaseModel)
ResultT = TypeVar("ResultT")
HARNESS_SESSION_ID_MAX_LENGTH = 128
HARNESS_SESSION_ID_PATTERN = re.compile(
    rf"^[A-Za-z0-9](?:[A-Za-z0-9_-]{{0,{HARNESS_SESSION_ID_MAX_LENGTH - 2}}}[A-Za-z0-9])?$"
)
MessageParam: TypeAlias = (
    str
    | PromptMessage
    | PromptMessageExtended
    | Sequence[str | PromptMessage | PromptMessageExtended]
)


@dataclass(slots=True)
class _HarnessSessionRecord:
    session_id: str
    default_agent_name: str | None
    instance: AgentInstance
    transactional_runtime: TransactionalRuntime | None = None
    session: HarnessSession | None = None
    persistence_handle: object | None = None
    active_operation: str | None = None
    closed: bool = False


class HarnessSession:
    """A stable conversation session backed by one owned ``AgentInstance``."""

    def __init__(self, manager: HarnessSessions, record: _HarnessSessionRecord) -> None:
        self._manager = manager
        self._record = record

    @property
    def id(self) -> str:
        """Normalized session ID."""
        return self._record.session_id

    @property
    def default_agent_name(self) -> str | None:
        """Default agent used when calls omit ``agent_name``."""
        return self._record.default_agent_name

    @property
    def agent_app(self) -> "AgentApp":
        """AgentApp owned by this session."""
        return self._record.instance.app

    @property
    def transactional_runtime(self) -> "TransactionalRuntime | None":
        """Transactional resources owned by this session, when enabled."""
        return self._record.transactional_runtime

    @property
    def session_manager(self) -> "SessionManager | None":
        """Persisted session manager when this session has file-backed state."""
        from fast_agent.session.session_manager import Session

        handle = self._record.persistence_handle
        if isinstance(handle, Session):
            return handle.manager
        return None

    async def send(
        self,
        message: MessageParam,
        *,
        agent_name: str | None = None,
        request_params: RequestParams | None = None,
    ) -> str:
        """Send a message and return assistant text."""
        from fast_agent.commands.shared_command_intents import CHECKPOINT_COMMANDS
        from fast_agent.commands.verification_retry import parse_verification_retry

        if isinstance(message, str):
            parts = message.strip().split(maxsplit=1)
            if parts and parts[0] in CHECKPOINT_COMMANDS:
                args = message.split()
                expected = 1 if parts[0] == "/tx-checkpoints" else 2
                if len(args) != expected:
                    raise ValueError(f"Usage: {parts[0]}" + (" <id>" if expected == 2 else ""))
                return await self._checkpoint_command(
                    args[0], args[1] if expected == 2 else None, agent_name
                )
            if parts and parts[0] in {"/tx-resume", "/tx-force-apply"}:
                if parts[0] == "/tx-force-apply" and len(parts) != 1:
                    raise ValueError("Usage: /tx-force-apply")
                return await self._continue_candidate(
                    force=parts[0] == "/tx-force-apply",
                    message=parts[1] if len(parts) == 2 else "",
                    agent_name=agent_name,
                    request_params=request_params,
                )
            command = parse_verification_retry(message)
            if command is not None:
                return await self.retry_verification(
                    command, agent_name=agent_name, request_params=request_params
                )
        previous_runtime = self._record.transactional_runtime
        agent = await self._begin_operation("send", agent_name)
        if (
            previous_runtime is not None
            and previous_runtime is not self._record.transactional_runtime
            and isinstance(message, str)
        ):
            message = (
                "[New task: the candidate workspace was reset from the current user workspace. "
                "Previous candidate edits were discarded. Read files again before editing.]\n"
                + message
            )
        try:
            return await self._send_turn(agent, message, request_params)
        finally:
            await self._end_operation("send")

    async def _send_turn(
        self, agent: AgentProtocol, message: MessageParam, request_params: RequestParams | None
    ) -> str:
        async def execute(prompt: MessageParam = message) -> str:
            result = await agent.send(prompt, request_params)
            await self._finish_agent_call(agent)
            return result

        runtime = self.transactional_runtime
        journal = runtime.restart if runtime else None
        if runtime is None or journal is None:
            return await self._call_agent_once(execute, execute)
        task = message.all_text() if isinstance(message, PromptMessageExtended) else message
        if not isinstance(task, str) or not task.strip():
            return await self._call_agent_once(execute, execute)
        journal.begin(runtime, agent.name, journal.saved.task if journal.saved else task)
        try:
            return await self._call_agent_once(execute, execute)
        finally:
            journal.finish()

    async def resume_interrupted(
        self,
        *,
        agent_name: str | None = None,
        confirm_review: Callable[[str], Awaitable[bool]] | None = None,
    ) -> str | None:
        """Continue a crash-interrupted CLI turn once, after session hydration."""
        from fast_agent.transactional.run_events import RunState

        runtime = self.transactional_runtime
        if runtime is None or runtime.restart is None or runtime.restart.saved is None:
            return None
        saved = runtime.restart.saved
        if agent_name is not None and agent_name != saved.agent:
            raise EnvironmentStartupError(f"Interrupted task requires agent '{saved.agent}'")
        if runtime.controller and runtime.controller.state in {
            RunState.PROMOTED,
            RunState.ABANDONED,
        }:
            runtime.restart.finish()
            return None
        runtime.restart.confirm_review = confirm_review
        return await self._continue_candidate(
            force=False,
            message=saved.task,
            agent_name=saved.agent,
            request_params=None,
            automatic=True,
        )

    async def _checkpoint_command(
        self,
        command: str,
        checkpoint_id: str | None,
        agent_name: str | None,
    ) -> str:
        from fast_agent.agents.llm_decorator import LlmDecorator
        from fast_agent.agents.mcp_agent import McpAgent
        from fast_agent.mcp.prompt import Prompt
        from fast_agent.transactional.recovery.interruption import acknowledge_review
        from fast_agent.transactional.run_events import RunState

        await self._begin_operation("checkpoint", agent_name)
        try:
            runtime = self._record.transactional_runtime
            if runtime is None or runtime.workspace_state is None or runtime.controller is None:
                raise ValueError("Checkpoint commands require a Full transactional session")
            workspace = runtime.workspace_state
            if not workspace.checkpoint_enabled:
                return "Checkpoints are disabled for this session."
            if command == "/tx-checkpoints":
                return (
                    "\n".join(
                        f"{key}  {label}" for key, label in workspace.checkpoint_labels.items()
                    )
                    or "No retained tool checkpoints."
                )
            assert checkpoint_id is not None
            checkpoint = workspace.require_checkpoint(checkpoint_id)
            if command == "/tx-rewind" and runtime.controller.state in {
                RunState.PROMOTED,
                RunState.ABANDONED,
            }:
                raise ValueError("Cannot rewind an applied or abandoned task; start a new task")
            if command == "/tx-diff":
                assert workspace.checkpoint_manager is not None
                return workspace.checkpoint_manager.diff(checkpoint)
            if runtime.restart and runtime.restart.pending:
                await acknowledge_review(
                    runtime, f"Overwrite Worktree files with checkpoint {checkpoint_id}"
                )
            runtime.controller.require_stopped_tools()
            for current in self._record.instance.agents.values():
                if isinstance(current, McpAgent) and current.shell_runtime is not None:
                    await current.shell_runtime.require_idle_workspace()
                    await current.shell_runtime.close()
            # Record the context invalidation before restoring, including partial restore failures.
            notice = Prompt.user(
                f"[User requested rewind to checkpoint {checkpoint_id}. Previous tool results "
                "and verification may be stale. Read the current files before continuing.]"
            )
            for current in self._record.instance.agents.values():
                if isinstance(current, LlmDecorator):
                    current.load_message_history([*current.message_history, notice])
                    await self._save_persisted_history(current)
            runtime.controller.rewind(checkpoint_id, workspace.restore_checkpoint)
            runtime.coordinator.reset_recovery()
            return f"Restored {checkpoint_id} in the Worktree. Suspended; use /tx-resume [instruction]."
        finally:
            await self._end_operation("checkpoint")

    async def _continue_candidate(
        self,
        *,
        force: bool,
        message: str,
        agent_name: str | None,
        request_params: RequestParams | None,
        automatic: bool = False,
    ) -> str:
        from fast_agent.agents.mcp_agent import McpAgent
        from fast_agent.transactional.recovery.interruption import (
            acknowledge_review,
            inspect_interruption,
            reconcile_restart,
            suspend_for_review,
        )

        agent = await self._begin_operation("continue_candidate", agent_name)
        try:
            runtime = self._record.transactional_runtime
            if runtime is None or runtime.controller is None or runtime.workspace_state is None:
                raise ValueError("This session has no transactional candidate")
            saved = runtime.restart.saved if runtime.restart else None
            if saved is not None and agent.name != saved.agent:
                raise ValueError(f"Interrupted task requires agent '{saved.agent}'")
            if saved is not None and force:
                raise RuntimeError(
                    "Cannot use /tx-force-apply before resolving the interrupted task"
                )
            if runtime.worktree is None and not automatic and saved is None:
                raise ValueError("This session has no candidate Worktree")
            for current in self._record.instance.agents.values():
                if isinstance(current, McpAgent) and current.shell_runtime is not None:
                    try:
                        await current.shell_runtime.require_idle_workspace()
                    except RuntimeError as exc:
                        if automatic and saved:
                            return suspend_for_review(runtime, str(exc))
                        raise
                    await current.shell_runtime.close()
            if saved is not None:
                if automatic:
                    inspection = inspect_interruption(runtime)
                    # Close any unanswered batch before a retry, review or the next model turn.
                    if isinstance(agent, McpAgent) and agent.message_history:
                        recovered = inspection.missing_results(agent.message_history[-1])
                        if recovered is not None:
                            agent.load_message_history([*agent.message_history, recovered])
                            await self._save_persisted_history(agent)
                    try:
                        note, retry = reconcile_restart(runtime, inspection)
                        if retry is not None:
                            await self._retry_interrupted_read(runtime, agent, retry)
                    except (ValueError, RuntimeError, OSError) as exc:
                        return suspend_for_review(runtime, str(exc))
                    message = inspection.handoff(saved.task, note)
                else:
                    inspection = await acknowledge_review(runtime, "Resume the interrupted task")
                    if message:
                        # Persist new user constraints before RunResumed, without accumulating
                        # generated recovery prompts on repeated crashes.
                        assert runtime.restart is not None
                        runtime.restart.begin(
                            runtime, saved.agent, saved.task + "\nOperator instruction: " + message
                        )
                        saved = runtime.restart.saved
                        assert saved is not None
                    message = inspection.handoff(
                        saved.task,
                        "The operator reviewed the interruption. Verify any external effects before retrying.",
                    )
            runtime.controller.require_stopped_tools()
            if force:
                runtime.controller.force_apply(runtime.workspace_state.promoter().force_apply)
                return "Candidate applied to the source workspace, replacing concurrent changes."
            runtime.controller.resume(automatic=automatic)
            runtime.coordinator.reset_recovery()
            return await self._send_turn(
                agent, message or "Continue repairing the retained candidate.", request_params
            )
        finally:
            await self._end_operation("continue_candidate")

    async def _retry_interrupted_read(
        self, runtime: TransactionalRuntime, agent: AgentProtocol, original: ToolProposed
    ) -> None:
        """Run one new local transaction, preserving the output as a tool result."""
        from uuid import uuid4

        from mcp.types import CallToolRequest, CallToolRequestParams

        from fast_agent.agents.mcp_agent import McpAgent
        from fast_agent.mcp.prompt import Prompt
        from fast_agent.transactional.execution import (
            ToolExecutionRequest,
            execute_with_interceptor,
        )
        from fast_agent.transactional.models import ToolCallId
        from fast_agent.transactional.run_events import RunState
        from fast_agent.types.llm_stop_reason import LlmStopReason

        if not isinstance(agent, McpAgent):
            raise ValueError("The original local Shell agent is unavailable")
        shell = agent.shell_runtime
        name, args = original.tool_name, original.arguments
        if shell is None or not shell.owns_tool(name):
            raise ValueError("The original local Shell tool is unavailable")
        call_id = ToolCallId(f"restart-read-{uuid4().hex}")
        outcome = await execute_with_interceptor(
            ToolExecutionRequest(runtime.run_id, call_id, name, args),
            lambda: shell.call_tool(name, args, call_id),
            runtime.coordinator,
        )
        if runtime.controller and runtime.controller.state is RunState.FAILED:
            raise RuntimeError("Interrupted read could not be retried within the remaining budget")
        request = Prompt.assistant(
            "Retry interrupted read",
            stop_reason=LlmStopReason.TOOL_USE,
            tool_calls={
                call_id: CallToolRequest(
                    method="tools/call", params=CallToolRequestParams(name=name, arguments=args)
                )
            },
        )
        result = PromptMessageExtended(role="user", tool_results={call_id: outcome.result})
        agent.load_message_history([*agent.message_history, request, result])
        await self._save_persisted_history(agent)

    async def retry_verification(
        self,
        command: str,
        *,
        agent_name: str | None = None,
        request_params: RequestParams | None = None,
    ) -> str:
        """Retry a blocked verification on its existing candidate, without renewing the Run."""
        agent = await self._begin_operation("retry_verification", agent_name)
        try:
            runtime = self._record.transactional_runtime
            if runtime is None or runtime.controller is None:
                raise ValueError("Verification retry requires a transactional Run")

            async def repair(evidence: str) -> str:
                result = await agent.send(evidence, request_params)
                await self._finish_agent_call(agent)
                return result

            return await runtime.controller.retry_verification(command, repair)
        finally:
            await self._end_operation("retry_verification")

    async def generate(
        self,
        messages: MessageParam,
        *,
        agent_name: str | None = None,
        request_params: RequestParams | None = None,
    ) -> PromptMessageExtended:
        """Generate a message and return the full assistant message."""
        agent = await self._begin_operation("generate", agent_name)
        try:

            async def execute() -> PromptMessageExtended:
                result = await agent.generate(messages, request_params)
                await self._finish_agent_call(agent)
                return result

            async def retry(evidence: str) -> PromptMessageExtended:
                result = await agent.generate(evidence, request_params)
                await self._finish_agent_call(agent)
                return result

            return await self._call_agent_once(execute, retry)
        finally:
            await self._end_operation("generate")

    async def invoke(self, request: AgentRequest) -> AgentResponse:
        """Invoke the session's target agent using an AgentRequest envelope."""
        with _agent_auth_context(request.auth):
            message = await self.generate(
                request.message,
                agent_name=request.agent,
                request_params=request.params,
            )
        return AgentResponse(message=message, metadata=dict(request.metadata))

    async def structured(
        self,
        messages: MessageParam,
        model: type[ModelT],
        *,
        agent_name: str | None = None,
        request_params: RequestParams | None = None,
    ) -> tuple[ModelT | None, PromptMessageExtended]:
        """Generate structured output parsed as a Pydantic model."""
        agent = await self._begin_operation("structured", agent_name)
        try:

            async def execute() -> tuple[ModelT | None, PromptMessageExtended]:
                result = await agent.structured(messages, model, request_params)
                await self._finish_agent_call(agent)
                return result

            async def retry(evidence: str) -> tuple[ModelT | None, PromptMessageExtended]:
                result = await agent.structured(evidence, model, request_params)
                await self._finish_agent_call(agent)
                return result

            return await self._call_agent_once(execute, retry)
        finally:
            await self._end_operation("structured")

    async def structured_schema(
        self,
        messages: MessageParam,
        schema: dict[str, Any],
        *,
        agent_name: str | None = None,
        request_params: RequestParams | None = None,
    ) -> tuple[Any | None, PromptMessageExtended]:
        """Generate structured JSON validated against a raw schema."""
        agent = await self._begin_operation("structured_schema", agent_name)
        try:

            async def execute() -> tuple[Any | None, PromptMessageExtended]:
                result = await agent.structured_schema(messages, schema, request_params)
                await self._finish_agent_call(agent)
                return result

            async def retry(evidence: str) -> tuple[Any | None, PromptMessageExtended]:
                result = await agent.structured_schema(evidence, schema, request_params)
                await self._finish_agent_call(agent)
                return result

            return await self._call_agent_once(execute, retry)
        finally:
            await self._end_operation("structured_schema")

    async def clear(
        self,
        *,
        agent_name: str | None = None,
        clear_prompts: bool = False,
    ) -> None:
        """Clear conversation state for the resolved target agent."""
        agent = await self._begin_operation("clear", agent_name)
        try:
            agent.clear(clear_prompts=clear_prompts)
            await self._save_persisted_history(agent)
        finally:
            await self._end_operation("clear")

    async def compact(
        self,
        *,
        agent_name: str | None = None,
        instructions: str | None = None,
    ) -> "CompactionResult":
        """Compact the resolved agent's history into a checkpoint summary.

        Mirrors the ``/compact`` command: summarizes older turns via the agent's
        own model, keeps recent turns verbatim, and persists the compacted
        history. Honors ``compaction.keep_turns`` and ``compaction.prompt`` from
        config. ``instructions`` adds one-off focus for this summary.

        Raises ``CompactionSkipped`` when there is nothing worth compacting and
        ``CompactionError`` when the summarization call fails (history is left
        untouched in both cases).
        """
        from typing import cast

        from fast_agent.history.compaction import (
            CompactableAgent,
            compact_conversation,
        )

        agent = await self._begin_operation("compact", agent_name)
        try:
            result = await compact_conversation(
                cast("CompactableAgent", agent),
                settings=self._compaction_settings(agent),
                instructions=instructions,
            )
            await self._save_persisted_history(agent)
            return result
        finally:
            await self._end_operation("compact")

    async def shell(
        self,
        command: str,
        *,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> ShellExecutionResult:
        """Run a shell command for this session without adding it to chat history."""
        await self._begin_session_operation("shell")
        try:
            return await self._manager._execute_shell(
                command,
                cwd=cwd,
                env=env,
                timeout=timeout,
            )
        finally:
            await self._end_operation("shell")

    async def delete(self) -> None:
        """Delete this session and dispose its owned instance."""
        await self._manager.delete(self.id)

    async def _call_agent_once(
        self,
        call: Callable[[], Awaitable[ResultT]],
        retry: Callable[[str], Awaitable[ResultT]] | None = None,
    ) -> ResultT:
        runtime = self._record.transactional_runtime
        if runtime is None or runtime.controller is None:
            return await call()
        if retry is None:
            return await runtime.controller.call_agent_once(call)
        return await runtime.controller.call_agent_until_verified(call, retry)

    async def _begin_operation(
        self,
        operation: str,
        agent_name: str | None,
    ) -> AgentProtocol:
        await self._begin_session_operation(operation)
        try:
            if operation in {"send", "generate", "structured", "structured_schema"}:
                renew = self._manager._renew_transactional_run
                if renew is not None:
                    await renew(self._record)
            return self._resolve_agent(agent_name)
        except BaseException:
            await self._end_operation(operation)
            raise

    async def _begin_session_operation(self, operation: str) -> None:
        async with self._manager._lock:
            self._raise_if_closed()
            if self._manager._closing:
                raise RuntimeError("Harness sessions are closing.")
            if self._record.active_operation is not None:
                raise RuntimeError(
                    f"Session '{self.id}' is already running {self._record.active_operation}; "
                    "start another session for parallel conversation branches."
                )
            self._record.active_operation = operation

    async def _end_operation(self, operation: str) -> None:
        async with self._manager._lock:
            if self._record.active_operation == operation:
                self._record.active_operation = None

    def _resolve_agent(self, agent_name: str | None) -> AgentProtocol:
        target_name = agent_name or self.default_agent_name
        resolved_name = self._record.instance.app.resolve_target_agent_name(target_name)
        if resolved_name is None:
            raise ValueError("No agents provided!")
        agent = self._record.instance.app.get_agent(resolved_name)
        if agent is None:
            raise ValueError(f"Agent '{resolved_name}' not found")
        return agent

    def _raise_if_closed(self) -> None:
        if self._record.closed:
            raise RuntimeError(f"Session '{self.id}' is closed.")

    def _compaction_settings(self, agent: AgentProtocol) -> "CompactionSettings":
        from fast_agent.config import CompactionSettings

        context = getattr(agent, "context", None)
        config = context.config if context is not None else None
        if config is not None and config.compaction is not None:
            return config.compaction
        return CompactionSettings()

    async def _finish_agent_call(self, agent: AgentProtocol) -> None:
        from fast_agent.agents.mcp_agent import McpAgent
        from fast_agent.transactional.run_controller import TransactionalRunTerminatedError
        from fast_agent.types.llm_stop_reason import LlmStopReason

        runtime = self._record.transactional_runtime
        if runtime is not None and runtime.controller is not None and isinstance(agent, McpAgent):
            if not agent.last_turn_messages or agent.last_turn_messages[-1].stop_reason not in {
                LlmStopReason.END_TURN,
                LlmStopReason.STOP_SEQUENCE,
            }:
                raise TransactionalRunTerminatedError(
                    "Agent did not complete normally; workspace promotion was not attempted"
                )
        await self._save_persisted_history(agent)

    async def _save_persisted_history(self, agent: AgentProtocol) -> None:
        persistence_handle = self._record.persistence_handle
        persistence = self._manager._persistence
        if persistence_handle is None or persistence is None:
            return
        from fast_agent.session.session_manager import Session

        if isinstance(persistence_handle, Session):
            manager = persistence_handle.manager
            current_session = manager.current_session if manager is not None else None
            if current_session is not None and current_session is not persistence_handle:
                persistence_handle = current_session
                self._record.persistence_handle = current_session
        await persistence.save(
            persistence_handle,
            agent,
            agent_registry=self._record.instance.agents,
        )


class HarnessSessions:
    """Manager for in-memory harness sessions."""

    def __init__(
        self,
        *,
        instance_factory: AgentInstanceFactory | None = None,
        create_instance: Callable[[], Awaitable[AgentInstance]] | None = None,
        dispose_instance: Callable[[AgentInstance], Awaitable[None]] | None = None,
        persistence: HarnessSessionPersistence | None = None,
        create_persisted_session: Callable[
            [str, AgentInstance, str | None],
            Awaitable[tuple[SessionManager, Session] | None],
        ]
        | None = None,
        delete_persisted_session: Callable[[str], Awaitable[None]] | None = None,
        shell_environment: ShellEnvironment | None = None,
        validate_instance: Callable[[AgentInstance], None] | None = None,
        create_session_instance: Callable[[str, str | None], Awaitable[AgentInstance]]
        | None = None,
        transactional_runtime_for_instance: Callable[[AgentInstance], TransactionalRuntime | None]
        | None = None,
        renew_transactional_run: Callable[[_HarnessSessionRecord], Awaitable[None]] | None = None,
    ) -> None:
        instance_factory = _resolve_instance_factory(
            instance_factory=instance_factory,
            create_instance=create_instance,
            dispose_instance=dispose_instance,
        )
        self._persistence = _resolve_persistence(
            persistence=persistence,
            create_persisted_session=create_persisted_session,
            delete_persisted_session=delete_persisted_session,
        )
        self._shell_environment = shell_environment
        self._validate_instance = validate_instance
        self._transactional_runtime_for_instance = transactional_runtime_for_instance
        self._renew_transactional_run = renew_transactional_run
        self._registry: InMemoryLiveSessionRegistry[_HarnessSessionRecord, str | None] = (
            InMemoryLiveSessionRegistry(
                instance_factory=instance_factory,
                create_instance=create_session_instance,
                create_record=self._create_record,
                record_instance=lambda record: record.instance,
                close_record=self._close_record,
            )
        )
        self._lock = self._registry.lock
        self._closing = False

    async def get(self, session_id: str | None = None) -> HarnessSession:
        """Return an existing session."""
        normalized_id = _normalize_session_id(session_id)
        record = await self._registry.get(normalized_id, guard=self._raise_if_closing)
        return _session_from_record(record)

    async def create(
        self,
        session_id: str | None = None,
        *,
        agent_name: str | None = None,
    ) -> HarnessSession:
        """Create a new session and its owned ``AgentInstance``."""
        normalized_id = _normalize_session_id(session_id)
        record = await self._registry.create(
            normalized_id,
            context=agent_name,
            guard=self._raise_if_closing,
        )
        return _session_from_record(record)

    async def get_or_create(
        self,
        session_id: str | None = None,
        *,
        agent_name: str | None = None,
    ) -> HarnessSession:
        """Return an existing session or create one."""
        normalized_id = _normalize_session_id(session_id)
        record = await self._registry.get_or_create(
            normalized_id,
            context=agent_name,
            guard=self._raise_if_closing,
        )
        return _session_from_record(record)

    async def delete(self, session_id: str | None = None) -> None:
        """Delete a session if present; deleting a missing session is a no-op."""
        normalized_id = _normalize_session_id(session_id)
        record = await self._registry.delete(
            normalized_id,
            before_delete=self._raise_if_active,
            after_dispose=self._delete_persisted_record,
        )
        if record is None:
            return

    async def _delete_persisted_record(self, record: _HarnessSessionRecord) -> None:
        if self._persistence is None:
            return
        deleted = await self._persistence.delete_owned(record.session_id, record.persistence_handle)
        if not deleted:
            raise RuntimeError(f"Persisted session '{record.session_id}' could not be deleted.")
        record.persistence_handle = None

    async def _execute_shell(
        self,
        command: str,
        *,
        cwd: str | Path | None,
        env: Mapping[str, str] | None,
        timeout: float | None,
    ) -> ShellExecutionResult:
        if self._shell_environment is None:
            raise RuntimeError("Harness shell environment is not configured.")
        from fast_agent.tools.execution_environment import execute_shell

        return await execute_shell(
            self._shell_environment,
            command,
            cwd=cwd,
            env=env,
            timeout=timeout,
        )

    async def _close_all(self) -> None:
        async with self._lock:
            self._closing = True
        while any(record.active_operation is not None for record in await self._registry.records()):
            await asyncio.sleep(0)
        await self._registry.close_all()

    async def close_all(self) -> None:
        """Close all live harness sessions and dispose their instances."""
        await self._close_all()

    def _raise_if_closing(self) -> None:
        if self._closing:
            raise RuntimeError("Harness sessions are closing.")

    async def _create_record(
        self,
        session_id: str,
        instance: AgentInstance,
        default_agent_name: str | None,
    ) -> _HarnessSessionRecord:
        record = _HarnessSessionRecord(
            session_id=session_id,
            default_agent_name=default_agent_name,
            instance=instance,
            transactional_runtime=(
                self._transactional_runtime_for_instance(instance)
                if self._transactional_runtime_for_instance is not None
                else None
            ),
        )
        session = HarnessSession(self, record)
        record.session = session
        try:
            if default_agent_name is not None:
                session._resolve_agent(default_agent_name)

            if self._persistence is not None:
                record.persistence_handle = await self._persistence.create_or_load(
                    session_id,
                    instance,
                    default_agent_name,
                )
            if self._validate_instance is not None:
                self._validate_instance(instance)
            return record
        except Exception:
            self._close_record(record)
            raise

    @staticmethod
    def _close_record(record: _HarnessSessionRecord) -> None:
        record.closed = True
        persistence_handle = record.persistence_handle
        if persistence_handle is None:
            return
        from fast_agent.session.session_manager import Session

        if isinstance(persistence_handle, Session):
            manager = persistence_handle.manager
            runtime = record.transactional_runtime
            if runtime is None or runtime.restart is None or not runtime.restart.pending:
                persistence_handle.delete_if_empty()
            if manager is not None:
                manager.release_session(persistence_handle.info.name)

    @staticmethod
    def _raise_if_active(record: _HarnessSessionRecord) -> None:
        operation = record.active_operation
        if operation is not None:
            raise RuntimeError(
                f"Session '{record.session_id}' is running {operation}; wait before deleting it."
            )


class AgentHarness:
    """Async context manager for headless fast-agent sessions."""

    def __init__(
        self,
        fast_agent: FastAgent,
        *,
        model: str | None = None,
        environment: EnvironmentSelection = None,
    ) -> None:
        self._fast_agent = fast_agent
        self._model = model
        self._environment_selection = environment
        self._sessions: HarnessSessions | None = None
        self._runtime: RunRuntime | None = None
        self._settings: RunSettings | None = None
        self._lifecycle: FastAgentRunLifecycle | None = None
        self._lifecycle_state: FastAgentRunLifecycleState | None = None
        self._shell_environment: ShellEnvironment | None = None
        self._local_environment: LocalEnvironment | None = None
        self._transactional_resources: dict[
            int, tuple[TransactionalRuntime, WorktreeManager | None]
        ] = {}
        self._transactional_permission_handler: ToolPermissionHandler | None = None
        self._transactional_restart = False

    @property
    def sessions(self) -> HarnessSessions:
        """Session manager for this harness."""
        if self._sessions is None:
            raise RuntimeError("Harness is not running.")
        return self._sessions

    @property
    def environment(self) -> ShellEnvironment:
        """Shell environment used by this harness."""
        if self._shell_environment is None:
            raise RuntimeError("Harness is not running.")
        return self._shell_environment

    @property
    def local(self) -> LocalEnvironment:
        """Host-side local environment available to harness code."""
        if self._local_environment is None:
            raise RuntimeError("Harness is not running.")
        return self._local_environment

    async def __aenter__(self) -> AgentHarness:
        self._lifecycle = FastAgentRunLifecycle(self._fast_agent)
        try:
            self._lifecycle_state = await self._lifecycle.enter(
                model_override=self._model,
                force_headless=True,
                before_apply_skills=self._load_environment_agent_cards,
            )
            self._settings = self._lifecycle_state.settings
            self._runtime = self._lifecycle_state.runtime
            self._runtime.shell_environment = self._fast_agent.environments.resolve(
                self._environment_selection
            )
            self._shell_environment = self._runtime.shell_environment
            if self._runtime.global_prompt_context is not None:
                from fast_agent.core.prompt_templates import refresh_execution_environment_context

                refresh_execution_environment_context(
                    self._runtime.global_prompt_context,
                    self._shell_environment,
                )
            self._local_environment = self._build_local_environment()
            from fast_agent.core.environment_lifecycle import open_environment_with_progress
            from fast_agent.core.logging.logger import get_logger

            await open_environment_with_progress(
                self._shell_environment,
                logger=get_logger(__name__),
            )
            await self._fast_agent._apply_environment_skills(self._shell_environment)
            if self._runtime.global_prompt_context is not None:
                self._fast_agent._refresh_prompt_context_skills(self._runtime.global_prompt_context)
            await self._local_environment.open()
            self._sessions = HarnessSessions(
                instance_factory=CallableAgentInstanceFactory(
                    create=self._create_instance,
                    dispose=self._dispose_instance,
                ),
                persistence=self._harness_persistence(),
                shell_environment=self._shell_environment,
                validate_instance=(
                    None
                    if self._runtime.is_acp_server_mode
                    else self._validate_instance_provider_state
                ),
                create_session_instance=self._create_session_instance,
                transactional_runtime_for_instance=self._transactional_runtime_for_instance,
                renew_transactional_run=self._renew_transactional_run,
            )
            return self
        except Exception:
            await self.__aexit__(*sys.exc_info())
            raise

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        shutdown_budget = (
            ShutdownBudget(TUI_SHUTDOWN_TIMEOUT_SECONDS, reason="interactive_exit")
            if isinstance(exc, PromptExitError)
            else None
        )

        if self._sessions is not None:

            async def close_sessions() -> None:
                assert self._sessions is not None
                await self._sessions._close_all()

            if shutdown_budget is None:
                await close_sessions()
            else:
                await shutdown_budget.run("harness.sessions", close_sessions)
            self._sessions = None

        if self._runtime is not None:

            async def close_runtime() -> None:
                assert self._runtime is not None
                for instance in list(self._runtime.managed_instances):
                    with suppress(Exception):
                        await self._dispose_instance(instance)
                if (
                    self._shell_environment is not None
                    and environment_name(self._shell_environment) is not None
                ):
                    with suppress(Exception):
                        await self._shell_environment.close()
                if self._local_environment is not None:
                    with suppress(Exception):
                        await self._local_environment.close()

            if shutdown_budget is None:
                await close_runtime()
            else:
                await shutdown_budget.run("harness.runtime", close_runtime)
            self._runtime = None
            self._shell_environment = None
            self._local_environment = None

        if self._lifecycle is not None and self._lifecycle_state is not None:
            await self._lifecycle.exit(
                self._lifecycle_state,
                None,
                {},
                had_error=exc_type is not None,
                shutdown_budget=shutdown_budget,
                exc_type=exc_type,
                exc=exc,
                traceback=traceback,
            )
            self._lifecycle_state = None
            self._lifecycle = None
            self._settings = None

        if shutdown_budget is not None:
            shutdown_budget.complete()

    async def session(
        self,
        session_id: str | None = None,
        *,
        agent_name: str | None = None,
    ) -> HarnessSession:
        """Return an existing session or create it."""
        return await self.sessions.get_or_create(session_id, agent_name=agent_name)

    def app(self, *, entrypoint: str | None = None) -> "HarnessApp":
        """Return the configured harness app for this running harness."""
        from fast_agent.core.harness_app import load_harness_app

        return load_harness_app(
            session_provider=self,
            settings=self._fast_agent.context.config,
            entrypoint=entrypoint,
        )

    def set_transactional_permission_handler(
        self,
        handler: ToolPermissionHandler,
    ) -> None:
        """Set the permission handler used by subsequently created transactional sessions."""
        if self._transactional_resources:
            raise RuntimeError("Transactional sessions already exist for this harness")
        self._transactional_permission_handler = handler

    def enable_transactional_restart(self) -> None:
        """Enable crash recovery for persisted interactive CLI sessions."""
        self._transactional_restart = True

    @contextmanager
    def request_context(
        self,
        request: AgentRequest | None = None,
        *,
        auth: AgentAuth | None = None,
        bearer_token: str | None = None,
    ):
        """Set request-scoped auth for provider and MCP pass-through calls."""
        resolved_auth = auth if auth is not None else request.auth if request is not None else None
        if bearer_token is not None:
            resolved_auth = AgentAuth.bearer(bearer_token)
        with _agent_auth_context(resolved_auth):
            yield

    async def invoke(self, request: AgentRequest) -> AgentResponse:
        """Invoke an agent through the harness session manager."""
        session = await self.session(request.session_id, agent_name=request.agent)
        return await session.invoke(request)

    async def shell(
        self,
        command: str,
        *,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> ShellExecutionResult:
        """Run a shell command and return structured stdout/stderr/exit code."""
        from fast_agent.tools.execution_environment import execute_shell

        return await execute_shell(
            self.environment,
            command,
            cwd=cwd,
            env=env,
            timeout=timeout,
        )

    def _build_local_environment(self) -> LocalEnvironment:
        from fast_agent.core.logging.logger import get_logger
        from fast_agent.tools.local_shell_executor import LocalEnvironment

        settings = self._fast_agent.context.config
        shell_settings = settings.shell_execution if settings is not None else None
        return LocalEnvironment(
            logger=get_logger(__name__),
            timeout_seconds=shell_settings.timeout_seconds if shell_settings is not None else 90,
            warning_interval_seconds=(
                shell_settings.warning_interval_seconds if shell_settings is not None else 30
            ),
            working_directory=self._fast_agent.workspace_root,
            config=settings,
        )

    async def start_task(self, message: str = "fast-agent is working") -> A2ATaskHandle:
        """Publish an A2A task working update when the harness is used inside A2A serving."""
        from fast_agent.a2a.task_api import start_task

        return await start_task(message)

    async def return_artifact(
        self,
        text: str,
        *,
        name: str = "response",
        artifact_id: str | None = None,
        append: bool = False,
        last_chunk: bool = True,
    ) -> A2ATaskHandle:
        """Publish an A2A task artifact when the harness is used inside A2A serving."""
        from fast_agent.a2a.task_api import return_artifact

        return await return_artifact(
            text,
            name=name,
            artifact_id=artifact_id,
            append=append,
            last_chunk=last_chunk,
        )

    async def return_message(self, text: str) -> A2ATaskHandle:
        """Publish a standalone A2A message when the harness is used inside A2A serving."""
        from fast_agent.a2a.task_api import return_message

        return await return_message(text)

    def _load_environment_agent_cards(self) -> None:
        from fast_agent.core.agent_card_paths import is_agent_card_path
        from fast_agent.paths import resolve_home_paths

        settings = self._fast_agent.context.config
        if settings is None:
            return

        agent_cards_dir = resolve_home_paths(settings).agent_cards
        if not agent_cards_dir.is_dir():
            return
        if not any(
            entry.is_file() and is_agent_card_path(entry) for entry in agent_cards_dir.iterdir()
        ):
            return
        self._fast_agent.load_agents(agent_cards_dir)

    def _harness_persistence(self) -> HarnessSessionPersistence | None:
        settings = self._fast_agent.context.config
        if settings is None or settings._fast_agent_no_home or not settings.session_history:
            return None
        return FileHarnessSessionPersistence(settings.home)

    async def _create_instance(
        self,
        transactional_runtime: TransactionalRuntime | None = None,
    ) -> AgentInstance:
        if self._runtime is None:
            raise RuntimeError("Harness is not running.")
        if self._settings is None:
            raise RuntimeError("Harness run settings are not initialized.")

        config_settings = self._fast_agent.context.config
        original_session_history = (
            config_settings.session_history if config_settings is not None else None
        )
        if config_settings is not None:
            config_settings.session_history = False
        try:
            if transactional_runtime is None:
                instance = await self._fast_agent._instantiate_agent_instance(self._runtime)
            else:
                instance = await self._fast_agent._instantiate_agent_instance(
                    self._runtime,
                    transactional_runtime=transactional_runtime,
                )
        finally:
            if config_settings is not None and original_session_history is not None:
                config_settings.session_history = original_session_history

        from fast_agent.core.fastagent import ManagedRunState

        refresh_result = await self._fast_agent._finalize_initial_agent_instance(
            self._runtime,
            instance,
            validate_provider_state=False,
        )
        instance.app.set_refresh_result(refresh_result)
        state = ManagedRunState(
            runtime=self._runtime,
            primary_instance=instance,
            wrapper=instance.app,
            active_agents=instance.agents,
        )
        callbacks = self._fast_agent._build_runtime_callbacks(state, self._settings)
        self._fast_agent._configure_wrapper_callbacks(state, callbacks, self._settings)
        await self._fast_agent._apply_card_tool_cli_option(
            state,
            callbacks.refresh_shared_instance,
        )
        self._fast_agent._configure_streaming_for_run(instance.agents)
        return instance

    async def _create_session_instance(
        self,
        session_id: str,
        agent_name: str | None,
    ) -> AgentInstance:
        from fast_agent.transactional.restart import RestartJournal
        from fast_agent.transactional.settings import TransactionalProfile

        settings = self._fast_agent.context.config
        journal = None
        if (
            self._transactional_restart
            and settings is not None
            and settings.session_history
            and settings.transactional.profile is TransactionalProfile.FULL
        ):
            try:
                journal = RestartJournal(
                    settings,
                    self._fast_agent.workspace_root,
                    session_id,
                    environment_name(self.environment),
                )
            except (OSError, ValueError) as exc:
                raise EnvironmentStartupError(f"Cannot open session {session_id}: {exc}") from exc
        try:
            resources = self._create_transactional_resources(journal=journal)
        except BaseException as exc:
            if journal is not None:
                journal.close()
                if journal.pending and isinstance(exc, Exception):
                    raise EnvironmentStartupError(
                        f"Cannot restore interrupted session {session_id}: {exc}",
                        f"Recovery record retained at {journal.path}",
                    ) from exc
            raise
        if resources is None:
            return await self._create_instance()
        runtime, worktree_manager = resources
        try:
            instance = await self._create_instance(runtime)
            self._bind_deferred_workspace(instance, runtime)
        except Exception:
            runtime.close()
            if (
                worktree_manager is not None
                and runtime.worktree is not None
                and not (journal and journal.pending)
            ):
                worktree_manager.cleanup(runtime.worktree)
            raise
        self._transactional_resources[id(instance)] = resources
        return instance

    def _create_transactional_resources(
        self,
        previous: TransactionalRuntime | None = None,
        *,
        journal: RestartJournal | None = None,
    ) -> tuple[TransactionalRuntime, WorktreeManager | None] | None:
        settings = self._fast_agent.context.config
        if settings is None:
            return None

        from dataclasses import replace

        from fast_agent.transactional.assembly import TransactionalRuntimeAssembler
        from fast_agent.transactional.checkpoint._git import git
        from fast_agent.transactional.checkpoint.snapshot import (
            SnapshotId,
            WorkspaceSnapshotManager,
        )
        from fast_agent.transactional.checkpoint.worktree import WorktreeManager
        from fast_agent.transactional.models import RunId, new_run_id
        from fast_agent.transactional.restart import runtime_directory
        from fast_agent.transactional.settings import TransactionalProfile

        transactional = settings.transactional
        if transactional.profile is TransactionalProfile.BASELINE:
            return None

        runtime_root = runtime_directory(settings)
        saved = journal.saved if journal else None
        run_id = RunId(saved.run_id) if saved else new_run_id()
        worktree_manager: WorktreeManager | None = None
        worktree = None
        snapshot_manager = None
        snapshot = None
        if transactional.profile is TransactionalProfile.FULL:
            snapshot_manager = WorkspaceSnapshotManager(
                self._fast_agent.workspace_root,
                runtime_root / "snapshots",
            )
            worktree_manager = WorktreeManager(
                self._fast_agent.workspace_root,
                runtime_root / "worktrees",
            )
            self._bind_environment_to_source_workspace()
            if saved is not None and saved.snapshot_id is not None:
                assert saved.worktree_run_id is not None
                snapshot = snapshot_manager.load(SnapshotId(saved.snapshot_id))
                worktree = worktree_manager.load(
                    RunId(saved.worktree_run_id), baseline=snapshot.base_commit
                )
            elif previous is not None and previous.worktree is not None:
                snapshot = snapshot_manager.capture()
                worktree = replace(previous.worktree, baseline_commit=snapshot.base_commit)
                git(worktree.worktree_path, "reset", "--hard", snapshot.base_commit)
                git(worktree.worktree_path, "clean", "-fdx")
                snapshot_manager.materialize(snapshot, worktree)
                snapshot_manager.assert_source_unchanged(snapshot)

        runtime = TransactionalRuntimeAssembler(transactional, runtime_root / "runs").assemble(
            run_id=run_id,
            worktree=worktree,
            permission_handler=self._transactional_permission_handler,
            snapshot_manager=snapshot_manager,
            snapshot=snapshot,
            worktree_manager=worktree_manager,
            verification_environment=self._transactional_verification_environment(),
            resume=saved is not None,
        )
        if runtime is None:
            raise RuntimeError("Transactional runtime assembly unexpectedly returned baseline")
        if journal is not None:
            try:
                journal.bind(runtime)
            except BaseException:
                runtime.close()
                raise
        return runtime, worktree_manager

    def _transactional_verification_environment(self) -> ShellEnvironment | None:
        from fast_agent.tools.execution_environment import WorkspaceBindableEnvironment

        environment = self._shell_environment
        return environment if isinstance(environment, WorkspaceBindableEnvironment) else None

    def _bind_environment_to_source_workspace(self) -> None:
        from fast_agent.tools.execution_environment import WorkspaceBindableEnvironment

        environment = self._shell_environment
        if isinstance(environment, WorkspaceBindableEnvironment):
            environment.bind_workspace(self._fast_agent.workspace_root, read_only=True)

    def _bind_deferred_workspace(
        self, instance: AgentInstance, runtime: TransactionalRuntime
    ) -> None:
        from functools import partial

        from fast_agent.agents.mcp_agent import McpAgent

        if runtime.workspace_state is None:
            return
        if runtime.worktree is None:
            self._bind_environment_to_source_workspace()
        for agent in instance.agents.values():
            if isinstance(agent, McpAgent):
                runtime.workspace_state.on_activate.append(
                    partial(
                        agent.bind_transactional_workspace,
                        shell_terminal_timeout_seconds=runtime.shell_terminal_timeout_seconds,
                        remaining_run_seconds=runtime.budget.remaining_wall_time_seconds,
                    )
                )

    async def _renew_transactional_run(self, record: _HarnessSessionRecord) -> None:
        from fast_agent.agents.llm_agent import LlmAgent
        from fast_agent.agents.mcp_agent import McpAgent
        from fast_agent.core.direct_factory import _apply_transactional_budget_hooks

        previous = record.transactional_runtime
        if previous is None or previous.controller is None:
            return
        if previous.restart is not None and previous.restart.pending:
            from fast_agent.transactional.recovery.interruption import acknowledge_review

            await acknowledge_review(
                previous, "Discard the interrupted task's edits and start from the source workspace"
            )
        if (
            previous.run_event_store is not None
            and len(previous.run_event_store.events_for_run(previous.run_id)) == 1
            and not previous.event_store.events_for_run(previous.run_id)
        ):
            return
        previous.controller.require_stopped_tools()
        for agent in record.instance.agents.values():
            if isinstance(agent, McpAgent) and agent.shell_runtime is not None:
                await agent.shell_runtime.require_idle_workspace()
                await agent.shell_runtime.close()
        previous.controller.abandon()
        if previous.restart is not None and previous.restart.pending:
            previous.restart.finish()
        resources = self._create_transactional_resources(previous, journal=previous.restart)
        if resources is None:
            raise RuntimeError("Cannot disable transactional runtime in an active session")
        runtime, manager = resources
        try:
            for agent in record.instance.agents.values():
                if isinstance(agent, McpAgent):
                    agent.bind_transactional_execution(runtime.run_id, runtime.coordinator)
                    if runtime.workspace is not None:
                        agent.bind_transactional_workspace(
                            runtime.workspace,
                            shell_terminal_timeout_seconds=runtime.shell_terminal_timeout_seconds,
                            remaining_run_seconds=runtime.budget.remaining_wall_time_seconds,
                        )
                if isinstance(agent, LlmAgent):
                    _apply_transactional_budget_hooks(agent, runtime.budget)
            self._bind_deferred_workspace(record.instance, runtime)
        except BaseException:
            runtime.close()
            if manager is not None and runtime.worktree is not None:
                manager.cleanup(runtime.worktree)
            record.closed = True
            raise
        previous.restart = None
        previous.close()
        record.transactional_runtime = runtime
        self._transactional_resources[id(record.instance)] = resources

    def _transactional_runtime_for_instance(
        self,
        instance: AgentInstance,
    ) -> TransactionalRuntime | None:
        resources = self._transactional_resources.get(id(instance))
        return resources[0] if resources is not None else None

    @staticmethod
    def _validate_instance_provider_state(instance: AgentInstance) -> None:
        from fast_agent.core.runtime_finalization import validate_final_provider_state

        validate_final_provider_state(instance.agents)

    async def _dispose_instance(self, instance: AgentInstance) -> None:
        try:
            if self._runtime is None:
                await instance.shutdown()
                return
            await self._fast_agent._dispose_agent_instance(self._runtime, instance)
        finally:
            resources = self._transactional_resources.pop(id(instance), None)
            if resources is not None:
                transactional_runtime, worktree_manager = resources
                requires_manual_review = transactional_runtime.requires_manual_review
                transactional_runtime.close()
                if (
                    worktree_manager is not None
                    and transactional_runtime.worktree is not None
                    and self._fast_agent.context.config is not None
                    and not self._fast_agent.context.config.transactional.keep_worktree
                    and not requires_manual_review
                ):
                    worktree_manager.cleanup(transactional_runtime.worktree)


def _resolve_instance_factory(
    *,
    instance_factory: AgentInstanceFactory | None,
    create_instance: Callable[[], Awaitable[AgentInstance]] | None,
    dispose_instance: Callable[[AgentInstance], Awaitable[None]] | None,
) -> AgentInstanceFactory:
    if instance_factory is not None:
        if create_instance is not None or dispose_instance is not None:
            raise ValueError(
                "Pass either instance_factory or create_instance/dispose_instance, not both"
            )
        return instance_factory

    if create_instance is None or dispose_instance is None:
        raise ValueError("create_instance and dispose_instance are required")

    return CallableAgentInstanceFactory(
        create=create_instance,
        dispose=dispose_instance,
    )


def _session_from_record(record: _HarnessSessionRecord) -> HarnessSession:
    session = record.session
    if session is None:
        raise RuntimeError(f"Session '{record.session_id}' is missing its facade")
    return session


def _resolve_persistence(
    *,
    persistence: HarnessSessionPersistence | None,
    create_persisted_session: Callable[
        [str, AgentInstance, str | None],
        Awaitable[tuple[SessionManager, Session] | None],
    ]
    | None,
    delete_persisted_session: Callable[[str], Awaitable[None]] | None,
) -> HarnessSessionPersistence | None:
    if persistence is not None:
        if create_persisted_session is not None or delete_persisted_session is not None:
            raise ValueError(
                "Pass either persistence or create_persisted_session/delete_persisted_session, not both"
            )
        return persistence

    if create_persisted_session is None:
        if delete_persisted_session is not None:
            raise ValueError("delete_persisted_session requires create_persisted_session")
        return None

    return CallbackHarnessSessionPersistence(
        create_persisted_session=create_persisted_session,
        delete_persisted_session=delete_persisted_session,
    )


@contextmanager
def _agent_auth_context(auth: AgentAuth | None):
    from fast_agent.mcp.auth.context import request_bearer_token

    if auth is None:
        yield
        return

    saved_token = request_bearer_token.set(auth.token)
    try:
        yield
    finally:
        request_bearer_token.reset(saved_token)


def _normalize_session_id(session_id: str | None) -> str:
    if session_id is None:
        return "default"
    normalized_id = session_id.strip()
    if not normalized_id:
        raise ValueError("Session ID must not be empty")
    if HARNESS_SESSION_ID_PATTERN.fullmatch(normalized_id) is None:
        raise ValueError(
            f"Session ID must be 1-{HARNESS_SESSION_ID_MAX_LENGTH} characters, start and end "
            "with a letter or digit, and contain only letters, digits, dashes, or underscores"
        )
    return normalized_id


__all__ = [
    "AgentHarness",
    "HarnessSessions",
    "HarnessSession",
    "HARNESS_SESSION_ID_MAX_LENGTH",
    "HARNESS_SESSION_ID_PATTERN",
]
