from __future__ import annotations

import asyncio
import multiprocessing
import os
import re
import shlex
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock

import pytest
from mcp.types import CallToolRequest, CallToolRequestParams, Tool

from fast_agent.cli.runtime.agent_setup import run_agent_request
from fast_agent.cli.runtime.harness_startup import run_cli_flow
from fast_agent.cli.runtime.run_request import AgentRunRequest
from fast_agent.config import get_settings, update_global_settings
from fast_agent.core.fastagent import FastAgent
from fast_agent.core.harness_app import AppOpenRequest
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageSchema,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.transactional.checkpoint.checkpoint import CheckpointManager
from fast_agent.transactional.run_events import RunEventKind
from fast_agent.transactional.settings import TransactionalProfile
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.ui.display_suppression import suppress_interactive_display
from fast_agent.utils.async_utils import run_coroutine


@pytest.mark.integration
@pytest.mark.asyncio
async def test_session_reuses_candidate_and_explicitly_resumes_or_applies(tmp_path: Path) -> None:
    from fast_agent.transactional.run_events import RunState
    from fast_agent.transactional.verification import VerificationAdmissionError
    from fast_agent.ui.prompt.parser import parse_special_input

    repository = _git_repository(tmp_path / "repository")
    old_settings = get_settings()
    try:
        fast, _, _ = _fast_agent(
            tmp_path,
            profile=TransactionalProfile.FULL,
            workspace=repository,
            verification_command="sudo true",
            keep_worktree=False,
        )
        with suppress_interactive_display():
            async with fast.harness() as harness:
                session = await harness.session("reuse-candidate", agent_name="main")
                agent = cast("McpAgent", session.agent_app["main"])
                agent._llm = _OneCommandThenDoneLlm("printf candidate > result.txt")
                with pytest.raises(VerificationAdmissionError):
                    await session.send("Create result.txt")
                first = session.transactional_runtime
                assert first is not None and first.worktree is not None
                path = first.worktree.worktree_path
                first.budget.record_artifact_output(100000)
                agent._llm = _OneCommandThenDoneLlm("printf repaired >> result.txt")
                assert parse_special_input("/tx-resume repair") == "/tx-resume repair"
                with pytest.raises(VerificationAdmissionError):
                    await session.send("/tx-resume repair")
                assert session.transactional_runtime is first
                assert path.joinpath("result.txt").read_text() == "candidaterepaired"
                assert first.budget.snapshot.artifact_output_bytes < 100000
                assert first.workspace_state is not None
                checkpoint_id = next(reversed(first.workspace_state.checkpoint_labels))
                listing = await session.send("/tx-checkpoints")
                assert checkpoint_id in listing and "before" in listing
                before_preview = first.budget.snapshot
                diff = await session.send(f"/tx-diff {checkpoint_id}")
                assert "-candidaterepaired" in diff and "+candidate" in diff
                assert first.budget.snapshot == before_preview
                with pytest.raises(ValueError, match="Unknown or released"):
                    await session.send("/tx-rewind nonexistent")
                for command in (
                    "/tx-checkpoints",
                    f"/tx-diff {checkpoint_id}",
                    f"/tx-rewind {checkpoint_id}",
                ):
                    assert parse_special_input(command) == command
                await session.send(f"/tx-rewind {checkpoint_id}")
                assert first.controller is not None
                assert first.controller.state is RunState.SUSPENDED
                assert path.joinpath("result.txt").read_text() == "candidate"
                assert not repository.joinpath("result.txt").exists()
                assert "Previous tool results" in str(agent.message_history[-1])
                agent._llm = _OneCommandThenDoneLlm("printf repaired >> result.txt")
                with pytest.raises(VerificationAdmissionError):
                    await session.send("/tx-resume finish after rewind")
                assert path.joinpath("result.txt").read_text() == "candidaterepaired"
                repository.joinpath("user.txt").write_text("concurrent")
                assert parse_special_input("/tx-force-apply") == "/tx-force-apply"
                await session.send("/tx-force-apply")
                assert repository.joinpath("result.txt").read_text() == "candidaterepaired"
                assert not repository.joinpath("user.txt").exists()
                assert first.controller is not None and first.controller.state is RunState.PROMOTED
                with pytest.raises(ValueError, match="Cannot rewind"):
                    await session.send(f"/tx-rewind {checkpoint_id}")
                assert path.joinpath("result.txt").read_text() == "candidaterepaired"

                repository.joinpath("latest.txt").write_text("new source")
                agent._llm = _OneCommandThenDoneLlm("printf discarded > abandoned.txt")
                with pytest.raises(VerificationAdmissionError):
                    await session.send("New task")
                second = session.transactional_runtime
                assert second is not None and second.worktree is not None
                assert second.run_id != first.run_id
                assert not first.workspace_state.checkpoints
                assert second.worktree.worktree_path == path
                assert path.joinpath("latest.txt").read_text() == "new source"

                agent._llm = _OneCommandThenDoneLlm("printf next > next.txt")
                with pytest.raises(VerificationAdmissionError):
                    await session.send("Another new task")
                assert not path.joinpath("abandoned.txt").exists()
                assert path.joinpath("next.txt").read_text() == "next"
                assert not repository.joinpath("next.txt").exists()
    finally:
        update_global_settings(old_settings)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("concurrent_change", [False, True])
@pytest.mark.parametrize("repair_needed", [False, True])
async def test_blocked_verification_retries_same_candidate(
    tmp_path: Path, concurrent_change: bool, repair_needed: bool
) -> None:
    from fast_agent.transactional.checkpoint.promotion import PromotionRejectedError
    from fast_agent.transactional.run_events import RunState
    from fast_agent.transactional.verification import VerificationAdmissionError
    from fast_agent.ui.prompt.parser import parse_special_input

    repository = _git_repository(tmp_path / "repository")
    old_settings = get_settings()
    try:
        fast, _, _ = _fast_agent(
            tmp_path,
            profile=TransactionalProfile.FULL,
            workspace=repository,
            verification_command="sudo true",
            keep_worktree=False,
        )
        with suppress_interactive_display():
            async with fast.harness() as harness:
                session = await harness.session("blocked-verification", agent_name="main")
                runtime = session.transactional_runtime
                assert runtime is not None and runtime.controller is not None
                assert runtime.workspace is not None
                agent = cast("McpAgent", session.agent_app["main"])
                agent._llm = _OneCommandThenDoneLlm("printf candidate > result.txt")
                with pytest.raises(VerificationAdmissionError, match="/tx-verify"):
                    await session.send("Create result.txt")
                assert runtime.controller.state is RunState.VERIFICATION_BLOCKED
                assert runtime.requires_manual_review
                assert (runtime.workspace / "result.txt").read_text() == "candidate"
                assert not (repository / "result.txt").exists()
                usage = runtime.budget.snapshot
                history = list(agent.message_history)
                with pytest.raises(VerificationAdmissionError):
                    await session.send("/tx-verify sudo true")
                assert runtime.controller.state is RunState.VERIFICATION_BLOCKED
                if concurrent_change:
                    (repository / "user.txt").write_text("user change")
                command = "/tx-verify test -f result.txt"
                if repair_needed:
                    command = "/tx-verify grep -qx repaired result.txt"
                    agent._llm = _OneCommandThenDoneLlm("printf repaired > result.txt")
                assert parse_special_input(command) == command
                if concurrent_change:
                    with pytest.raises(PromotionRejectedError):
                        await session.send(command)
                    assert (repository / "user.txt").read_text() == "user change"
                    assert not (repository / "result.txt").exists()
                else:
                    result = await session.send(command)
                    if not repair_needed:
                        assert "Verification passed" in result
                    assert (repository / "result.txt").read_text() == (
                        "repaired" if repair_needed else "candidate"
                    )
                    assert runtime.controller.state is RunState.PROMOTED
                assert session.transactional_runtime is runtime
                assert runtime.budget.snapshot.llm_calls == usage.llm_calls + (
                    2 if repair_needed else 0
                )
                assert runtime.budget.snapshot.tool_calls == usage.tool_calls + (
                    1 if repair_needed else 0
                )
                if not repair_needed:
                    assert agent.message_history == history
    finally:
        update_global_settings(old_settings)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "verification_command", ["sudo true", "python -c 'print(1)'"], ids=["forbidden", "no-approver"]
)
async def test_blocked_candidate_survives_session_close_even_when_cleanup_enabled(
    tmp_path: Path,
    verification_command: str,
) -> None:
    from fast_agent.transactional.verification import VerificationAdmissionError

    repository = _git_repository(tmp_path / "repository")
    old_settings = get_settings()
    try:
        fast, _, _ = _fast_agent(
            tmp_path,
            profile=TransactionalProfile.FULL,
            workspace=repository,
            verification_command=verification_command,
            keep_worktree=False,
        )
        with suppress_interactive_display():
            async with fast.harness() as harness:
                session = await harness.session("retain-blocked", agent_name="main")
                runtime = session.transactional_runtime
                assert runtime is not None and runtime.workspace is not None
                assert runtime.worktree is None
                with pytest.raises(ValueError, match="verification-blocked"):
                    await session.send("/tx-verify true")
                agent = cast("McpAgent", session.agent_app["main"])
                agent._llm = _OneCommandThenDoneLlm("printf retained > result.txt")
                with pytest.raises(VerificationAdmissionError):
                    await session.send("Create result.txt")
                candidate = runtime.workspace
                with pytest.raises(ValueError, match="Usage"):
                    await session.send("/tx-verify")
        assert (candidate / "result.txt").read_text() == "retained"
        assert not (repository / "result.txt").exists()
    finally:
        update_global_settings(old_settings)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.config import Settings
    from fast_agent.core.agent_app import AgentApp
    from fast_agent.core.harness import HarnessSession
    from fast_agent.llm.request_params import RequestParams
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.session.session_manager import SessionManager
    from fast_agent.transactional.models import RunId
    from fast_agent.ui.interactive_prompt import SendFunc


class _TwoTimeoutsThenDoneLlm(PassthroughLLM):
    def __init__(self, command: str) -> None:
        super().__init__()
        self._command = command
        self._turn = 0
        self.final_request: list[PromptMessageExtended] | None = None

    async def _apply_prompt_provider_specific(
        self,
        multipart_messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        del request_params, tools, is_template
        self._turn += 1
        if self._turn <= 2:
            return Prompt.assistant(
                "Run the bounded shell command",
                stop_reason=LlmStopReason.TOOL_USE,
                tool_calls={
                    f"hang-{self._turn}": CallToolRequest(
                        method="tools/call",
                        params=CallToolRequestParams(
                            name="execute",
                            arguments={"command": self._command},
                        ),
                    )
                },
            )

        self.final_request = [message.model_copy(deep=True) for message in multipart_messages]
        return Prompt.assistant("done", stop_reason=LlmStopReason.END_TURN)


class _OneCommandThenDoneLlm(PassthroughLLM):
    completion_stop_reason = LlmStopReason.END_TURN

    def __init__(self, command: str, *, metered: bool = False) -> None:
        super().__init__()
        self._command = command
        self._metered = metered
        self._turn = 0
        self.final_request: list[PromptMessageExtended] | None = None

    async def _apply_prompt_provider_specific(
        self,
        multipart_messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        del request_params, tools, is_template
        self._turn += 1
        if self._metered:
            self.usage_accumulator.add_turn(_usage_sample())
        if self._turn == 1:
            return Prompt.assistant(
                "Run the external command",
                stop_reason=LlmStopReason.TOOL_USE,
                tool_calls={
                    "external-1": CallToolRequest(
                        method="tools/call",
                        params=CallToolRequestParams(
                            name="execute",
                            arguments={"command": self._command},
                        ),
                    )
                },
            )

        self.final_request = [message.model_copy(deep=True) for message in multipart_messages]
        return Prompt.assistant("done", stop_reason=self.completion_stop_reason)


def _git_repository(root: Path) -> Path:
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / "tracked.txt").write_text("baseline\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=root, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=TxAgent Test",
            "-c",
            "user.email=txagent@example.invalid",
            "commit",
            "-qm",
            "baseline",
        ],
        cwd=root,
        check=True,
    )
    return root


def _fast_agent(
    tmp_path: Path,
    *,
    profile: TransactionalProfile,
    workspace: Path,
    keep_worktree: bool = True,
    verification_command: str | None = None,
    session_history: bool = False,
) -> tuple[FastAgent, Path, Path]:
    runtime_root = tmp_path / "transactional-runtime"
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text(
        "\n".join(
            [
                "default_model: passthrough",
                f"session_history: {str(session_history).lower()}",
                "shell_execution:",
                "  tool_profile: native",
                "  write_text_file_mode: on",
                "  interactive_use_pty: false",
                "  show_bash: false",
                "transactional:",
                f"  profile: {profile.value}",
                f"  runtime_root: {runtime_root}",
                f"  keep_worktree: {str(keep_worktree).lower()}",
                f"  shell_terminal_timeout_seconds: {1 if verification_command else 0.15}",
                "  max_wall_time_seconds: 30",
                *(
                    [
                        "  verification:",
                        f"    command: {verification_command}",
                        "    timeout_seconds: 1",
                    ]
                    if verification_command is not None
                    else []
                ),
            ]
        ),
        encoding="utf-8",
    )
    fast = FastAgent(
        "transactional harness test",
        config_path=str(config_path),
        parse_cli_args=False,
        quiet=True,
        home=home,
        workspace=workspace,
    )

    @fast.agent(name="main", model="passthrough", shell=True, default=True)
    async def main() -> None:
        pass

    return fast, config_path, home


def _usage_sample() -> TurnUsage:
    return TurnUsage(
        provider=Provider.OPENAI,
        model="test",
        usage_schema=UsageSchema.OPENAI_CHAT,
        prompt=PromptTokenUsage(total=8),
        completion=CompletionTokenUsage(total=2),
    )


def _crash_after_write(tmp_path: Path) -> None:
    async def crash(_runner: object, _result: object) -> None:
        os._exit(77)

    async def execute() -> None:
        fast, _, _ = _fast_agent(
            tmp_path,
            profile=TransactionalProfile.FULL,
            workspace=tmp_path / "repository",
            session_history=True,
            verification_command="grep -qx draft-finished result.txt",
        )
        async with fast.harness() as harness:
            harness.enable_transactional_restart()
            session = await harness.session("interrupted", agent_name="main")
            runtime = session.transactional_runtime
            assert runtime is not None
            (tmp_path / "run-id").write_text(runtime.run_id)
            agent = cast("McpAgent", session.agent_app["main"])
            agent._llm = _OneCommandThenDoneLlm("printf draft > result.txt", metered=True)
            assert agent.tool_runner_hooks is not None
            agent.tool_runner_hooks = replace(agent.tool_runner_hooks, after_tool_call=crash)
            await session.send("Write draft-finished to result.txt")

    run_coroutine(execute())


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="uses Unix shell commands")
async def test_restart_continues_interrupted_worktree_and_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.core.agent_app import AgentApp
    from fast_agent.core.harness import HarnessSession
    from fast_agent.transactional.restart import discover_interrupted_session
    from fast_agent.transactional.run_events import RunState

    repository = _git_repository(tmp_path / "repository")
    child = multiprocessing.get_context("spawn").Process(
        target=_crash_after_write, args=(tmp_path,)
    )
    child.start()
    child.join(timeout=30)
    if child.is_alive():
        child.kill()
        child.join()
        pytest.fail("Agent did not reach its first tool result")
    assert child.exitcode == 77
    assert not (repository / "result.txt").exists()

    request = _request(
        config_path=tmp_path / "fast-agent.yaml", home=tmp_path / "home", workspace=repository
    )
    request.model = None
    resume = HarnessSession.resume_interrupted
    calls: list[str] = []

    async def resume_with_test_model(
        session: HarnessSession,
        *,
        agent_name: str | None,
        confirm_review: Callable[[str], Awaitable[bool]],
    ) -> str | None:
        calls.append(session.id)
        runtime = session.transactional_runtime
        assert runtime is not None and runtime.workspace is not None
        assert runtime.run_id == (tmp_path / "run-id").read_text()
        assert (runtime.workspace / "result.txt").read_text() == "draft"
        assert runtime.workspace_state and runtime.workspace_state.checkpoint_labels
        agent = cast("McpAgent", session.agent_app["main"])
        llm = _OneCommandThenDoneLlm("printf '%s' -finished >> result.txt", metered=True)
        llm.usage_accumulator.add_turn(_usage_sample())
        agent._llm = llm
        reply = await resume(session, agent_name=agent_name, confirm_review=confirm_review)
        assert "Write draft-finished to result.txt" in str(llm.final_request)
        assert llm.final_request is not None
        recovered = next(m for m in llm.final_request if m.tool_results)
        assert recovered.tool_results
        result = recovered.tool_results["external-1"]
        assert not result.is_error
        assert "state=committed" in str(result.content)
        assert "The user interrupted this tool call" not in str(llm.final_request)
        handoff = next(
            m.first_text() for m in llm.final_request if "[Recovery handoff" in m.first_text()
        )
        assert "result.txt" in handoff and "external-1" in handoff
        assert "printf" not in handoff
        assert session.transactional_runtime is runtime
        assert runtime.budget.snapshot.llm_calls == 3
        assert runtime.budget.snapshot.tool_calls == 2
        assert runtime.budget.snapshot.total_tokens == 30
        assert runtime.controller and runtime.controller.state is RunState.PROMOTED
        return reply

    async def interactive(self: AgentApp, **kwargs: object) -> None:
        assert (repository / "result.txt").read_text() == "draft-finished"
        calls.append("repl")
        if calls.count("repl") == 1:
            raise asyncio.CancelledError

    monkeypatch.setattr(HarnessSession, "resume_interrupted", resume_with_test_model)
    monkeypatch.setattr(AgentApp, "interactive", interactive)
    with suppress_interactive_display():
        with pytest.raises(SystemExit) as exited:
            await run_agent_request(request)
    assert exited.value.code == 0
    assert calls == ["interrupted", "repl", "repl"]
    settings = get_settings(request.config_path, home=request.home)
    assert discover_interrupted_session(settings, repository) is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cancelled_user_turn_is_never_picked_up_on_launch(tmp_path: Path) -> None:
    from fast_agent.session.locking import SessionBusyError
    from fast_agent.transactional.restart import RestartJournal, discover_interrupted_session

    repository = _git_repository(tmp_path / "repository")
    old_settings = get_settings()
    try:
        fast, config, home = _fast_agent(
            tmp_path, profile=TransactionalProfile.FULL, workspace=repository, session_history=True
        )
        settings = get_settings(str(config), home=home)
        async with fast.harness() as harness:
            harness.enable_transactional_restart()
            session = await harness.session("cancelled", agent_name="main")
            agent = cast("McpAgent", session.agent_app["main"])
            runtime = session.transactional_runtime
            assert runtime is not None and runtime.restart is not None
            path = runtime.restart.path

            async def cancel(_runner: object, _messages: object) -> None:
                assert path.exists()
                assert discover_interrupted_session(settings, repository) is None
                with pytest.raises(SessionBusyError):
                    RestartJournal(settings, repository, session.id, None)
                raise asyncio.CancelledError

            assert agent.tool_runner_hooks is not None
            agent.tool_runner_hooks = replace(agent.tool_runner_hooks, before_llm_call=cancel)
            with pytest.raises(asyncio.CancelledError):
                await session.send("Cancel this turn")
            assert not path.exists()
        assert discover_interrupted_session(settings, repository) is None
    finally:
        update_global_settings(old_settings)


@pytest.fixture
def inflight_agent(tmp_path: Path) -> Iterator[tuple[FastAgent, Settings]]:
    old_settings = get_settings()
    try:
        fast, config, home = _fast_agent(
            tmp_path,
            profile=TransactionalProfile.FULL,
            workspace=_git_repository(tmp_path / "repository"),
            session_history=True,
            keep_worktree=False,
        )
        yield fast, get_settings(str(config), home=home)
    finally:
        update_global_settings(old_settings)


async def _interrupt_tool(fast: FastAgent, tool: str) -> tuple[RunId, Path]:
    from fast_agent.mcp.tool_permission_handler import NoOpToolPermissionHandler
    from fast_agent.transactional.execution import ToolExecutionOutcome, ToolExecutionRequest
    from fast_agent.transactional.models import ToolCallId

    async with fast.harness() as harness:
        harness.enable_transactional_restart()
        if tool == "publish":
            harness.set_transactional_permission_handler(NoOpToolPermissionHandler())
        session = await harness.session("inflight", agent_name="main")
        runtime = session.transactional_runtime
        assert runtime is not None and runtime.restart is not None
        runtime.restart.begin(runtime, "main", "Finish the draft")

        async def interrupted_write() -> ToolExecutionOutcome:
            assert runtime.workspace is not None
            (runtime.workspace / "result.txt").write_text("partial")
            raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await runtime.coordinator.coordinate(
                ToolExecutionRequest(
                    runtime.run_id,
                    ToolCallId("write"),
                    tool,
                    {"command": "printf draft > result.txt"}
                    if tool == "execute"
                    else {"path": "result.txt", "content": "draft"},
                    server_name="remote" if tool == "publish" else None,
                ),
                interrupted_write,
            )
        assert runtime.worktree is not None
        return runtime.run_id, runtime.worktree.worktree_path / "result.txt"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_recovery_distinguishes_missing_results_in_one_batch(
    inflight_agent: tuple[FastAgent, Settings],
) -> None:
    from fast_agent.transactional.events import (
        ToolExecutionStarted,
        ToolProposed,
        ToolResultReceived,
    )
    from fast_agent.transactional.models import ToolCallId, ToolEffect, new_transaction_id
    from fast_agent.transactional.recovery.interruption import inspect_interruption

    fast, _ = inflight_agent
    async with fast.harness() as harness:
        session = await harness.session("batch", agent_name="main")
        runtime = session.transactional_runtime
        assert runtime
        edit = {
            "path": "pricing.py",
            "old_string": "def total(price):",
            "new_string": "def total_with_fee(price):",
        }
        request = Prompt.assistant(
            stop_reason=LlmStopReason.TOOL_USE,
            tool_calls={
                key: CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(name="edit_file", arguments=edit),
                )
                for key in ("ok", "error", "started", "missing")
            },
        ).ensure_timestamp()
        for key, error in (("ok", False), ("error", True), ("started", None)):
            run, tx, call = runtime.run_id, new_transaction_id(), ToolCallId(key)
            runtime.event_store.append(
                ToolProposed(
                    run_id=run,
                    transaction_id=tx,
                    tool_call_id=call,
                    tool_name="edit_file",
                    arguments={**edit},
                    effect=ToolEffect.WORKSPACE_WRITE,
                )
            )
            runtime.event_store.append(
                ToolExecutionStarted(run_id=run, transaction_id=tx, tool_call_id=call)
            )
            if error is not None:
                runtime.event_store.append(
                    ToolResultReceived(
                        run_id=run, transaction_id=tx, tool_call_id=call, is_error=error
                    )
                )

        inspection = inspect_interruption(runtime)
        handoff = inspection.handoff("Finish the edit", "")
        assert "pricing.py" in handoff and "total -> total_with_fee" in handoff
        assert "def total(" not in handoff
        recovered = inspection.missing_results(request)
        assert recovered and recovered.tool_results
        results = recovered.tool_results
        assert not results["ok"].is_error
        assert "state=result_received" in str(results["ok"].content)
        assert results["error"].is_error and "outcome=error" in str(results["error"].content)
        assert results["started"].is_error and "outcome=unknown" in str(results["started"].content)
        assert results["missing"].is_error and "unknown" in str(results["missing"].content)
        assert inspection.missing_results(recovered) is None

        # The provider can reuse both the ID and arguments on a later turn.
        request.timestamp = None
        later = inspection.missing_results(request.ensure_timestamp())
        assert later and later.tool_results and later.tool_results["ok"].is_error


@pytest.mark.integration
@pytest.mark.asyncio
async def test_restart_repairs_partial_file_without_overwriting_user_edits(
    inflight_agent: tuple[FastAgent, Settings],
) -> None:
    from fast_agent.transactional.checkpoint.promotion import PromotionRejectedError
    from fast_agent.transactional.restart import discover_interrupted_session

    fast, settings = inflight_agent
    run_id, candidate = await _interrupt_tool(fast, "write_text_file")
    source = fast.workspace_root / "result.txt"
    async with fast.harness() as harness:
        harness.enable_transactional_restart()
        restored = await harness.session("inflight", agent_name="main")
        active = restored.transactional_runtime
        assert active is not None and active.run_id == run_id
        source.write_text("user")
        agent = cast("McpAgent", restored.agent_app["main"])
        agent._llm = _OneCommandThenDoneLlm("printf fixed >> result.txt")
        with pytest.raises(PromotionRejectedError):
            await restored.resume_interrupted()
        assert source.read_text() == "user"
    assert candidate.read_text() == "partialfixed"
    assert discover_interrupted_session(settings, fast.workspace_root) is None


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "action"),
    [
        ("execute", "resume"),
        ("execute", "rewind"),
        ("execute", "rewind-then-new"),
        ("execute", "new-task"),
        ("publish", "resume"),
        ("publish", "new-task"),
    ],
)
async def test_unknown_outcome_waits_for_manual_review_across_restarts(
    inflight_agent: tuple[FastAgent, Settings],
    tool: str,
    action: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.tools.shell_process_evidence import ShellProcessState
    from fast_agent.transactional.restart import discover_interrupted_session
    from fast_agent.transactional.run_events import RunState

    fast, settings = inflight_agent
    run_id, candidate = await _interrupt_tool(fast, tool)
    source = fast.workspace_root / "result.txt"
    async with fast.harness() as harness:
        harness.enable_transactional_restart()
        session = await harness.session("inflight", agent_name="main")
        decline = AsyncMock(return_value=False)
        notice = await session.resume_interrupted(confirm_review=decline)
        assert notice and "/tx-resume" in notice and "new instruction" in notice
        active = session.transactional_runtime
        assert active is not None and active.controller is not None and active.workspace_state
        assert active.controller.state is RunState.SUSPENDED
        checkpoint_id = next(iter(active.workspace_state.checkpoint_labels), None)
        if tool == "execute":
            assert checkpoint_id is not None
            assert checkpoint_id in await session.send("/tx-checkpoints")
            assert "-partial" in await session.send(f"/tx-diff {checkpoint_id}")
            decline.assert_not_awaited()
            with pytest.raises(RuntimeError, match="remains suspended"):
                await session.send(f"/tx-rewind {checkpoint_id}")
            decline.assert_awaited_once()
            with monkeypatch.context() as patch:
                patch.setattr(
                    "fast_agent.transactional.recovery.interruption.shell_process_state",
                    lambda *_: ShellProcessState.ALIVE,
                )
                with pytest.raises(RuntimeError, match="still running"):
                    await session.send("/tx-resume")
                decline.assert_awaited_once()
        else:
            assert checkpoint_id is None
        for command in ("/tx-resume", "Start over"):
            with pytest.raises(RuntimeError, match="remains suspended"):
                await session.send(command)
            assert active.controller.state is RunState.SUSPENDED
            assert session.transactional_runtime is active
        with pytest.raises(RuntimeError, match="/tx-force-apply"):
            await session.send("/tx-force-apply")
        assert active.budget.snapshot.llm_calls == 0
    assert candidate.read_text() == "partial" and not source.exists()

    assert discover_interrupted_session(settings, fast.workspace_root) == "inflight"
    async with fast.harness() as harness:
        harness.enable_transactional_restart()
        session = await harness.session("inflight", agent_name="main")
        agent = cast("McpAgent", session.agent_app["main"])
        model = _OneCommandThenDoneLlm("printf fixed >> result.txt")
        agent._llm = model
        accept = AsyncMock(return_value=True)
        assert await session.resume_interrupted(confirm_review=accept)
        accept.assert_not_awaited()
        active = session.transactional_runtime
        assert active is not None and active.run_id == run_id
        assert active.budget.snapshot.llm_calls == 0
        assert candidate.read_text() == "partial" and not source.exists()
        if action in {"rewind", "rewind-then-new"}:
            assert checkpoint_id is not None
            await session.send(f"/tx-rewind {checkpoint_id}")
            assert not candidate.exists()
        if action == "resume":
            await session.send("/tx-resume Finish the draft")
            assert session.transactional_runtime is active
            assert source.read_text() == "partialfixed"
            if tool == "publish":
                assert model.final_request
                handoff = next(
                    m.first_text()
                    for m in model.final_request
                    if "[Recovery handoff" in m.first_text()
                )
                assert "publish" in handoff
                assert "result.txt" not in handoff and "content" not in handoff
        elif action == "rewind":
            await session.send("/tx-resume Finish the draft")
            assert source.read_text() == "fixed"
        else:
            source.write_text("user")
            await session.send("Start over from the current source")
            assert session.transactional_runtime is not active
            assert source.read_text() == "userfixed"
        accept.assert_awaited_once()
    assert discover_interrupted_session(settings, fast.workspace_root) is None


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["verification", "rollback", "delivery"])
async def test_interrupted_run_phases_require_review_before_continuation(
    inflight_agent: tuple[FastAgent, Settings], phase: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.tools.shell_process_evidence import ShellProcessState
    from fast_agent.transactional.run_events import (
        RunFailed,
        RunForceApplyRequested,
        RunRecoveryStarted,
        RunState,
        RunVerificationStarted,
    )

    fast, _ = inflight_agent
    async with fast.harness() as harness:
        harness.enable_transactional_restart()
        session = await harness.session("interrupted-phase", agent_name="main")
        runtime = session.transactional_runtime
        assert runtime and runtime.restart and runtime.workspace_state and runtime.run_event_store
        runtime.restart.begin(runtime, "main", "Finish the draft")
        workspace = runtime.workspace_state
        workspace.activate()
        checkpoint_id = workspace.save_checkpoint("write_text_file")
        (workspace.path / "draft.txt").write_text("partial")
        events, run_id = runtime.run_event_store, runtime.run_id
        if phase == "verification":
            events.append(RunVerificationStarted(run_id=run_id, command="run-checks"))
            events.append(RunFailed(run_id=run_id, reason="verifier interrupted"))
        elif phase == "rollback":
            events.append(
                RunRecoveryStarted(
                    run_id=run_id, failure_signature="failure", checkpoint_id=checkpoint_id
                )
            )
        else:
            events.append(RunForceApplyRequested(run_id=run_id, reason="manual"))

    async with fast.harness() as harness:
        harness.enable_transactional_restart()
        session = await harness.session("interrupted-phase", agent_name="main")

        async def confirm_while_process_becomes_visible(action: str) -> bool:
            monkeypatch.setattr(
                "fast_agent.transactional.recovery.interruption.shell_process_state",
                lambda *_: ShellProcessState.ALIVE,
            )
            return True

        notice = await session.resume_interrupted(
            confirm_review=confirm_while_process_becomes_visible
            if phase == "verification"
            else None
        )
        active = session.transactional_runtime
        assert active and active.controller and active.controller.state is RunState.SUSPENDED
        assert active.budget.snapshot.llm_calls == 0
        assert notice and "/tx-checkpoints" in notice
        if phase == "verification":
            with pytest.raises(RuntimeError, match="still running"):
                await session.send("Start a new task")
        elif phase == "rollback":
            assert checkpoint_id in notice and "do not match" in notice
        else:
            assert "Delivery was not confirmed" in notice
        if phase != "verification":
            with pytest.raises(RuntimeError, match="remains suspended"):
                await session.send("Start a new task")
        assert (workspace.path / "draft.txt").read_text() == "partial"
        assert not (fast.workspace_root / "draft.txt").exists()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_second_interruption_preserves_manual_instructions_and_review(
    inflight_agent: tuple[FastAgent, Settings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fast, _ = inflight_agent
    await _interrupt_tool(fast, "publish")

    async def interrupt_before_model(*args: object) -> str:
        raise asyncio.CancelledError

    async with fast.harness() as harness:
        harness.enable_transactional_restart()
        session = await harness.session("inflight", agent_name="main")
        await session.resume_interrupted(confirm_review=AsyncMock(return_value=True))
        monkeypatch.setattr(session, "_send_turn", interrupt_before_model)
        with pytest.raises(asyncio.CancelledError):
            await session.send("/tx-resume Already published. Only finish the draft.")

    async with fast.harness() as harness:
        harness.enable_transactional_restart()
        session = await harness.session("inflight", agent_name="main")
        agent = cast("McpAgent", session.agent_app["main"])
        model = _OneCommandThenDoneLlm("printf fixed >> result.txt")
        agent._llm = model
        await session.resume_interrupted()
        assert "Already published. Only finish the draft." in str(model.final_request)
        assert (fast.workspace_root / "result.txt").read_text() == "partialfixed"


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skipif(
    sys.platform != "linux", reason="requires evidence of Linux process termination"
)
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("cat tracked.txt", "read"),
        ("cat tracked.txt", "read-retry-interrupted"),
        ("cat tracked.txt", "no-tool-budget"),
        ("printf draft >> result.txt", "no-recovery-budget"),
        ("printf draft >> result.txt", "rollback"),
        ("sed -i 's/baseline/draft/' tracked.txt", "rollback"),
        ("printf draft >> result.txt", "no-checkpoint"),
        ("printf draft >> result.txt", "other-edit"),
        ("printf draft > result.txt && true", "unbounded"),
    ],
)
async def test_restart_after_real_shell_before_receipt(
    inflight_agent: tuple[FastAgent, Settings], command: str, expected: str
) -> None:
    from fast_agent.transactional.events import ToolProposed, ToolRolledBack
    from fast_agent.transactional.execution import ToolExecutionOutcome, ToolExecutionRequest
    from fast_agent.transactional.models import ToolCallId
    from fast_agent.transactional.run_events import RunState

    fast, _ = inflight_agent

    def configure() -> None:
        assert fast.context.config
        config = fast.context.config.transactional
        if expected == "no-checkpoint":
            config.checkpoint_enabled = False
        if expected == "no-tool-budget":
            config.max_tool_calls = 1
        if expected == "no-recovery-budget":
            config.max_recovery_attempts = 0

    with suppress_interactive_display():
        async with fast.harness() as harness:
            harness.enable_transactional_restart()
            configure()
            session = await harness.session("shell-restart", agent_name="main")
            runtime = session.transactional_runtime
            assert runtime and runtime.restart
            runtime.restart.begin(runtime, "main", "Finish the draft")
            shell = cast("McpAgent", session.agent_app["main"]).shell_runtime
            assert shell

            async def before_receipt() -> ToolExecutionOutcome:
                result = await shell.call_tool("execute", {"command": command}, "first")
                assert not result.is_error
                raise asyncio.CancelledError

            with pytest.raises(asyncio.CancelledError):
                call_id = "restart-read-first" if expected == "read-retry-interrupted" else "first"
                await runtime.coordinator.coordinate(
                    ToolExecutionRequest(
                        runtime.run_id, ToolCallId(call_id), "execute", {"command": command}
                    ),
                    before_receipt,
                )
            assert runtime.workspace
            if expected == "other-edit":
                (runtime.workspace / "other.py").write_text("manual")
        async with fast.harness() as harness:
            harness.enable_transactional_restart()
            configure()
            session = await harness.session("shell-restart", agent_name="main")
            agent = cast("McpAgent", session.agent_app["main"])
            model = _OneCommandThenDoneLlm("printf fixed >> result.txt")
            agent._llm = model
            reply = await session.resume_interrupted()
            resumed = session.transactional_runtime
            assert resumed and resumed.controller and resumed.workspace
            if expected not in {"read", "rollback"}:
                assert reply and "suspended" in reply
                assert resumed.controller.state is RunState.SUSPENDED
                assert resumed.budget.snapshot.llm_calls == 0
                if command.startswith("cat "):
                    assert resumed.budget.snapshot.tool_calls == 1
                else:
                    assert (resumed.workspace / "result.txt").read_text() == "draft"
                if expected == "other-edit":
                    assert (resumed.workspace / "other.py").read_text() == "manual"
                assert not (fast.workspace_root / "result.txt").exists()
                return

            assert resumed.controller.state is RunState.PROMOTED, reply
            assert (fast.workspace_root / "result.txt").read_text() == "fixed"
            assert (fast.workspace_root / "tracked.txt").read_text() == "baseline\n"
            events = [s.event for s in resumed.event_store.events_for_run(resumed.run_id)]
            calls = [e for e in events if isinstance(e, ToolProposed)]
            assert resumed.budget.snapshot.recovery_attempts == 1
            assert len(calls) == resumed.budget.snapshot.tool_calls
            if expected == "read":
                assert len(calls) == 3 and calls[1].arguments == calls[0].arguments
                assert calls[1].tool_call_id != calls[0].tool_call_id
                assert "baseline" in str(model.final_request)
            else:
                assert len(calls) == 2 and any(isinstance(e, ToolRolledBack) for e in events)
                assert "Replan the interrupted write" in str(model.final_request)


def _crash_before_shell_receipt(tmp_path: Path) -> None:
    from fast_agent.transactional.execution import ToolExecutionOutcome, ToolExecutionRequest
    from fast_agent.transactional.models import ToolCallId

    async def execute() -> None:
        fast, _, _ = _fast_agent(
            tmp_path,
            profile=TransactionalProfile.FULL,
            workspace=tmp_path / "repository",
            session_history=True,
            keep_worktree=False,
        )
        async with fast.harness() as harness:
            harness.enable_transactional_restart()
            session = await harness.session("inflight", agent_name="main")
            runtime = session.transactional_runtime
            assert runtime and runtime.restart
            runtime.restart.begin(runtime, "main", "Finish the draft")
            shell = cast("McpAgent", session.agent_app["main"]).shell_runtime
            assert shell
            arguments = {"command": "printf draft > result.txt && true"}

            async def before_receipt() -> ToolExecutionOutcome:
                result = await shell.call_tool("execute", arguments, "first")
                assert not result.is_error and runtime.workspace
                (tmp_path / "candidate").write_text(str(runtime.workspace))
                os._exit(77)

            await runtime.coordinator.coordinate(
                ToolExecutionRequest(
                    runtime.run_id, ToolCallId("first"), "execute", dict(arguments)
                ),
                before_receipt,
            )

    run_coroutine(execute())


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="uses Unix shell commands")
async def test_restart_cli_enters_review_without_an_automatic_model_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fast_agent.ui.interactive_prompt import InteractivePrompt
    from fast_agent.ui.prompt.parser import parse_special_input

    repository = _git_repository(tmp_path / "repository")
    child = multiprocessing.get_context("spawn").Process(
        target=_crash_before_shell_receipt, args=(tmp_path,)
    )
    child.start()
    child.join(timeout=30)
    if child.is_alive():
        child.kill()
        child.join()
        pytest.fail("Shell did not reach its first tool result")
    assert child.exitcode == 77
    candidate = (tmp_path / "candidate").read_text()
    request = _request(
        config_path=tmp_path / "fast-agent.yaml", home=tmp_path / "home", workspace=repository
    )
    request.model = None
    request.quiet = False
    choose = AsyncMock(side_effect=["n", "Y"])
    displayed: list[str] = []

    async def prompt_loop(
        self: InteractivePrompt, *, send_func: SendFunc, prompt_provider: AgentApp, **kwargs: object
    ) -> None:
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr(
            "fast_agent.ui.console.rich_print", lambda text: displayed.append(str(text))
        )
        agent = cast("McpAgent", prompt_provider["main"])
        model = _OneCommandThenDoneLlm("printf fixed >> result.txt")
        agent._llm = model
        listing = await send_func("/tx-checkpoints", "main")
        checkpoint_id = listing.split()[0]
        diff = await send_func(f"/tx-diff {checkpoint_id}", "main")
        assert "-draft" in diff and listing in displayed and diff in displayed
        choose.assert_not_awaited()
        assert await send_func("Start a new task", "main") == ""
        assert "remains suspended" in displayed[-1]
        assert (Path(candidate) / "result.txt").read_text() == "draft"
        assert model.final_request is None and not (repository / "result.txt").exists()
        command = f"/tx-rewind {checkpoint_id}"
        assert parse_special_input(command) == command
        assert "Restored" in await send_func(command, "main")
        assert await send_func("/tx-resume", "main") == "done"

    monkeypatch.setattr("fast_agent.cli.runtime.tool_approval.get_selection_input", choose)
    monkeypatch.setattr(InteractivePrompt, "prompt_loop", prompt_loop)
    with suppress_interactive_display(), pytest.raises(SystemExit) as exited:
        await run_agent_request(request)
    assert exited.value.code == 0 and choose.await_count == 2
    assert "Discard" in choose.await_args_list[0].args[0]
    assert "Overwrite" in choose.await_args_list[1].args[0]
    notice = capsys.readouterr().err
    assert "/tx-resume" in notice and "printf draft" in notice and candidate in notice
    assert (repository / "result.txt").read_text() == "fixed"


def _request(
    *,
    config_path: Path,
    home: Path,
    workspace: Path,
    message: str | None = None,
    prompt_file: str | None = None,
) -> AgentRunRequest:
    return AgentRunRequest(
        name="transactional harness test",
        instruction=None,
        config_path=str(config_path),
        server_list=None,
        agent_cards=None,
        card_tools=None,
        model="passthrough",
        message=message,
        prompt_file=prompt_file,
        result_file=None,
        resume=None,
        startup_mcp_servers=None,
        mcp_startup_notices=(),
        agent_name="main",
        target_agent_name="main",
        skills_directory=None,
        home=home,
        no_home=False,
        shell_runtime=True,
        no_shell=False,
        mode="interactive",
        transport="http",
        host="127.0.0.1",
        port=8000,
        tool_description=None,
        tool_name_template=None,
        instance_scope="shared",
        permissions_enabled=True,
        reload=False,
        watch=False,
        quiet=True,
        workspace=workspace,
    )


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "uses_prompt_file"),
    [(None, False), ("run once", False), (None, True)],
    ids=["repl", "message", "prompt-file"],
)
async def test_cli_modes_create_transactional_harness_runtime(
    tmp_path: Path,
    message: str | None,
    uses_prompt_file: bool,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("run from file", encoding="utf-8")
    old_settings = get_settings()
    try:
        fast, config_path, home = _fast_agent(
            tmp_path,
            profile=TransactionalProfile.REDUCER,
            workspace=workspace,
        )
        request = _request(
            config_path=config_path,
            home=home,
            workspace=workspace,
            message=message,
            prompt_file=str(prompt_path) if uses_prompt_file else None,
        )
        observed: list[tuple[TransactionalProfile, bool]] = []

        async def flow(
            agent_app: AgentApp,
            request: AgentRunRequest,
            *,
            session_manager: SessionManager | None = None,
            harness_session: HarnessSession | None = None,
        ) -> None:
            del agent_app, request, session_manager
            assert harness_session is not None
            runtime = harness_session._record.transactional_runtime
            assert runtime is not None
            observed.append((runtime.profile, runtime.workspace is None))

        with suppress_interactive_display():
            await run_cli_flow(fast, request, flow=flow)

        assert observed == [(TransactionalProfile.REDUCER, True)]
    finally:
        update_global_settings(old_settings)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_full_cli_denies_unknown_side_effect_before_shell_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = _git_repository(tmp_path / "repository")
    old_settings = get_settings()

    deny = AsyncMock(return_value="deny")
    monkeypatch.setattr("fast_agent.cli.runtime.tool_approval.get_selection_input", deny)
    try:
        fast, config_path, home = _fast_agent(
            tmp_path,
            profile=TransactionalProfile.FULL,
            workspace=repository,
        )
        llm = _OneCommandThenDoneLlm("curl https://example.test && touch should-not-exist.txt")
        request = _request(
            config_path=config_path,
            home=home,
            workspace=repository,
            message="request an external side effect",
        )
        observed = False

        async def flow(
            agent_app: AgentApp,
            request: AgentRunRequest,
            *,
            session_manager: SessionManager | None = None,
            harness_session: HarnessSession | None = None,
        ) -> None:
            nonlocal observed
            del request, session_manager
            assert harness_session is not None
            runtime = harness_session._record.transactional_runtime
            assert runtime is not None
            assert runtime.worktree is None
            cast("McpAgent", agent_app["main"])._llm = llm

            assert await harness_session.send("request an external side effect") == "done"
            deny.assert_awaited_once()
            assert llm.final_request is not None
            denied = next(
                result
                for message in llm.final_request
                for result in (message.tool_results or {}).values()
            )
            assert denied.structured_content == {
                "status": "denied",
                "reason": "Tool approval denied",
            }
            assert runtime.worktree is None
            assert not (repository / "should-not-exist.txt").exists()
            observed = True

        with suppress_interactive_display():
            await run_cli_flow(fast, request, flow=flow)

        assert observed is True
    finally:
        update_global_settings(old_settings)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_full_harness_sessions_own_isolated_transactional_resources(
    tmp_path: Path,
) -> None:
    repository = _git_repository(tmp_path / "repository")
    old_settings = get_settings()
    try:
        fast, _, _ = _fast_agent(
            tmp_path,
            profile=TransactionalProfile.FULL,
            workspace=repository,
        )
        with suppress_interactive_display():
            async with fast.harness() as harness:
                app = harness.app()
                async with (
                    app.open(AppOpenRequest(session_id="first", agent="main")) as first,
                    app.open(AppOpenRequest(session_id="second", agent="main")) as second,
                ):
                    first_runtime = first.env.harness_session._record.transactional_runtime
                    second_runtime = second.env.harness_session._record.transactional_runtime
                    assert first_runtime is not None
                    assert second_runtime is not None
                    assert first_runtime.run_id != second_runtime.run_id
                    assert first_runtime.workspace == second_runtime.workspace == repository
                    assert first_runtime.worktree is second_runtime.worktree is None
                    assert first_runtime.event_store.path != second_runtime.event_store.path
                    assert first_runtime.artifact_store.root != second_runtime.artifact_store.root
                    assert first_runtime.budget is not second_runtime.budget
    finally:
        update_global_settings(old_settings)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", [LlmStopReason.END_TURN, LlmStopReason.MAX_TOKENS])
async def test_full_harness_promotes_without_fixed_verification_and_cleans_worktree(
    tmp_path: Path,
    stop_reason: LlmStopReason,
) -> None:
    repository = _git_repository(tmp_path / "repository")
    old_settings = get_settings()
    worktree_path: Path | None = None
    try:
        fast, _, _ = _fast_agent(
            tmp_path,
            profile=TransactionalProfile.FULL,
            workspace=repository,
            keep_worktree=False,
        )
        with suppress_interactive_display():
            async with fast.harness() as harness:
                session = await harness.session("manual-review", agent_name="main")
                runtime = session.transactional_runtime
                assert runtime is not None
                assert runtime.workspace is not None
                assert runtime.worktree is None
                agent = cast("McpAgent", session.agent_app["main"])
                llm = _OneCommandThenDoneLlm("printf abc > result.txt && cat result.txt")
                llm.completion_stop_reason = stop_reason
                agent._llm = llm
                assert "check the result in proportion to the task" in agent.config.instruction
                if stop_reason is LlmStopReason.END_TURN:
                    await session.send("Create result.txt containing abc and check it.")
                    assert repository.joinpath("result.txt").read_text(encoding="utf-8") == "abc"
                else:
                    from fast_agent.transactional.run_controller import (
                        TransactionalRunTerminatedError,
                    )

                    with pytest.raises(TransactionalRunTerminatedError, match="did not complete"):
                        await session.send("Create result.txt containing abc and check it.")
                    assert not repository.joinpath("result.txt").exists()
                assert runtime.worktree is not None
                worktree_path = runtime.worktree.worktree_path

        assert worktree_path is not None
        assert worktree_path.exists() is (stop_reason is LlmStopReason.MAX_TOKENS)
    finally:
        update_global_settings(old_settings)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("verification_command", [None, "test -f result.txt"])
async def test_full_session_starts_fresh_runs_without_losing_conversation(
    tmp_path: Path,
    verification_command: str | None,
) -> None:
    from fast_agent.transactional.run_events import RunState

    repository = _git_repository(tmp_path / "repository")
    old_settings = get_settings()
    try:
        fast, _, _ = _fast_agent(
            tmp_path,
            profile=TransactionalProfile.FULL,
            workspace=repository,
            keep_worktree=False,
            verification_command=verification_command,
        )
        with suppress_interactive_display():
            async with fast.harness() as harness:
                session = await harness.session("conversation", agent_name="main")
                app = session.agent_app
                agent = cast("McpAgent", app["main"])
                first = session.transactional_runtime
                assert first is not None and first.workspace is not None
                agent._llm = _OneCommandThenDoneLlm("printf first > result.txt")
                await session.send("Create the first result.")
                history = [message.model_copy(deep=True) for message in agent.message_history]
                previous_budget = first.budget.snapshot
                assert first.controller is not None
                assert first.controller.state is RunState.PROMOTED

                # Edits made between user turns belong in the next Snapshot.
                (repository / "user.txt").write_text("user edit\n", encoding="utf-8")
                llm = _OneCommandThenDoneLlm("cat user.txt >> result.txt")
                agent._llm = llm
                await session.send("Append the user's file to the result.")

                second = session.transactional_runtime
                assert second is not None and second.controller is not None
                assert second.run_id != first.run_id
                assert second.workspace == first.workspace
                assert second.budget is not first.budget
                assert first.budget.snapshot.llm_calls == previous_budget.llm_calls
                assert first.budget.snapshot.tool_calls == previous_budget.tool_calls
                assert second.budget.snapshot.llm_calls == 2
                assert second.budget.snapshot.tool_calls == 1
                assert second.controller.state is RunState.PROMOTED
                assert session.agent_app is app
                assert session.agent_app["main"] is agent
                assert agent.message_history[: len(history)] == history
                assert llm.final_request is not None
                assert any(
                    "Create the first result." in (message.last_text() or "")
                    for message in llm.final_request
                )
                assert (repository / "result.txt").read_text() == "firstuser edit\n"
                assert first.workspace.exists()
                assert second.run_event_store is not None
                kinds = [
                    item.event.kind for item in second.run_event_store.events_for_run(second.run_id)
                ]
                assert (RunEventKind.VERIFIED in kinds) == (verification_command is not None)
    finally:
        update_global_settings(old_settings)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        "cat tracked.txt",
        "git status --short",
        "git --no-optional-locks diff --no-ext-diff --no-textconv -- tracked.txt",
        "rg edit tracked.txt",
        "printf changed > tracked.txt; printf 'user edit\\n' > tracked.txt",
    ],
    ids=["file-read", "git-status", "git-diff", "search", "reverted-edit"],
)
async def test_unchanged_turn_skips_verifier_but_next_changed_turn_verifies(
    tmp_path: Path, command: str
) -> None:
    from fast_agent.transactional.run_events import RunState

    repository = _git_repository(tmp_path / "repository")
    (repository / "tracked.txt").write_text("user edit\n", encoding="utf-8")
    old_settings = get_settings()
    try:
        fast, _, _ = _fast_agent(
            tmp_path,
            profile=TransactionalProfile.FULL,
            workspace=repository,
            verification_command="test -f result.txt",
        )
        with suppress_interactive_display():
            async with fast.harness() as harness:
                session = await harness.session("conversation", agent_name="main")
                agent = cast("McpAgent", session.agent_app["main"])
                agent._llm = _OneCommandThenDoneLlm(command)
                await session.send("Inspect the current file.")
                first = session.transactional_runtime
                assert first is not None and first.controller is not None
                assert first.controller.state is RunState.AGENT_COMPLETED
                if command != "printf changed > tracked.txt; printf 'user edit\\n' > tracked.txt":
                    assert first.worktree is None
                assert first.run_event_store is not None
                kinds = [
                    item.event.kind for item in first.run_event_store.events_for_run(first.run_id)
                ]
                assert RunEventKind.VERIFICATION_STARTED not in kinds
                assert RunEventKind.PROMOTION_APPLIED not in kinds
                assert (repository / "tracked.txt").read_text() == "user edit\n"

                agent._llm = _OneCommandThenDoneLlm("printf result > result.txt")
                await session.send("Now create a result.")
                second = session.transactional_runtime
                assert second is not None and second.controller is not None
                assert second.run_id != first.run_id
                assert second.controller.state is RunState.PROMOTED
                assert second.run_event_store is not None
                kinds = [
                    item.event.kind for item in second.run_event_store.events_for_run(second.run_id)
                ]
                assert RunEventKind.VERIFIED in kinds
                assert (repository / "result.txt").read_text() == "result"
    finally:
        update_global_settings(old_settings)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_full_session_does_not_restart_a_failed_run(tmp_path: Path) -> None:
    from fast_agent.transactional.run_controller import TransactionalRunTerminatedError

    repository = _git_repository(tmp_path / "repository")
    old_settings = get_settings()
    try:
        fast, _, _ = _fast_agent(
            tmp_path,
            profile=TransactionalProfile.FULL,
            workspace=repository,
        )
        with suppress_interactive_display():
            async with fast.harness() as harness:
                session = await harness.session("failed-run", agent_name="main")
                runtime = session.transactional_runtime
                assert runtime is not None and runtime.controller is not None
                runtime.controller.fail("shell termination could not be confirmed")
                with pytest.raises(TransactionalRunTerminatedError):
                    await session.send("Try another command")
                assert session.transactional_runtime is runtime
                assert runtime.budget.snapshot.llm_calls == 0
    finally:
        update_global_settings(old_settings)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="process death assertion uses Unix signals")
async def test_full_harness_timeout_restores_checkpoint_and_hands_off_to_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    approve = AsyncMock(side_effect=["allow", "allow"])
    monkeypatch.setattr("fast_agent.cli.runtime.tool_approval.get_selection_input", approve)
    repository = _git_repository(tmp_path / "repository")
    old_settings = get_settings()
    try:
        fast, config_path, home = _fast_agent(
            tmp_path,
            profile=TransactionalProfile.FULL,
            workspace=repository,
        )
        script = "\n".join(
            [
                "from pathlib import Path",
                "import os, time",
                "Path('attempt.txt').write_text('dirty', encoding='utf-8')",
                "print(f'PID={os.getpid()}', flush=True)",
                "time.sleep(30)",
            ]
        )
        llm = _TwoTimeoutsThenDoneLlm(shlex.join([sys.executable, "-c", script]))
        request = _request(
            config_path=config_path,
            home=home,
            workspace=repository,
            message="exercise recovery",
        )
        observed = False

        async def flow(
            agent_app: AgentApp,
            request: AgentRunRequest,
            *,
            session_manager: SessionManager | None = None,
            harness_session: HarnessSession | None = None,
        ) -> None:
            nonlocal observed
            del request, session_manager
            assert harness_session is not None
            runtime = harness_session._record.transactional_runtime
            assert runtime is not None
            assert runtime.worktree is None
            cast("McpAgent", agent_app["main"])._llm = llm

            assert await harness_session.send("exercise recovery") == "done"
            assert approve.await_count == 2
            assert runtime.worktree is not None
            assert llm.final_request is not None
            tool_results = [
                result
                for message in llm.final_request
                for result in (message.tool_results or {}).values()
            ]
            handoff = next(
                (
                    result
                    for result in tool_results
                    if result.structured_content is not None
                    and result.structured_content.get("status") == "recovery_handoff"
                ),
                None,
            )
            assert handoff is not None, [result.model_dump() for result in tool_results]
            assert handoff.structured_content is not None
            handoff_data = handoff.structured_content["handoff"]
            assert isinstance(handoff_data, dict)
            assert handoff_data["rolled_back"] is True
            assert not (runtime.worktree.worktree_path / "attempt.txt").exists()

            checkpoints_root = runtime.artifact_store.root.parent / "checkpoints"
            checkpoint_manager = CheckpointManager(runtime.worktree, checkpoints_root)
            assert handoff_data["workspace_version"] == checkpoint_manager.current_version()
            assert runtime.run_event_store is not None
            assert [
                stored.event.kind
                for stored in runtime.run_event_store.events_for_run(runtime.run_id)
            ] == [
                RunEventKind.STARTED,
                RunEventKind.RECOVERY_STARTED,
                RunEventKind.RECOVERED,
                RunEventKind.AGENT_COMPLETED,
            ]

            pids = {
                int(value)
                for result in tool_results
                for value in re.findall(r"PID=(\d+)", result.model_dump_json())
            }
            assert len(pids) == 2
            for pid in pids:
                with pytest.raises(ProcessLookupError):
                    os.kill(pid, 0)
            observed = True

        with suppress_interactive_display():
            await run_cli_flow(fast, request, flow=flow)

        assert observed is True
    finally:
        update_global_settings(old_settings)


class _HandoffThenFixLlm(PassthroughLLM):
    def __init__(self, source: Path, isolated: Path, failure_command: str) -> None:
        super().__init__()
        self.retry_count = 0
        self.failure_command = failure_command
        self.source = source
        self.isolated = isolated
        self.turns = 0
        self.saw_handoff = False
        self.handoff_version: str | None = None

    async def _apply_prompt_provider_specific(
        self,
        multipart_messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        del request_params, tools, is_template
        self.turns += 1
        assert (self.source / "tracked.txt").read_text() == "baseline\n"
        if self.turns == 2:
            assert (self.isolated / "tracked.txt").read_text() == "wrong"
        if self.turns <= 2:
            command = self.failure_command
        elif self.turns == 3:
            handoffs = [
                result.structured_content
                for message in multipart_messages
                for result in (message.tool_results or {}).values()
                if result.structured_content
                and result.structured_content.get("status") == "recovery_handoff"
            ]
            assert len(handoffs) == 1
            handoff = handoffs[0]["handoff"]
            assert isinstance(handoff, dict)
            assert handoff["rolled_back"] is True
            # Coordinator currently leaves reverted_files empty. Check the real file
            # and restored version instead of claiming per-file metadata exists.
            assert isinstance(handoff["workspace_version"], str)
            self.handoff_version = handoff["workspace_version"]
            assert handoff["forbidden_repeat"]
            assert handoff["required_next_step"]
            assert (self.isolated / "tracked.txt").read_text() == "baseline\n"
            self.saw_handoff = True
            command = "printf 'corrected\\n' > tracked.txt"
        else:
            assert self.turns == 4
            assert (self.isolated / "tracked.txt").read_text() == "corrected\n"
            return Prompt.assistant("fixed with a new plan", stop_reason=LlmStopReason.END_TURN)
        return Prompt.assistant(
            "Try the repair",
            stop_reason=LlmStopReason.TOOL_USE,
            tool_calls={
                f"repair-{self.turns}": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="execute",
                        arguments={"command": command},
                    ),
                )
            },
        )


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="uses Unix shell commands and timeout recovery")
@pytest.mark.parametrize("nonzero_exit", [False, True], ids=["timeout", "nonzero-exit"])
async def test_handoff_replans_through_tool_runner_then_verifies_and_promotes(
    tmp_path: Path,
    nonzero_exit: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    approve = AsyncMock(side_effect=[] if nonzero_exit else ["allow", "allow"])
    monkeypatch.setattr("fast_agent.cli.runtime.tool_approval.get_selection_input", approve)
    repository = _git_repository(tmp_path / "repository")
    old_settings = get_settings()
    try:
        fast, config_path, home = _fast_agent(
            tmp_path,
            profile=TransactionalProfile.FULL,
            workspace=repository,
            verification_command="grep -qx corrected tracked.txt",
        )
        request = _request(
            config_path=config_path, home=home, workspace=repository, message="repair"
        )
        observed = False

        async def flow(
            agent_app: AgentApp,
            request: AgentRunRequest,
            *,
            session_manager: SessionManager | None = None,
            harness_session: HarnessSession | None = None,
        ) -> None:
            nonlocal observed
            del request, session_manager
            from fast_agent.agents.mcp_agent import McpAgent
            from fast_agent.transactional.run_events import (
                PromotionApplied,
                RunRecovered,
                RunVerified,
            )

            assert harness_session is not None
            runtime = harness_session.transactional_runtime
            assert runtime is not None and runtime.workspace_state is not None
            assert runtime.worktree is None
            assert runtime.run_event_store is not None
            agent = agent_app["main"]
            assert isinstance(agent, McpAgent)
            if nonzero_exit:
                failure_command = "printf wrong > tracked.txt; exit 1"
            else:
                script = "from pathlib import Path; import time; Path('tracked.txt').write_text('wrong'); time.sleep(30)"
                failure_command = shlex.join([sys.executable, "-c", script])
            llm = _HandoffThenFixLlm(repository, repository, failure_command)

            def bind_candidate(path: Path) -> None:
                llm.isolated = path

            runtime.workspace_state.on_activate.append(bind_candidate)
            agent._llm = llm
            await harness_session.send("repair")
            assert approve.await_count == (0 if nonzero_exit else 2)
            assert llm.saw_handoff and llm.turns == 4
            assert (repository / "tracked.txt").read_text() == "corrected\n"
            events = [item.event for item in runtime.run_event_store.events_for_run(runtime.run_id)]
            kinds = [event.kind for event in events]
            assert kinds == [
                RunEventKind.STARTED,
                RunEventKind.RECOVERY_STARTED,
                RunEventKind.RECOVERED,
                RunEventKind.VERIFICATION_STARTED,
                RunEventKind.VERIFIED,
                RunEventKind.PROMOTION_APPLIED,
            ]
            recovered = next(event for event in events if isinstance(event, RunRecovered))
            assert recovered.workspace_version == llm.handoff_version
            verified = next(event for event in events if isinstance(event, RunVerified))
            promoted = next(event for event in events if isinstance(event, PromotionApplied))
            assert verified.workspace_version == promoted.workspace_version
            assert runtime.budget.snapshot.recovery_attempts == 1
            observed = True

        with suppress_interactive_display():
            await run_cli_flow(fast, request, flow=flow)
        assert observed
    finally:
        update_global_settings(old_settings)
