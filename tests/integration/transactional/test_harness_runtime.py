from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from typing import TYPE_CHECKING, cast

import pytest
from mcp.types import CallToolRequest, CallToolRequestParams, Tool

from fast_agent.cli.runtime.harness_startup import run_cli_flow
from fast_agent.cli.runtime.run_request import AgentRunRequest
from fast_agent.config import get_settings, update_global_settings
from fast_agent.core.fastagent import FastAgent
from fast_agent.core.harness_app import AppOpenRequest
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.mcp.prompt import Prompt
from fast_agent.transactional.checkpoint.checkpoint import CheckpointManager
from fast_agent.transactional.run_events import RunEventKind
from fast_agent.transactional.settings import TransactionalProfile
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.ui.display_suppression import suppress_interactive_display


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
async def test_blocked_candidate_survives_session_close_even_when_cleanup_enabled(
    tmp_path: Path,
) -> None:
    from fast_agent.transactional.verification import VerificationAdmissionError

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
    from pathlib import Path

    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.core.agent_app import AgentApp
    from fast_agent.core.harness import HarnessSession
    from fast_agent.llm.request_params import RequestParams
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.session.session_manager import SessionManager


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
) -> tuple[FastAgent, Path, Path]:
    runtime_root = tmp_path / "transactional-runtime"
    home = tmp_path / "home"
    home.mkdir()
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text(
        "\n".join(
            [
                "default_model: passthrough",
                "session_history: false",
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

    async def deny(*args, **kwargs) -> str:
        del args, kwargs
        return "deny"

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
) -> None:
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

            artifacts = b"\n".join(
                path.read_bytes()
                for path in (runtime.artifact_store.root / "objects").rglob("*")
                if path.is_file()
            )
            pids = {int(value) for value in re.findall(rb"PID=(\d+)", artifacts)}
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
) -> None:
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
