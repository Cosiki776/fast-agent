from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pytest
from mcp.types import CallToolRequest, CallToolRequestParams, TextContent

from benchmarks.transactional import fault_tool
from benchmarks.transactional import run_evaluation as runner
from benchmarks.transactional.evaluation import Protocol, Trial, load_tasks, tree_hash
from benchmarks.transactional.sandbox import PYTHON
from fast_agent.config import get_settings, update_global_settings
from fast_agent.constants import FAST_AGENT_ERROR_CHANNEL
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.tools.shell_tool_definitions import parse_execute_arguments
from fast_agent.transactional.benchmark import BenchmarkBudgetSpec
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.ui.display_suppression import suppress_interactive_display

if TYPE_CHECKING:
    from mcp.types import Tool

    from fast_agent.llm.request_params import RequestParams


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("group", ["A", "B", "C", "D"])
@pytest.mark.parametrize("provider_error", [False, True], ids=["complete", "provider-failure"])
async def test_real_harness_grades_candidate_even_after_provider_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    group: Literal["A", "B", "C", "D"],
    provider_error: bool,
) -> None:
    task = next(task for task in load_tasks(runner.SUITE) if task.id == "batch-import")
    patches = {
        str(p.relative_to(runner.SUITE / task.id / "reference")): p.read_text()
        for p in (runner.SUITE / task.id / "reference").rglob("*.py")
    }
    script = (
        "from pathlib import Path; patches="
        + repr(patches)
        + "; "
        + ("[Path(name).write_text(text) for name,text in patches.items()]")
    )
    calls = 0

    async def scripted(
        self: PassthroughLLM,
        multipart_messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        nonlocal calls
        del multipart_messages, request_params, tools, is_template
        self.retry_count = 0
        calls += 1
        if calls == 1:
            return Prompt.assistant(
                "repair",
                stop_reason=LlmStopReason.TOOL_USE,
                tool_calls={
                    "repair": CallToolRequest(
                        method="tools/call",
                        params=CallToolRequestParams(
                            name="execute",
                            arguments={"command": shlex.join([PYTHON, "-c", script])},
                        ),
                    )
                },
            )
        if provider_error:
            return PromptMessageExtended(
                role="assistant",
                content=[TextContent(type="text", text="failed")],
                stop_reason=LlmStopReason.ERROR,
                channels={
                    FAST_AGENT_ERROR_CHANNEL: [
                        TextContent(type="text", text="provider unavailable")
                    ]
                },
            )
        return Prompt.assistant("done", stop_reason=LlmStopReason.END_TURN)

    monkeypatch.setattr(PassthroughLLM, "_apply_prompt_provider_specific", scripted)
    monkeypatch.setattr(runner, "FAST_AGENT_HOME", tmp_path / "home")
    trial = Trial(id=f"batch-{group}", task=task.id, group=group, repeat=1, condition="natural")
    protocol = Protocol(
        implementation_commit="scripted",
        suite_sha256=tree_hash(runner.SUITE),
        model="passthrough",
        order_seed=13,
        trials=(trial,),
        budget=BenchmarkBudgetSpec(max_llm_calls=5, max_tool_calls=5, max_wall_time_seconds=20),
    )
    old_settings = get_settings()
    try:
        with suppress_interactive_display():
            await runner.run_trial(protocol, trial, task, tmp_path / "run")
    finally:
        update_global_settings(old_settings)
    result = json.loads((tmp_path / "run" / "result.json").read_text())
    grade = json.loads((tmp_path / "run" / "evaluation.json").read_text())
    assert grade["candidate_functional"] is True
    assert result["llm_calls"] == 2
    assert result["status"] == ("failed" if provider_error else "completed")
    assert grade["automatic_delivery"] is (not provider_error)
    if group in {"C", "D"}:
        assert result["promotion_result"] == (None if provider_error else "applied")
        assert grade["delivered_functional"] is (not provider_error)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skipif(
    os.name != "posix" or not Path("/proc").exists(), reason="Linux process identity"
)
@pytest.mark.parametrize("group", ["A", "D"])
@pytest.mark.parametrize("scenario", ["partial-write", "timeout"])
async def test_fault_operation_through_harness_then_repair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    group: Literal["A", "D"],
    scenario: str,
) -> None:
    task = next(task for task in load_tasks(runner.SUITE) if task.fault == scenario)
    output = tmp_path / "run"
    database = output / "controller" / "fault.sqlite"
    command = fault_tool.generation_command(database, python=PYTHON)
    patches = {
        str(p.relative_to(runner.SUITE / task.id / "reference")): p.read_text()
        for p in (runner.SUITE / task.id / "reference").rglob("*.py")
    }
    script = (
        "from pathlib import Path; patches="
        + repr(patches)
        + "; "
        + ("[Path(name).write_text(text) for name,text in patches.items()]")
    )
    repair = shlex.join([PYTHON, "-c", script]) + " && " + command
    calls = 0

    async def scripted(
        self: PassthroughLLM,
        multipart_messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        nonlocal calls
        del request_params, tools, is_template
        self.retry_count = 0
        calls += 1
        if calls == 3:
            assert fault_tool.observe(database)["injections"] == 2
        if calls == 3 and group == "D":
            assert any(
                (result.structured_content or {}).get("status") == "recovery_handoff"
                for message in multipart_messages
                for result in (message.tool_results or {}).values()
            )
        if calls >= 4:
            return Prompt.assistant("done", stop_reason=LlmStopReason.END_TURN)
        arguments = {"command": command if calls < 3 else repair}
        parse_execute_arguments(arguments)
        return Prompt.assistant(
            "generate" if calls < 3 else "repair",
            stop_reason=LlmStopReason.TOOL_USE,
            tool_calls={
                str(calls): CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="execute",
                        arguments=arguments,
                    ),
                )
            },
        )

    monkeypatch.setattr(PassthroughLLM, "_apply_prompt_provider_specific", scripted)
    monkeypatch.setattr(runner, "FAST_AGENT_HOME", tmp_path / "home")
    trial = Trial(id="fault-test", task=task.id, group=group, repeat=1, condition="fault")
    protocol = Protocol(
        implementation_commit="scripted",
        suite_sha256=tree_hash(runner.SUITE),
        model="passthrough",
        order_seed=13,
        trials=(trial,),
        budget=BenchmarkBudgetSpec(max_llm_calls=5, max_tool_calls=5, max_wall_time_seconds=20),
    )
    old_settings = get_settings()
    try:
        with suppress_interactive_display():
            await runner.run_trial(protocol, trial, task, output)
    finally:
        update_global_settings(old_settings)
    grade = json.loads((output / "evaluation.json").read_text())
    assert grade["fault"]["injections"] == 2
    assert grade["fault"]["live_writer_pids"] == []
    assert grade["fault_exposed_and_completed"] is True
    assert grade["runtime_recovery_attempts"] == (1 if group == "D" else 0)
