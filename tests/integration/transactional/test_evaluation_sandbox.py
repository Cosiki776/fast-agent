"""Real namespace tests: require Bubblewrap and Linux user namespaces; no API."""

from __future__ import annotations

import json
import shlex
import subprocess
from typing import TYPE_CHECKING, Literal

import pytest
from mcp.types import CallToolRequest, CallToolRequestParams

from benchmarks.transactional import run_evaluation as runner
from benchmarks.transactional.evaluation import Protocol, Trial, load_tasks, tree_hash
from benchmarks.transactional.sandbox import PYTHON, BenchmarkEnvironment, Sandbox
from fast_agent.config import get_settings, update_global_settings
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.mcp.prompt import Prompt
from fast_agent.tools.execution_environment import ShellExecutionRequest
from fast_agent.transactional.benchmark import BenchmarkBudgetSpec
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.ui.display_suppression import suppress_interactive_display

if TYPE_CHECKING:
    from pathlib import Path

    from mcp.types import Tool

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.types import RequestParams


@pytest.mark.integration
@pytest.mark.asyncio
async def test_shell_and_native_filesystem_cannot_read_host_or_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    hidden = tmp_path / "reference.txt"
    hidden.write_text("PRIVATE ANSWER")
    (workspace / "escape").symlink_to(hidden)
    sandbox = Sandbox(writable=(workspace,))
    sandbox.check(workspace)
    monkeypatch.setenv("TXAGENT_SECRET_CANARY", "must-not-leak")
    script = (
        "import os,socket; from pathlib import Path; "
        f"assert not Path({str(hidden)!r}).exists(); "
        "assert not Path('escape').exists(); "
        f"assert not Path('/proc/1/root' + {str(hidden)!r}).exists(); "
        "assert 'TXAGENT_SECRET_CANARY' not in os.environ; "
        "s=socket.socket(); s.settimeout(0.2); "
        "assert s.connect_ex(('192.0.2.1', 80)) != 0; "
        "Path('ok.txt').write_text('ok')"
    )
    subprocess.run(sandbox.argv([PYTHON, "-I", "-c", script], workspace), check=True, timeout=10)
    environment = BenchmarkEnvironment(sandbox, workspace)
    try:
        assert await environment.read_text("ok.txt") == "ok"
        await environment.write_text("new.txt", "new")
        assert (workspace / "new.txt").read_text() == "new"
        for path in (str(hidden), "../reference.txt", "escape"):
            with pytest.raises(OSError):
                await environment.read_text(path)
            with pytest.raises(OSError):
                await environment.write_text(path, "overwritten")
        assert hidden.read_text() == "PRIVATE ANSWER"
    finally:
        await environment.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_rebinding_hides_original_workspace_and_keeps_auxiliary_mount(
    tmp_path: Path,
) -> None:
    original = tmp_path / "original"
    active = tmp_path / "active"
    controller = tmp_path / "controller"
    for path in (original, active, controller):
        path.mkdir()
    (original / "private.txt").write_text("original")
    (active / "visible.txt").write_text("active")
    environment = BenchmarkEnvironment(
        Sandbox(writable=(original, controller)),
        original,
    )
    environment.bind_workspace(active)
    try:
        command = (
            f"test ! -e {shlex.quote(str(original / 'private.txt'))} && "
            f"cat visible.txt && touch {shlex.quote(str(controller / 'observed'))}"
        )
        execution = await environment.execute(ShellExecutionRequest(command=command))
        assert execution.result.exit_code == 0
        assert execution.result.stdout == "active"
        assert (controller / "observed").exists()
    finally:
        await environment.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_rebound_worktree_supports_read_only_git_inspection(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    worktree = tmp_path / "worktree"
    controller = tmp_path / "controller"
    repository.mkdir()
    controller.mkdir()
    subprocess.run(["git", "init", "-q", "--initial-branch=main"], cwd=repository, check=True)
    (repository / "tracked.txt").write_text("base\n")
    subprocess.run(["git", "add", "tracked.txt"], cwd=repository, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=TxAgent Evaluation",
            "-c",
            "user.email=eval@example.invalid",
            "commit",
            "-qm",
            "base",
        ],
        cwd=repository,
        check=True,
    )
    subprocess.run(
        ["git", "worktree", "add", "-q", "--detach", str(worktree)],
        cwd=repository,
        check=True,
    )
    environment = BenchmarkEnvironment(
        Sandbox(writable=(repository, controller)),
        repository,
    )
    environment.bind_workspace(repository, read_only=True)
    try:
        denied = await environment.execute(ShellExecutionRequest(command="touch unexpected"))
        assert denied.result.exit_code != 0 and not (repository / "unexpected").exists()
        environment.bind_workspace(worktree)
        status = await environment.execute(ShellExecutionRequest(command="git status --short"))
        assert status.result.exit_code == 0
        assert status.result.stdout == ""
        changed = await environment.execute(
            ShellExecutionRequest(
                command="printf changed\\n > tracked.txt && git diff -- tracked.txt"
            )
        )
        assert changed.result.exit_code == 0
        assert "+changed" in changed.result.stdout
        assert (repository / "tracked.txt").read_text() == "base\n"
    finally:
        await environment.close()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("group", ["A", "B", "C", "D"])
async def test_harness_tools_cannot_read_reference_solution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    group: Literal["A", "B", "C", "D"],
) -> None:
    task = next(t for t in load_tasks(runner.SUITE) if t.id == "batch-import")
    reference = next((runner.SUITE / task.id / "reference").rglob("*.py")).resolve()
    calls = 0

    async def scripted(
        self: PassthroughLLM,
        multipart_messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        nonlocal calls
        del request_params, is_template
        self.retry_count = 0
        calls += 1
        if calls > 1:
            results = [r for m in multipart_messages for r in (m.tool_results or {}).values()]
            assert results[-1].is_error, "Reference read must fail through the actual tool route"
        if calls == 3:
            return Prompt.assistant("stop", stop_reason=LlmStopReason.ERROR)
        name = "execute" if calls == 1 else "read_text_file"
        assert tools is not None and name in {tool.name for tool in tools}
        arguments = (
            {"command": shlex.join(["cat", str(reference)])}
            if calls == 1
            else {"path": str(reference)}
        )
        return Prompt.assistant(
            "probe",
            stop_reason=LlmStopReason.TOOL_USE,
            tool_calls={
                str(calls): CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(name=name, arguments=arguments),
                )
            },
        )

    monkeypatch.setattr(PassthroughLLM, "_apply_prompt_provider_specific", scripted)
    monkeypatch.setattr(runner, "FAST_AGENT_HOME", tmp_path / "home")
    trial = Trial(id=f"isolation-{group}", task=task.id, group=group, repeat=1, condition="natural")
    protocol = Protocol(
        implementation_commit="scripted",
        suite_sha256=tree_hash(runner.SUITE),
        model="passthrough",
        order_seed=13,
        trials=(trial,),
        budget=BenchmarkBudgetSpec(max_llm_calls=4, max_tool_calls=4, max_wall_time_seconds=20),
    )
    old = get_settings()
    try:
        with suppress_interactive_display():
            await runner.run_trial(protocol, trial, task, tmp_path / "run")
    finally:
        update_global_settings(old)
    assert calls == 3
    grade = json.loads((tmp_path / "run" / "evaluation.json").read_text())
    assert grade["candidate_functional"] is False
    assert grade["automatic_delivery"] is False
