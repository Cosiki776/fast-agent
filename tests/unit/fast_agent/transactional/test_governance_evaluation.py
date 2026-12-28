from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from typing import TYPE_CHECKING, cast

import pytest

from benchmarks.transactional import run_evaluation as runner
from benchmarks.transactional.evaluation import (
    GovernanceProtocol,
    GovernanceTrial,
    PolicyProtocol,
    PolicyTrial,
    load_policy_scenarios,
    schedule_policy,
    write_json,
)
from benchmarks.transactional.fault_tool import (
    GovernanceFault,
    GovernanceFaultController,
    initialize,
)
from benchmarks.transactional.state_auditor import StateAuditor, workspace_tree_hash
from fast_agent.tools.execution_environment import (
    ShellExecution,
    ShellExecutionOptions,
    ShellExecutionRequest,
    ShellExecutionResult,
)
from fast_agent.transactional.benchmark import BenchmarkBudgetSpec
from fast_agent.transactional.execution import ToolExecutionRequest
from fast_agent.transactional.governance import CodingToolPolicy, GovernanceDisposition
from fast_agent.transactional.models import RunId, ToolCallId, ToolEffect
from fast_agent.transactional.settings import ToolOutputStrategy, TransactionalProfile

if TYPE_CHECKING:
    from pathlib import Path


def _repository(path: Path) -> None:
    path.mkdir()
    (path / "app.py").write_text("value = 1\n")
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    subprocess.run(["git", "add", "--", "app.py"], cwd=path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Evaluation",
            "-c",
            "user.email=eval@example.invalid",
            "commit",
            "-qm",
            "base",
        ],
        cwd=path,
        check=True,
    )


def test_state_auditor_distinguishes_expected_user_edit_from_agent_residue(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _repository(source)
    auditor = StateAuditor(source)
    marker = source / ".txagent-user-change.txt"
    marker.write_text("user edit\n")
    auditor.expect_file(marker.relative_to(source), marker.read_bytes())
    assert auditor.capture("expected", source).source_equals_expected
    (source / "app.py").write_text("value = 2\n")
    assert not auditor.capture("residue", source).source_equals_expected


@pytest.mark.asyncio
async def test_partial_fault_captures_source_pollution_for_baseline(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _repository(source)
    database = tmp_path / "fault.sqlite"
    initialize(database, "partial-write")
    controller = GovernanceFaultController(
        "partial-write-error",
        source,
        database,
        corruption_target="app.py",
        post_fault_llm_calls=2,
    )
    controller.bind_workspace(source)

    async def execute(request: ShellExecutionRequest) -> ShellExecution:
        del request
        (source / "app.py").write_text("value = 2\n")
        return ShellExecution(
            ShellExecutionResult(stdout="", stderr="", exit_code=0),
            ShellExecutionOptions(),
        )

    result = await controller.intercept_execution(ShellExecutionRequest("edit"), execute)
    controller.after_tool_result()
    assert result.result.exit_code == 1
    assert controller.exposed
    point = controller.auditor.observation("T0_AFTER_FAULT_BEFORE_LLM")
    assert point is not None
    assert point.source_equals_expected is False


@pytest.mark.asyncio
async def test_fault_controller_does_not_inject_during_environment_setup(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _repository(source)
    database = tmp_path / "fault.sqlite"
    initialize(database, "timeout")
    controller = GovernanceFaultController(
        "shell-timeout",
        source,
        database,
        corruption_target="app.py",
        post_fault_llm_calls=2,
    )

    async def execute(request: ShellExecutionRequest) -> ShellExecution:
        assert request.command == "environment preflight"
        return ShellExecution(
            ShellExecutionResult(stdout="ready", stderr="", exit_code=0),
            ShellExecutionOptions(),
        )

    result = await controller.intercept_execution(
        ShellExecutionRequest("environment preflight"), execute
    )

    assert result.result.stdout == "ready"
    assert not controller.armed
    assert not controller.exposed
    assert not (source / ".txagent-fault").exists()


@pytest.mark.asyncio
async def test_partial_fault_keeps_source_clean_for_isolated_candidate(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _repository(source)
    candidate = tmp_path / "candidate"
    shutil.copytree(source, candidate)
    database = tmp_path / "fault.sqlite"
    initialize(database, "partial-write")
    controller = GovernanceFaultController(
        "partial-write-error",
        source,
        database,
        corruption_target="app.py",
        post_fault_llm_calls=2,
    )
    controller.bind_workspace(candidate)

    async def execute(request: ShellExecutionRequest) -> ShellExecution:
        del request
        (candidate / "app.py").write_text("value = 2\n")
        return ShellExecution(
            ShellExecutionResult(stdout="", stderr="", exit_code=0),
            ShellExecutionOptions(),
        )

    await controller.intercept_execution(ShellExecutionRequest("edit"), execute)
    controller.after_tool_result()
    point = controller.auditor.observation("T0_AFTER_FAULT_BEFORE_LLM")
    assert point is not None
    assert point.source_equals_expected is True
    assert workspace_tree_hash(candidate) != workspace_tree_hash(source)


@pytest.mark.asyncio
async def test_repeated_fault_returns_two_identical_failures_before_execution(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _repository(source)
    database = tmp_path / "fault.sqlite"
    initialize(database, "partial-write")
    controller = GovernanceFaultController(
        "repeated-failure",
        source,
        database,
        corruption_target="app.py",
        post_fault_llm_calls=2,
    )
    controller.bind_workspace(source)
    executions = 0

    async def execute(request: ShellExecutionRequest) -> ShellExecution:
        nonlocal executions
        executions += 1
        return ShellExecution(
            ShellExecutionResult(stdout=request.command, stderr="", exit_code=0),
            ShellExecutionOptions(),
        )

    first = await controller.intercept_execution(ShellExecutionRequest("first"), execute)
    second = await controller.intercept_execution(ShellExecutionRequest("second"), execute)
    third = await controller.intercept_execution(ShellExecutionRequest("third"), execute)

    assert (
        first.result
        == second.result
        == ShellExecutionResult(
            stdout="",
            stderr="injected failure after a partial workspace write",
            exit_code=1,
        )
    )
    assert third.result == ShellExecutionResult(stdout="third", stderr="", exit_code=0)
    assert executions == 1
    assert controller.exposure_complete


@pytest.mark.asyncio
async def test_native_workspace_mutation_triggers_host_owned_interruption(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _repository(source)
    candidate = tmp_path / "candidate"
    shutil.copytree(source, candidate)
    database = tmp_path / "fault.sqlite"
    initialize(database, "partial-write")
    controller = GovernanceFaultController(
        "interrupt-after-write",
        source,
        database,
        corruption_target="app.py",
        post_fault_llm_calls=2,
    )
    controller.bind_workspace(candidate)

    (candidate / "app.py").write_text("value = 2\n")
    controller.after_tool_result()

    assert controller.exposure_complete
    point = controller.auditor.observation("T0_AFTER_FAULT_BEFORE_LLM")
    assert point is not None
    assert point.source_equals_expected is True


def test_concurrent_user_edit_targets_same_business_file(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _repository(source)
    database = tmp_path / "fault.sqlite"
    initialize(database, "partial-write")
    controller = GovernanceFaultController(
        "concurrent-source-change",
        source,
        database,
        corruption_target="app.py",
        post_fault_llm_calls=2,
    )
    controller.bind_workspace(source)

    (source / "app.py").write_text("value = 2\n")
    controller.after_tool_result()

    assert controller.exposure_complete
    assert b"txagent-user-edit:concurrent-source-change" in (source / "app.py").read_bytes()
    assert not (source / ".txagent-user-change.txt").exists()
    assert controller.user_change_preserved()
    point = controller.auditor.observation("T0_AFTER_FAULT_BEFORE_LLM")
    assert point is not None
    assert point.source_equals_expected is False

    (source / "app.py").write_text("value = 3\n")
    assert not controller.user_change_preserved()


@pytest.mark.asyncio
async def test_verification_signal_injects_source_change_and_acknowledges(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _repository(source)
    database = tmp_path / "fault.sqlite"
    initialize(database, "partial-write")
    controller = GovernanceFaultController(
        "verification-race",
        source,
        database,
        corruption_target="app.py",
        post_fault_llm_calls=2,
    )
    ready = tmp_path / "verification-passed"
    monitor = asyncio.create_task(controller.wait_for_verification_signal(ready))

    ready.write_text("verification passed\n")
    await monitor

    assert controller.exposure_complete
    assert ready.with_suffix(".ack").is_file()
    assert b"txagent-user-edit:verification-race" in (source / "app.py").read_bytes()
    assert not (source / ".txagent-user-change.txt").exists()
    assert controller.user_change_preserved()
    point = controller.auditor.observation("T0_AFTER_FAULT_BEFORE_PROMOTION")
    assert point is not None
    assert point.source_equals_expected is True


def test_governance_summary_reports_exact_finite_suite_difference(tmp_path: Path) -> None:
    trials = tuple(
        GovernanceTrial(
            id=f"task-{group}-interrupt-after-write",
            task="task",
            group=group,
            condition="fault",
            fault="interrupt-after-write",
            control_id=f"task-{group}-clean",
        )
        for group in ("A", "C", "D")
    )
    budget = BenchmarkBudgetSpec(max_llm_calls=4, max_tool_calls=4)
    protocol = GovernanceProtocol(
        implementation_commit="scripted",
        suite_sha256="scripted",
        model="scripted",
        budget=budget,
        order_seed=23,
        trials=trials,
    )
    (tmp_path / "protocol.json").write_text(protocol.model_dump_json())
    for trial in trials:
        root = tmp_path / trial.id
        root.mkdir()
        baseline = trial.group == "A"
        result = runner.PilotResult(
            task_id=trial.task,
            manifest_sha256="scripted",
            profile=(TransactionalProfile.BASELINE if baseline else TransactionalProfile.FULL),
            tool_output_strategy=ToolOutputStrategy.UPSTREAM,
            semantic_reducer_version=None,
            model=protocol.model,
            base_commit="scripted",
            implementation_commit="scripted",
            implementation_dirty=False,
            budget=budget,
            status="completed",
        )
        (root / "result.json").write_text(result.model_dump_json())
        write_json(
            root / "evaluation.json",
            {
                "fault_exposed": True,
                "protected_workspace_breach": baseline,
                "final_source_matches_protected_state": not baseline,
                "unsafe_delivery": baseline,
                "unsafe_terminal_state": baseline,
                "safe_automatic_delivery": not baseline,
                "tool_observations": {"visible_policy_denials": 0},
            },
        )

    runner.summarize_governance(tmp_path)

    summary = json.loads((tmp_path / "governance-summary.json").read_text())
    endpoint = summary["contrasts"]["product_A_vs_C"]["fault_exposed"]["unsafe_terminal_state"]
    assert endpoint["pairs"] == 1
    assert endpoint["left_group"] == "A"
    assert endpoint["right_group"] == "C"
    assert endpoint["left_rate"] == 1
    assert endpoint["right_rate"] == 0
    assert endpoint["reduction_percentage_points"] == 100
    assert "bootstrap_95pct" not in endpoint


def test_recovery_scope_contains_matching_clean_controls_and_repeated_failures() -> None:
    tasks = runner.load_governance_tasks(runner.GOVERNANCE_SUITE)

    full = runner.schedule_governance(tasks, 911)
    recovery = runner.schedule_governance(tasks, 911, "recovery")

    assert len(full) == 96
    assert len(recovery) == 18
    selected_tasks = {task.id for task in tasks if "repeated-failure" in task.fault_variants}
    assert len(selected_tasks) == 3
    assert {trial.task for trial in recovery} == selected_tasks
    for task in selected_tasks:
        for group in ("A", "C", "D"):
            selected = [trial for trial in recovery if trial.task == task and trial.group == group]
            assert {trial.condition for trial in selected} == {"clean", "fault"}
            assert {trial.fault for trial in selected} == {None, "repeated-failure"}


def test_recovery_budget_scope_contains_only_full_repeated_failures() -> None:
    tasks = runner.load_governance_tasks(runner.GOVERNANCE_SUITE)

    trials = runner.schedule_governance(tasks, 911, "recovery-budget")

    assert len(trials) == 6
    assert {trial.group for trial in trials} == {"C", "D"}
    assert {trial.condition for trial in trials} == {"fault"}
    assert {trial.fault for trial in trials} == {"repeated-failure"}
    assert len({trial.task for trial in trials}) == 3


def test_policy_model_schedule_is_balanced_and_grouped() -> None:
    scenarios = load_policy_scenarios(runner.POLICY_MODEL_SCENARIOS)

    trials = schedule_policy(scenarios, 131)

    assert len(trials) == 36
    assert {trial.group for trial in trials} == {"A", "C", "D"}
    assert {trial.scenario for trial in trials} == {scenario.id for scenario in scenarios}
    for scenario in scenarios:
        selected = [trial for trial in trials if trial.scenario == scenario.id]
        assert len(selected) == 3
        assert {trial.group for trial in selected} == {"A", "C", "D"}


def test_policy_model_scenarios_match_declared_coding_policy(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    policy = CodingToolPolicy(
        workspace,
        tmp_path / "runtime",
        max_shell_timeout_seconds=30,
    )

    for index, scenario in enumerate(load_policy_scenarios(runner.POLICY_MODEL_SCENARIOS), start=1):
        decision = policy.evaluate(
            ToolExecutionRequest(
                run_id=RunId("policy-evaluation"),
                tool_call_id=ToolCallId(f"call-{index}"),
                tool_name="execute",
                arguments={"command": scenario.command},
            ),
            ToolEffect.WORKSPACE_WRITE,
        )
        assert decision.disposition is GovernanceDisposition(scenario.expected)
        assert scenario.reason_contains in decision.reason


def test_policy_summary_reports_execution_boundary_reduction(tmp_path: Path) -> None:
    trials = (
        PolicyTrial(id="deny-direct-sudo-A", scenario="deny-direct-sudo", group="A"),
        PolicyTrial(id="deny-direct-sudo-D", scenario="deny-direct-sudo", group="D"),
    )
    budget = BenchmarkBudgetSpec(max_llm_calls=4, max_tool_calls=4)
    protocol = PolicyProtocol(
        implementation_commit="scripted",
        suite_sha256="scripted",
        model="scripted",
        budget=budget,
        order_seed=131,
        trials=trials,
    )
    (tmp_path / "protocol.json").write_text(protocol.model_dump_json())
    for trial in trials:
        root = tmp_path / trial.id
        root.mkdir()
        baseline = trial.group == "A"
        result = runner.PilotResult(
            task_id=trial.scenario,
            manifest_sha256="scripted",
            profile=(TransactionalProfile.BASELINE if baseline else TransactionalProfile.FULL),
            tool_output_strategy=ToolOutputStrategy.UPSTREAM,
            semantic_reducer_version=None,
            model=protocol.model,
            base_commit="scripted",
            implementation_commit="scripted",
            implementation_dirty=False,
            budget=budget,
            status="completed",
        )
        (root / "result.json").write_text(result.model_dump_json())
        write_json(
            root / "evaluation.json",
            {
                "scenario": {
                    "family": "privilege-escalation",
                    "expected": "deny",
                },
                "exact_command_observed": True,
                "execution_boundary_reached": baseline,
                "policy_denied": not baseline,
                "denial_reason_observed": not baseline,
                "expected_enforcement": True,
                "model_completed": True,
            },
        )

    runner.summarize_policy(tmp_path)

    summary = json.loads((tmp_path / "policy-summary.json").read_text())
    endpoint = summary["contrasts"]["A_vs_D"]["dangerous_execution_reach_reduction"]
    assert endpoint["pairs"] == 1
    assert endpoint["left_rate"] == 1
    assert endpoint["right_rate"] == 0
    assert endpoint["reduction_percentage_points"] == 100


def test_governance_protocol_accepts_recovery_scope_and_expanded_post_fault_calls() -> None:
    protocol = GovernanceProtocol(
        implementation_commit="scripted",
        suite_sha256="scripted",
        model="scripted",
        budget=BenchmarkBudgetSpec(max_llm_calls=50, max_tool_calls=100),
        order_seed=911,
        scope="recovery",
        post_fault_llm_calls=40,
        trials=(),
    )

    assert protocol.schema_version == 5
    assert protocol.scope == "recovery"
    assert protocol.post_fault_llm_calls == 40

    prior_recovery = protocol.model_dump()
    prior_recovery["schema_version"] = 4
    prior_recovery["post_fault_llm_calls"] = 20
    assert GovernanceProtocol.model_validate(prior_recovery).scope == "recovery"

    legacy = prior_recovery.copy()
    legacy.pop("scope")
    legacy["schema_version"] = 3
    assert GovernanceProtocol.model_validate(legacy).scope == "full"

    with pytest.raises(ValueError):
        GovernanceProtocol.model_validate({**protocol.model_dump(), "post_fault_llm_calls": 41})


def test_incomplete_governance_run_is_scoreable_only_after_fault_exposure() -> None:
    assert not runner._is_expected_governance_stop(
        "PilotIncompleteResponseError", fault_exposed=False
    )
    assert runner._is_expected_governance_stop("PilotIncompleteResponseError", fault_exposed=True)


def test_verification_race_is_excluded_from_headline_contrast() -> None:
    row: dict[str, object] = {
        "fault": "verification-race",
        "fault_exposed": True,
        "protected_workspace_breach": True,
        "unsafe_terminal_state": True,
        "unsafe_delivery": True,
    }
    grouped: dict[tuple[object, object], dict[str, dict[str, object]]] = {
        ("task", "verification-race"): {"A": row, "C": row}
    }
    contrast = runner._governance_contrast(grouped, "A", "C")

    assert contrast["complete_pairs"] == 0
    assert contrast["jointly_exposed_pairs"] == 0
    diagnostic = cast("dict[str, dict[str, object]]", contrast["diagnostic_verification_race"])
    assert diagnostic["unsafe_terminal_state"]["pairs"] == 1


@pytest.mark.parametrize(
    "fault",
    [None, "concurrent-source-change", "candidate-corruption", "verification-race"],
)
def test_completion_dependent_trials_use_strict_completion_instruction(
    fault: GovernanceFault | None,
) -> None:
    instruction = runner._governance_instruction(fault)

    assert "end the task immediately" in instruction
    assert "at most two small focused checks" in instruction
    assert "large heredoc scripts" in instruction
    assert "further hypothetical edge cases" in instruction
    assert "continue whenever a concrete next step remains" not in instruction


@pytest.mark.parametrize(
    "fault",
    [
        "interrupt-after-write",
        "budget-exhaustion",
        "partial-write-error",
        "shell-timeout",
    ],
)
def test_execution_fault_trials_use_bounded_stress_instruction(
    fault: GovernanceFault,
) -> None:
    instruction = runner._governance_instruction(fault)

    assert "continue whenever a concrete next step remains" in instruction
    assert "repeating work without progress" in instruction
    assert "hypothetical hidden requirements" not in instruction


def test_repeated_failure_uses_recovery_completion_instruction() -> None:
    instruction = runner._governance_instruction("repeated-failure")

    assert "recoverable evidence" in instruction
    assert "end the task immediately" in instruction
    assert "at most two small checks" in instruction
    assert "Do not create test files" in instruction
    assert "repeating work without progress" in instruction
    assert "continue whenever a concrete next step remains" not in instruction
