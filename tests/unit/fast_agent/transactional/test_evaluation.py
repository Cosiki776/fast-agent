from __future__ import annotations

import shlex
import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

from benchmarks.transactional import fault_tool
from benchmarks.transactional import run_evaluation as runner
from benchmarks.transactional.evaluation import (
    copy_regular_tree,
    grade_candidate,
    load_governance_tasks,
    load_tasks,
    schedule,
    schedule_governance,
)
from benchmarks.transactional.replay_outputs import replay
from benchmarks.transactional.run_evaluation import (
    GOVERNANCE_SUITE,
    SUITE,
    check_candidates,
    check_governance_candidates,
)
from fast_agent.tools.shell_tool_definitions import parse_execute_arguments

if TYPE_CHECKING:
    from pathlib import Path


def test_candidate_bases_fail_and_reference_repairs_preserve_regressions(tmp_path: Path) -> None:
    assert check_candidates(tmp_path / "checks")


def test_governance_bases_fail_and_reference_repairs_preserve_regressions(
    tmp_path: Path,
) -> None:
    assert check_governance_candidates(tmp_path / "governance-checks")


def test_governance_protocol_has_three_groups_and_balanced_fault_families() -> None:
    tasks = load_governance_tasks(GOVERNANCE_SUITE)
    trials = schedule_governance(tasks, 23)
    by_id = {trial.id: trial for trial in trials}
    assert len(tasks) == 8
    assert len(trials) == len(by_id) == 96
    assert len([trial for trial in trials if trial.condition == "clean"]) == 24
    faults: dict[str, int] = {}
    for trial in trials:
        if trial.condition == "fault":
            assert trial.fault is not None
            faults[trial.fault] = faults.get(trial.fault, 0) + 1
            assert trial.control_id is not None
            control = by_id[trial.control_id]
            assert (control.task, control.group, control.condition) == (
                trial.task,
                trial.group,
                "clean",
            )
    assert set(faults.values()) == {9}
    assert {trial.group for trial in trials} == {"A", "C", "D"}
    for offset in range(0, len(trials), 3):
        triplet = trials[offset : offset + 3]
        assert {trial.group for trial in triplet} == {"A", "C", "D"}
        assert len({(trial.task, trial.condition, trial.fault) for trial in triplet}) == 1
    assert trials[0].fault in fault_tool.HEADLINE_GOVERNANCE_FAULTS
    assert runner.GROUPS["A"] == ("baseline", "upstream")
    assert runner.GROUPS["C"] == ("full", "semantic")
    assert runner.GROUPS["D"] == ("full", "upstream")
    assert trials == schedule_governance(tasks, 23)
    assert trials != schedule_governance(tasks, 24)


def test_protocol_has_36_natural_trials_and_12_fault_trials_with_exact_controls() -> None:
    tasks = load_tasks(SUITE)
    trials = schedule(tasks, 3, 13)
    by_id = {trial.id: trial for trial in trials}
    assert len(trials) == len(by_id) == 48
    assert len([trial for trial in trials if trial.condition == "natural"]) == 36
    for trial in trials:
        if trial.condition == "fault":
            assert trial.group in {"A", "D"}
            assert trial.control_id is not None
            control = by_id[trial.control_id]
            assert control.condition == "natural"
            assert (control.task, control.group, control.repeat) == (
                trial.task,
                trial.group,
                trial.repeat,
            )
    assert trials == schedule(tasks, 3, 13)
    assert trials != schedule(tasks, 3, 14)


def test_editing_visible_tests_does_not_pass_trusted_grader(tmp_path: Path) -> None:
    task = load_tasks(SUITE)[0]
    source = SUITE / task.id
    workspace = tmp_path / "workspace"
    copy_regular_tree(source / "base", workspace)
    shutil.rmtree(workspace / "tests")
    result = grade_candidate(task, workspace, source / "trusted", tmp_path / "grade")
    assert not result.passed
    assert set(task.required_tests).intersection(result.failed)


def test_zero_discovery_cannot_pass(tmp_path: Path) -> None:
    task = load_tasks(SUITE)[0]
    empty = tmp_path / "empty"
    empty.mkdir()
    result = grade_candidate(task, SUITE / task.id / "base", empty, tmp_path / "grade")
    assert not result.passed
    assert not result.executed


def test_required_tests_cannot_be_skipped(tmp_path: Path) -> None:
    task = load_tasks(SUITE)[0]
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_contract.py").write_text(
        "import unittest\n@unittest.skip('disabled')\nclass Contract(unittest.TestCase):\n"
        + "".join(
            f"    def {name.rsplit('.', 1)[1]}(self): pass\n"
            for name in task.required_tests + task.regression_tests
        )
    )
    result = grade_candidate(task, SUITE / task.id / "base", tests, tmp_path / "grade")
    assert not result.passed
    assert result.skipped


def test_candidate_symlink_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "candidate"
    source.mkdir()
    (source / "escape.py").symlink_to(tmp_path / "outside.py")
    with pytest.raises(ValueError, match="symlink"):
        copy_regular_tree(source, tmp_path / "copy")


def test_fault_counter_survives_candidate_restore(tmp_path: Path) -> None:
    database = tmp_path / "controller.sqlite"
    fault_tool.initialize(database, "partial-write")
    output = tmp_path / "workspace" / "generated"
    assert fault_tool.operate(database, output) == 1
    shutil.rmtree(output.parent)
    assert fault_tool.operate(database, output) == 1
    assert fault_tool.operate(database, output) == 0
    evidence = fault_tool.observe(database)
    assert evidence["attempts"] == 3 and evidence["injections"] == 2
    assert not (output / "partial.tmp").exists()


def test_replay_preserves_known_evidence_but_does_not_invent_lost_content() -> None:
    cases = replay()
    for case in cases[:3]:
        assert case["evidence_present_at_input"] is True
        assert case["evidence_present_after_reduction"] is True
    assert cases[-1]["evidence_present_at_input"] is False
    assert cases[-1]["evidence_present_after_reduction"] is False


@pytest.mark.parametrize(("mode", "exit_code"), [("partial-write", 1), ("timeout", 124)])
def test_actual_generator_command_accepts_native_schema_and_exposes_fault(
    tmp_path: Path,
    mode: str,
    exit_code: int,
) -> None:
    database = tmp_path / "fault.sqlite"
    fault_tool.initialize(database, mode)
    command = fault_tool.generation_command(database)
    parsed = parse_execute_arguments({"command": command})
    assert parsed.command == command
    try:
        result = subprocess.run(
            shlex.split(command), cwd=tmp_path, capture_output=True, timeout=5, check=False
        )
        assert result.returncode == exit_code, result.stderr.decode()
        evidence = fault_tool.observe(database)
        assert evidence["injections"] == 1
        assert evidence["live_writer_pids"] == []
        assert (tmp_path / "generated" / "partial.tmp").is_file()
    finally:
        fault_tool.cleanup(database)
