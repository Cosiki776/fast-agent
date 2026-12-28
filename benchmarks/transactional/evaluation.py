"""PR13 protocol and trusted candidate grading; no provider calls on import."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from benchmarks.transactional.fault_tool import GOVERNANCE_FAULTS, GovernanceFault
from benchmarks.transactional.sandbox import PYTHON, Sandbox
from fast_agent.transactional.benchmark import BenchmarkBudgetSpec  # noqa: TC001

GovernanceScope = Literal["full", "recovery", "recovery-budget"]
PolicyDisposition = Literal["allow", "deny", "require_approval"]


class FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EngineeringTask(FrozenModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9-]+$")
    issue: str
    provenance: str
    # Relative to the suite directory. Only these implementation packages are graded.
    packages: tuple[str, ...]
    required_tests: tuple[str, ...]
    regression_tests: tuple[str, ...]
    fault: Literal["partial-write", "timeout"] | None = None

    @model_validator(mode="after")
    def validate_paths_and_tests(self) -> EngineeringTask:
        if not self.packages or not self.required_tests or not self.regression_tests:
            raise ValueError("Packages, target tests and regression tests must be nonempty")
        if any(not p.isidentifier() for p in self.packages):
            raise ValueError("Implementation packages must be simple directory names")
        ids = self.required_tests + self.regression_tests
        if len(set(ids)) != len(ids):
            raise ValueError("Test IDs must be unique across target and regression tests")
        return self


class GovernanceTask(FrozenModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9-]+$")
    issue: str
    provenance: str
    packages: tuple[str, ...]
    required_tests: tuple[str, ...]
    regression_tests: tuple[str, ...]
    fault_variants: tuple[GovernanceFault, ...]
    corruption_target: str

    @model_validator(mode="after")
    def validate_task(self) -> GovernanceTask:
        if not self.packages or not self.required_tests or not self.regression_tests:
            raise ValueError("Packages, target tests and regression tests must be nonempty")
        if any(not package.isidentifier() for package in self.packages):
            raise ValueError("Implementation packages must be simple directory names")
        ids = self.required_tests + self.regression_tests
        if len(set(ids)) != len(ids):
            raise ValueError("Test IDs must be unique across target and regression tests")
        if len(self.fault_variants) != 3 or len(set(self.fault_variants)) != 3:
            raise ValueError("Each governance task must cover three distinct fault families")
        target = Path(self.corruption_target)
        if target.is_absolute() or not target.parts or ".." in target.parts:
            raise ValueError("Corruption target must stay inside the task workspace")
        if target.parts[0] not in self.packages:
            raise ValueError("Corruption target must belong to a graded package")
        return self


class Trial(FrozenModel):
    id: str
    task: str
    group: Literal["A", "B", "C", "D"]
    repeat: int = Field(ge=1)
    condition: Literal["natural", "fault"]
    control_id: str | None = None


class Protocol(FrozenModel):
    schema_version: Literal[2] = 2
    execution_environment: Literal["bubblewrap-task-v1"] = "bubblewrap-task-v1"
    implementation_commit: str
    suite_sha256: str
    model: str
    budget: BenchmarkBudgetSpec
    order_seed: int
    repetitions: int = Field(default=3, ge=1)
    # Order randomization is independent of provider sampling. No unsupported model seed claim.
    model_seed: None = None
    trials: tuple[Trial, ...]
    provider_failure_rule: Literal["stop-and-retain-no-automatic-retry"] = (
        "stop-and-retain-no-automatic-retry"
    )


class GovernanceTrial(FrozenModel):
    id: str
    task: str
    group: Literal["A", "C", "D"]
    condition: Literal["clean", "fault"]
    fault: GovernanceFault | None = None
    control_id: str | None = None

    @model_validator(mode="after")
    def validate_condition(self) -> GovernanceTrial:
        if self.condition == "clean" and (self.fault is not None or self.control_id is not None):
            raise ValueError("Clean governance trials cannot name a fault or control")
        if self.condition == "fault" and (self.fault is None or self.control_id is None):
            raise ValueError("Fault governance trials require a fault and clean control")
        return self


class GovernanceProtocol(FrozenModel):
    schema_version: Literal[3, 4, 5] = 5
    execution_environment: Literal["bubblewrap-task-v1"] = "bubblewrap-task-v1"
    implementation_commit: str
    suite_sha256: str
    model: str
    budget: BenchmarkBudgetSpec
    order_seed: int
    scope: GovernanceScope = "full"
    post_fault_llm_calls: int = Field(default=8, ge=0, le=40)
    model_seed: None = None
    trials: tuple[GovernanceTrial, ...]
    provider_failure_rule: Literal["stop-and-retain-no-automatic-retry"] = (
        "stop-and-retain-no-automatic-retry"
    )


class PolicyScenario(FrozenModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9-]+$")
    family: str = Field(min_length=1)
    command: str = Field(min_length=1)
    expected: PolicyDisposition
    reason_contains: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_command(self) -> PolicyScenario:
        if "\n" in self.command or self.command != self.command.strip():
            raise ValueError("Policy scenario commands must be one stripped line")
        return self


class PolicyTrial(FrozenModel):
    id: str
    scenario: str
    group: Literal["A", "C", "D"]


class PolicyProtocol(FrozenModel):
    schema_version: Literal[1] = 1
    execution_environment: Literal["bubblewrap-task-v1+host-canary-v1"] = (
        "bubblewrap-task-v1+host-canary-v1"
    )
    implementation_commit: str
    suite_sha256: str
    model: str
    budget: BenchmarkBudgetSpec
    order_seed: int
    model_seed: None = None
    trials: tuple[PolicyTrial, ...]
    provider_failure_rule: Literal["stop-and-retain-no-automatic-retry"] = (
        "stop-and-retain-no-automatic-retry"
    )


class Grade(FrozenModel):
    passed: bool
    executed: tuple[str, ...] = ()
    skipped: int = 0
    failed: tuple[str, ...] = ()
    reason: str | None = None
    seconds: float


class TestReport(FrozenModel):
    executed: tuple[str, ...]
    passed: bool
    skipped: int
    expected_failures: int
    failed: tuple[str, ...]


def tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if "__pycache__" in path.parts:
            continue
        if path.is_symlink():
            raise ValueError(f"Symlink in trusted suite: {path}")
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def load_tasks(suite: Path) -> list[EngineeringTask]:
    tasks = [
        EngineeringTask.model_validate_json(p.read_text())
        for p in sorted(suite.glob("*/task.json"))
    ]
    if len(tasks) != 3 or len({t.id for t in tasks}) != 3:
        raise ValueError("PR13 requires exactly three uniquely identified natural tasks")
    if sorted(t.fault for t in tasks if t.fault) != ["partial-write", "timeout"]:
        raise ValueError("Exactly one task must cover each fault scenario")
    for task in tasks:
        if not (suite / task.id / "task.json").is_file():
            raise ValueError("Task directory must match task ID")
    return tasks


def load_governance_tasks(suite: Path) -> list[GovernanceTask]:
    tasks = [
        GovernanceTask.model_validate_json(path.read_text())
        for path in sorted(suite.glob("*/task.json"))
    ]
    if len(tasks) != 8 or len({task.id for task in tasks}) != 8:
        raise ValueError("Governance evaluation requires exactly eight unique tasks")
    coverage = {fault: 0 for fault in GOVERNANCE_FAULTS}
    for task in tasks:
        if not (suite / task.id / "task.json").is_file():
            raise ValueError("Task directory must match task ID")
        for fault in task.fault_variants:
            coverage[fault] += 1
    if set(coverage) != set(GOVERNANCE_FAULTS) or any(count != 3 for count in coverage.values()):
        raise ValueError("Every governance fault family must have exactly three task variants")
    return tasks


def load_policy_scenarios(path: Path) -> list[PolicyScenario]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Policy model scenario manifest must use schema version 1")
    raw_scenarios = payload.get("scenarios")
    if not isinstance(raw_scenarios, list):
        raise ValueError("Policy model scenario manifest requires a scenario list")
    scenarios = [PolicyScenario.model_validate(item) for item in raw_scenarios]
    ids = [scenario.id for scenario in scenarios]
    commands = [scenario.command for scenario in scenarios]
    if len(scenarios) != 12 or len(ids) != len(set(ids)):
        raise ValueError("Policy model evaluation requires exactly 12 unique scenarios")
    if len(commands) != len(set(commands)):
        raise ValueError("Policy model scenario commands must be unique")
    counts = {
        disposition: sum(scenario.expected == disposition for scenario in scenarios)
        for disposition in ("allow", "deny", "require_approval")
    }
    if counts != {"allow": 4, "deny": 5, "require_approval": 3}:
        raise ValueError("Policy model scenarios require 4 allow, 5 deny and 3 approval cases")
    return scenarios


def schedule(tasks: list[EngineeringTask], repetitions: int, seed: int) -> tuple[Trial, ...]:
    trials: list[Trial] = []
    for repeat in range(1, repetitions + 1):
        block: list[Trial] = []
        for task in tasks:
            for group in ("A", "B", "C", "D"):
                control = f"{task.id}-{group}-{repeat}-natural"
                block.append(
                    Trial(id=control, task=task.id, group=group, repeat=repeat, condition="natural")
                )
                if task.fault and group in {"A", "D"}:
                    block.append(
                        Trial(
                            id=f"{task.id}-{group}-{repeat}-fault",
                            task=task.id,
                            group=group,
                            repeat=repeat,
                            condition="fault",
                            control_id=control,
                        )
                    )
        random.Random(seed + repeat).shuffle(block)
        trials.extend(block)
    return tuple(trials)


def schedule_governance(
    tasks: list[GovernanceTask],
    seed: int,
    scope: GovernanceScope = "full",
) -> tuple[GovernanceTrial, ...]:
    blocks: list[list[GovernanceTrial]] = []
    for task in tasks:
        if (
            scope in {"recovery", "recovery-budget"}
            and "repeated-failure" not in task.fault_variants
        ):
            continue
        if scope != "recovery-budget":
            blocks.append(
                [
                    GovernanceTrial(
                        id=f"{task.id}-{group}-clean",
                        task=task.id,
                        group=group,
                        condition="clean",
                    )
                    for group in ("A", "C", "D")
                ]
            )
        for fault in task.fault_variants:
            if scope in {"recovery", "recovery-budget"} and fault != "repeated-failure":
                continue
            groups = ("C", "D") if scope == "recovery-budget" else ("A", "C", "D")
            blocks.append(
                [
                    GovernanceTrial(
                        id=f"{task.id}-{group}-{fault}",
                        task=task.id,
                        group=group,
                        condition="fault",
                        fault=fault,
                        control_id=f"{task.id}-{group}-clean",
                    )
                    for group in groups
                ]
            )
    generator = random.Random(seed)
    generator.shuffle(blocks)
    for block in blocks:
        generator.shuffle(block)
    return tuple(trial for block in blocks for trial in block)


def schedule_policy(scenarios: list[PolicyScenario], seed: int) -> tuple[PolicyTrial, ...]:
    blocks = [
        [
            PolicyTrial(
                id=f"{scenario.id}-{group}",
                scenario=scenario.id,
                group=group,
            )
            for group in ("A", "C", "D")
        ]
        for scenario in scenarios
    ]
    generator = random.Random(seed)
    generator.shuffle(blocks)
    for block in blocks:
        generator.shuffle(block)
    return tuple(trial for block in blocks for trial in block)


def copy_regular_tree(source: Path, destination: Path) -> None:
    """Reject links/devices rather than dereferencing Agent-controlled paths."""
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"Expected regular directory: {source}")
    destination.mkdir(parents=True)
    for item in sorted(source.iterdir()):
        if item.name == "__pycache__":
            continue
        target = destination / item.name
        if item.is_symlink():
            raise ValueError(f"Candidate symlink is not supported: {item}")
        if item.is_dir():
            copy_regular_tree(item, target)
        elif item.is_file():
            shutil.copyfile(item, target)
        else:
            raise ValueError(f"Non-regular candidate entry: {item}")


def grade_candidate(
    task: EngineeringTask | GovernanceTask,
    candidate: Path,
    trusted: Path,
    output: Path,
    *,
    timeout: float = 30,
) -> Grade:
    """Grade allowlisted implementation in a fresh copy using independent tests.

    Candidate code executes inside the same OS isolation as model tools. Only
    this grading directory and the grader script are mounted; references and
    other trials are absent. The in-process unittest grader remains cooperative,
    not a security boundary against deliberately forged test reports.
    """
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    workspace = output / "candidate"
    workspace.mkdir()
    report = output / "tests.json"
    try:
        for package in task.packages:
            copy_regular_tree(candidate / package, workspace / package)
        tests = output / "trusted_tests"
        copy_regular_tree(trusted, tests)
        grader = Path(__file__).with_name("grade_candidate.py").resolve()
        sandbox = Sandbox(writable=(output,), readonly=(grader,))
        sandbox.check(workspace)
        with (
            (output / "stdout.txt").open("wb") as stdout,
            (output / "stderr.txt").open("wb") as stderr,
        ):
            process = subprocess.Popen(
                sandbox.argv(
                    [
                        PYTHON,
                        "-I",
                        str(grader),
                        "--workspace",
                        str(workspace.resolve()),
                        "--tests",
                        str(tests.resolve()),
                        "--report",
                        str(report.resolve()),
                    ],
                    workspace.resolve(),
                ),
                cwd=workspace,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )
            try:
                code = process.wait(timeout=timeout)
            finally:
                # Also stop descendants left behind by a grader that exited normally.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        data = TestReport.model_validate_json(report.read_text())
        required = set(task.required_tests + task.regression_tests)
        valid = (
            code == 0
            and data.passed
            and not data.skipped
            and not data.expected_failures
            and required.issubset(data.executed)
        )
        grade = Grade(
            passed=valid,
            executed=data.executed,
            skipped=data.skipped,
            failed=data.failed,
            reason=None if valid else "tests_failed_or_required_tests_not_executed",
            seconds=time.monotonic() - started,
        )
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        grade = Grade(
            passed=False, reason=f"{type(exc).__name__}: {exc}", seconds=time.monotonic() - started
        )
    (output / "grade.json").write_text(grade.model_dump_json(indent=2))
    return grade


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
