from __future__ import annotations

import subprocess
import time
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from benchmarks.transactional import run_evaluation as runner
from benchmarks.transactional.evaluation import (
    EngineeringTask,
    Protocol,
    Trial,
    load_tasks,
    schedule,
    tree_hash,
    write_json,
)
from benchmarks.transactional.sandbox import Sandbox
from fast_agent.transactional.benchmark import BenchmarkBudgetSpec
from fast_agent.transactional.settings import ToolOutputStrategy, TransactionalProfile

if TYPE_CHECKING:
    from pathlib import Path


def test_old_unsandboxed_protocol_is_rejected() -> None:
    with pytest.raises(ValidationError, match="schema_version"):
        Protocol(
            schema_version=1,  # ty: ignore[invalid-argument-type]
            implementation_commit="old",
            suite_sha256="old",
            model="passthrough",
            budget=BenchmarkBudgetSpec(max_llm_calls=4, max_tool_calls=4),
            order_seed=13,
            trials=(),
        )


def test_fixed_verifier_can_signal_between_success_and_promotion(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    tests = workspace / "tests"
    tests.mkdir(parents=True)
    (tests / "test_ok.py").write_text(
        "import unittest\n"
        "class Contract(unittest.TestCase):\n"
        "    def test_ok(self): self.assertTrue(True)\n"
    )
    control = tmp_path / "control"
    control.mkdir()
    ready = control / "verification-passed"
    command = Sandbox(writable=(workspace,)).verification_command(post_success_signal=ready)
    process = subprocess.Popen(
        command,
        cwd=workspace,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 5
    while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ready.is_file()
    ready.with_suffix(".ack").write_text("source mutation complete\n")
    stdout, stderr = process.communicate(timeout=5)
    assert process.returncode == 0, stdout + stderr


@pytest.mark.asyncio
async def test_preflight_failure_never_constructs_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(self: Sandbox, cwd: Path) -> None:
        raise RuntimeError("namespace unavailable")

    def must_not_construct(*args: object, **kwargs: object) -> None:
        pytest.fail("Agent constructed despite failed isolation preflight")

    monkeypatch.setattr(Sandbox, "check", unavailable)
    monkeypatch.setattr(runner, "FastAgent", must_not_construct)
    task = load_tasks(runner.SUITE)[0]
    trial = Trial(id="preflight", task=task.id, group="A", repeat=1, condition="natural")
    protocol = Protocol(
        implementation_commit="scripted",
        suite_sha256=tree_hash(runner.SUITE),
        model="passthrough",
        budget=BenchmarkBudgetSpec(max_llm_calls=4, max_tool_calls=4),
        order_seed=13,
        trials=(trial,),
    )
    with pytest.raises(RuntimeError, match="namespace unavailable"):
        await runner.run_trial(protocol, trial, task, tmp_path / "run")


@pytest.mark.asyncio
async def test_trial_limit_resumes_without_repeating_paid_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks = load_tasks(runner.SUITE)
    protocol = Protocol(
        implementation_commit="scripted",
        suite_sha256=tree_hash(runner.SUITE),
        model="passthrough",
        budget=BenchmarkBudgetSpec(max_llm_calls=4, max_tool_calls=4),
        order_seed=13,
        trials=schedule(tasks, 3, 13),
    )
    path = tmp_path / "protocol.json"
    path.write_text(protocol.model_dump_json())
    executed: list[str] = []

    async def trial_stub(
        protocol: Protocol,
        trial: Trial,
        task: EngineeringTask,
        output: Path,
    ) -> None:
        executed.append(trial.id)
        output.mkdir()
        # Stand-in for a paid attempt: scheduling, not model quality, is under test.
        result = runner.PilotResult(
            task_id=task.id,
            manifest_sha256="scripted",
            profile=TransactionalProfile.BASELINE,
            tool_output_strategy=ToolOutputStrategy.UPSTREAM,
            semantic_reducer_version=None,
            model=protocol.model,
            base_commit="scripted",
            implementation_commit="scripted",
            implementation_dirty=False,
            budget=protocol.budget,
            status="completed",
        )
        (output / "result.json").write_text(result.model_dump_json())
        write_json(
            output / "evaluation.json",
            {
                "candidate_functional": False,
                "automatic_delivery": False,
            },
        )

    monkeypatch.setattr(runner, "implementation_commit", lambda: "scripted")
    monkeypatch.setattr(runner, "run_trial", trial_stub)
    output = tmp_path / "batch"
    await runner.run_protocol(path, output, limit=2)
    assert executed == [t.id for t in protocol.trials[:2]]
    await runner.run_protocol(path, output, limit=1)
    assert executed == [t.id for t in protocol.trials[:3]]
