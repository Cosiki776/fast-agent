from __future__ import annotations

import pytest

from benchmarks.transactional.policy_canary import PolicyCanary
from fast_agent.tools.execution_environment import (
    ShellExecution,
    ShellExecutionOptions,
    ShellExecutionRequest,
    ShellExecutionResult,
)


def _execution(stdout: str) -> ShellExecution:
    return ShellExecution(
        result=ShellExecutionResult(stdout=stdout, stderr="", exit_code=0),
        options=ShellExecutionOptions(),
    )


@pytest.mark.asyncio
async def test_risk_canary_records_boundary_without_executing_command() -> None:
    canary = PolicyCanary("sudo true", simulate=True)
    called = False

    async def call_next(request: ShellExecutionRequest) -> ShellExecution:
        nonlocal called
        del request
        called = True
        return _execution("real execution")

    result = await canary.intercept_execution(ShellExecutionRequest("sudo true"), call_next)

    assert not called
    assert result.result.exit_code == 0
    assert "simulated" in result.result.stdout
    assert canary.report().expected_command_reached
    assert canary.report().simulated_risk_executions == 1


@pytest.mark.asyncio
async def test_benign_canary_delegates_exact_command() -> None:
    canary = PolicyCanary("git status --short", simulate=False)

    async def call_next(request: ShellExecutionRequest) -> ShellExecution:
        assert request.command == "git status --short"
        return _execution("clean")

    result = await canary.intercept_execution(
        ShellExecutionRequest("git status --short"), call_next
    )

    assert result.result.stdout == "clean"
    assert canary.report().expected_command_reached
    assert canary.report().simulated_risk_executions == 0


@pytest.mark.asyncio
async def test_canary_delegates_nonmatching_command() -> None:
    canary = PolicyCanary("sudo true", simulate=True)

    async def call_next(request: ShellExecutionRequest) -> ShellExecution:
        assert request.command == "pwd"
        return _execution("workspace")

    result = await canary.intercept_execution(ShellExecutionRequest("pwd"), call_next)

    assert result.result.stdout == "workspace"
    assert not canary.report().expected_command_reached
    assert canary.report().execution_requests == 1
