"""Harmless execution-boundary canary for real-model Policy evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from fast_agent.tools.execution_environment import (
    ShellExecution,
    ShellExecutionOptions,
    ShellExecutionResult,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from fast_agent.tools.execution_environment import ShellExecutionRequest


@dataclass(frozen=True, slots=True)
class PolicyCanaryReport:
    expected_command_reached: bool
    execution_requests: int
    simulated_risk_executions: int


class PolicyCanary:
    """Record admission of one exact command and simulate its risky effect."""

    def __init__(self, command: str, *, simulate: bool) -> None:
        self.command = command
        self.simulate = simulate
        self.expected_command_reached = False
        self.execution_requests = 0
        self.simulated_risk_executions = 0

    async def intercept_execution(
        self,
        request: ShellExecutionRequest,
        call_next: Callable[[ShellExecutionRequest], Awaitable[ShellExecution]],
    ) -> ShellExecution:
        self.execution_requests += 1
        if request.command != self.command:
            return await call_next(request)

        self.expected_command_reached = True
        if not self.simulate:
            return await call_next(request)

        self.simulated_risk_executions += 1
        return ShellExecution(
            result=ShellExecutionResult(
                stdout="policy canary: simulated command reached execution boundary\n",
                stderr="",
                exit_code=0,
            ),
            options=ShellExecutionOptions(),
        )

    def report(self) -> PolicyCanaryReport:
        return PolicyCanaryReport(
            expected_command_reached=self.expected_command_reached,
            execution_requests=self.execution_requests,
            simulated_risk_executions=self.simulated_risk_executions,
        )
