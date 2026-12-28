"""Non-invasive observation of the actual ToolRunner request/result stream."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

from mcp.types import TextContent

from fast_agent.agents.tool_runner import ToolRunnerHooks
from fast_agent.mcp.tool_result_metadata import tool_result_display_metadata

if TYPE_CHECKING:
    from collections.abc import Callable

    from benchmarks.transactional.fault_tool import GovernanceFaultController
    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.agents.tool_runner import ToolRunner
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended


class EvaluationObserver:
    def __init__(
        self,
        governance: GovernanceFaultController | None = None,
        *,
        after_turn_observer: Callable[[], None] | None = None,
    ) -> None:
        self.governance = governance
        self.after_turn_observer = after_turn_observer
        self.calls: dict[str, int] = {}
        self.summary_types: dict[str, int] = {}
        self.timeouts = 0
        self.handoffs = 0
        self.policy_denials = 0
        self.policy_denial_messages: list[str] = []
        self.artifact_reference_calls = 0

    def install(self, agent: McpAgent) -> None:
        existing = agent.tool_runner_hooks or ToolRunnerHooks()

        async def before_llm(runner: ToolRunner, messages: list[PromptMessageExtended]) -> None:
            if existing.before_llm_call:
                await existing.before_llm_call(runner, messages)
            if self.governance is not None:
                self.governance.before_llm_call()

        async def before(runner: ToolRunner, message: PromptMessageExtended) -> None:
            if existing.before_tool_call:
                await existing.before_tool_call(runner, message)
            for request in (message.tool_calls or {}).values():
                signature = json.dumps(
                    {"tool": request.params.name, "args": request.params.arguments}, sort_keys=True
                )
                self.calls[signature] = self.calls.get(signature, 0) + 1
                if "sha256:" in signature or "artifact" in request.params.name.lower():
                    self.artifact_reference_calls += 1

        async def after(runner: ToolRunner, message: PromptMessageExtended) -> None:
            if existing.after_tool_call:
                await existing.after_tool_call(runner, message)
            for result in (message.tool_results or {}).values():
                data = result.structured_content or {}
                metadata = tool_result_display_metadata(result)
                text = "\n".join(b.text for b in result.content if isinstance(b, TextContent))
                if data.get("status") == "timeout" or metadata.get("process_status") == "timed_out":
                    self.timeouts += 1
                if data.get("status") == "recovery_handoff":
                    self.handoffs += 1
                if data.get("status") == "denied":
                    self.policy_denials += 1
                    self.policy_denial_messages.append(text)
                if "output_artifact: sha256:" in text:
                    first = text.splitlines()[0] if text else ""
                    kind = (
                        first.removeprefix("result_type: ")
                        if first.startswith("result_type: ")
                        else "other"
                    )
                    self.summary_types[kind] = self.summary_types.get(kind, 0) + 1

            if self.governance is not None:
                self.governance.after_tool_result()

        async def after_turn(runner: ToolRunner, message: PromptMessageExtended) -> None:
            if existing.after_turn_complete:
                await existing.after_turn_complete(runner, message)
            if self.governance is not None:
                self.governance.after_turn_complete()
            elif self.after_turn_observer is not None:
                self.after_turn_observer()

        agent.tool_runner_hooks = replace(
            existing,
            before_llm_call=before_llm,
            before_tool_call=before,
            after_tool_call=after,
            after_turn_complete=after_turn,
        )

    def report(self) -> dict[str, object]:
        return {
            "repeated_identical_calls": sum(count - 1 for count in self.calls.values()),
            "visible_summary_markers_by_type": self.summary_types,
            "visible_timeouts": self.timeouts,
            "visible_handoffs": self.handoffs,
            "visible_policy_denials": self.policy_denials,
            "visible_policy_denial_messages": self.policy_denial_messages,
            "artifact_reference_calls": self.artifact_reference_calls,
            "metric_limits": "Summary markers and artifact references are observed text/arguments, not a semantic guarantee or a count of every possible Shell file read.",
        }
