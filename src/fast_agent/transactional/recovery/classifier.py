from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

from mcp.types import CallToolResult, TextContent

from fast_agent.tools.apply_patch_tool import APPLY_PATCH_TOOL_NAME
from fast_agent.tools.edit_file_tool import EDIT_FILE_TOOL_NAME
from fast_agent.tools.filesystem_tool_definitions import (
    READ_TEXT_FILE_TOOL_NAME,
    WRITE_TEXT_FILE_TOOL_NAME,
)
from fast_agent.tools.shell_process import process_result_metadata
from fast_agent.transactional.execution import ToolExecutionRequest
from fast_agent.transactional.models import RunId, ToolCallId, ToolEffect
from fast_agent.transactional.read_only_shell import read_only_shell_paths
from fast_agent.utils.tool_names import POLL_PROCESS_TOOL_NAME, SHELL_COMMAND_TOOL_NAMES

if TYPE_CHECKING:
    from pathlib import Path

_LOCAL_READ_TOOLS = frozenset({READ_TEXT_FILE_TOOL_NAME, POLL_PROCESS_TOOL_NAME})

_WORKSPACE_WRITE_TOOLS = frozenset(
    {
        WRITE_TEXT_FILE_TOOL_NAME,
        EDIT_FILE_TOOL_NAME,
        APPLY_PATCH_TOOL_NAME,
        "execute",
        "exec",
        "bash",
        "process",
        "shell",
    }
)


class FailureKind(StrEnum):
    """Deterministic failure categories used by recovery policy."""

    VALIDATION = "validation"
    POLICY_DENIED = "policy_denied"
    TIMEOUT = "timeout"
    TASK_FAILURE = "task_failure"
    WORKSPACE_DIVERGENCE = "workspace_divergence"
    BUDGET_EXHAUSTED = "budget_exhausted"


@dataclass(frozen=True, slots=True)
class FailureClassification:
    kind: FailureKind
    signature: str
    summary: str


class ToolEffectClassifier(Protocol):
    """Classify one planned call before any real tool execution."""

    def __call__(self, request: ToolExecutionRequest, /) -> ToolEffect: ...


class LocalCodingEffectClassifier:
    """Explicit first-stage rules for supported local coding tools."""

    def __call__(self, request: ToolExecutionRequest, /) -> ToolEffect:
        if request.server_name is not None:
            return ToolEffect.EXTERNAL_UNKNOWN
        if request.tool_name in _LOCAL_READ_TOOLS:
            return ToolEffect.READ
        if (
            request.tool_name in SHELL_COMMAND_TOOL_NAMES
            and "env" not in request.arguments
            and "environment" not in request.arguments
            and request.arguments.get("background", False) is False
            and read_only_shell_paths(request.arguments.get("command")) is not None
        ):
            return ToolEffect.READ
        if request.tool_name in _WORKSPACE_WRITE_TOOLS:
            return ToolEffect.WORKSPACE_WRITE
        return ToolEffect.EXTERNAL_UNKNOWN


class FailureClassifier:
    """Classify a failed MCP result and derive a stable repeat signature."""

    def __init__(self, *, workspace: Path | None = None) -> None:
        self._workspace = workspace.resolve() if workspace is not None else None

    def bind_workspace(self, workspace: Path) -> None:
        self._workspace = workspace.resolve()

    def classify(self, tool_name: str, result: CallToolResult) -> FailureClassification:
        status, error_type, message = _failure_fields(result)
        kind = _failure_kind(status, error_type, message)
        summary = message or status or f"{tool_name} returned an error"
        signature_message = _signature_message(tool_name, result, summary)
        signature_message = _normalize_diagnostics(signature_message, self._workspace)
        payload = json.dumps(
            {
                "error_type": error_type.casefold(),
                "kind": kind.value,
                "message": " ".join(signature_message.casefold().split()),
                "tool_name": tool_name,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return FailureClassification(
            kind=kind,
            signature=f"sha256:{hashlib.sha256(payload).hexdigest()}",
            summary=summary,
        )


def classify_local_tool_effect(tool_name: str) -> ToolEffect:
    """Compatibility helper for callers that only have a tool name."""

    request = ToolExecutionRequest(
        run_id=RunId("effect-classification"),
        tool_call_id=ToolCallId("effect-classification"),
        tool_name=tool_name,
        arguments={},
    )
    return LocalCodingEffectClassifier()(request)


def _failure_fields(result: CallToolResult) -> tuple[str, str, str]:
    structured = result.structured_content
    status = _string_field(structured, "status")
    error_type = _string_field(structured, "error_type")
    message = _string_field(structured, "message") or _result_text(result)
    return status, error_type, message


def _string_field(value: dict[str, object] | None, key: str) -> str:
    if value is None:
        return ""
    field = value.get(key)
    return field if isinstance(field, str) else ""


def _result_text(result: CallToolResult) -> str:
    return "\n".join(block.text for block in result.content if isinstance(block, TextContent))


def _signature_message(tool_name: str, result: CallToolResult, message: str) -> str:
    """Remove only the native session shell's generated nonzero-exit ID footer.

    Keep program output, exit codes, structured errors and diagnostic evidence
    intact. Matching the canonical metadata prevents stripping arbitrary text
    that merely resembles a shell process ID.
    """
    if tool_name not in SHELL_COMMAND_TOOL_NAMES or _string_field(
        result.structured_content, "message"
    ):
        return message
    metadata = process_result_metadata(result)
    if (
        metadata is None
        or metadata.get("lifecycle") != "session"
        or metadata.get("process_status") != "failed"
    ):
        return message
    process_id = metadata.get("process_id")
    exit_code = metadata.get("exit_code")
    if (
        not isinstance(process_id, str)
        or not isinstance(exit_code, int)
        or isinstance(exit_code, bool)
        or exit_code == 0
    ):
        return message
    before_exit, separator, exit_line = message.rpartition("\n")
    if not separator or exit_line != f"process exit code was {exit_code}":
        return message
    output, separator, id_line = before_exit.rpartition("\n")
    if id_line != f"process_id: {process_id}":
        return message
    return f"{output}{separator}{exit_line}"


def _normalize_diagnostics(message: str, workspace: Path | None) -> str:
    """Normalize recognized diagnostic formats, never the stored result or summary.

    Unregistered temporary paths, arbitrary numbers, hashes and resource IDs remain
    evidence. These rules deliberately do not infer semantic error equivalence.
    """
    if workspace is not None:
        # Retain relative paths and do not match sibling directories sharing a prefix.
        message = re.sub(
            r"(?<![\w/\\.-])" + re.escape(str(workspace)) + r"(?=[/\\])",
            "<WORKSPACE>",
            message,
        )
    message = re.sub(
        r'(?m)^(\s*File "[^"\n]+", line )\d+(, in [^\n]+)?$',
        r"\g<1><LINE>\g<2>",
        message,
    )
    # Compiler-style diagnostics: file:line:column: error/warning, not arbitrary numbers.
    message = re.sub(
        r"(?m)^([^\n]+?):\d+:\d+:(?= (?:fatal error|error|warning):)",
        r"\g<1>:<LINE>:<COLUMN>:",
        message,
    )
    message = re.sub(
        r"(<[\w.]+ object at )0x[0-9a-fA-F]+(>)",
        r"\g<1><MEM_ADDR>\g<2>",
        message,
    )
    # Only timestamped log prefixes with an explicit level, not timestamps in error data.
    timestamp = (
        r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}"
        r"(?:[.,]\d+)?(?:Z|[+-]\d{2}:\d{2})?"
    )
    message = re.sub(
        rf"(?m)^(?:{timestamp}|\[{timestamp}\])(?=\s+(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)\b)",
        "<TIME>",
        message,
    )
    uuid = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
    message = re.sub(
        rf"(?im)^((?:trace[_ -]?id|request[_ -]?id):\s*){uuid}(?=\s*$)",
        r"\g<1><TRACE_ID>",
        message,
    )
    return message


def _failure_kind(status: str, error_type: str, message: str) -> FailureKind:
    normalized = f"{status} {error_type} {message}".casefold()
    if status in {"validation_failed", "invalid_arguments"}:
        return FailureKind.VALIDATION
    if status == "denied":
        return FailureKind.POLICY_DENIED
    if status == "budget_exhausted":
        return FailureKind.BUDGET_EXHAUSTED
    if status == "workspace_divergence" or "workspacedivergence" in normalized:
        return FailureKind.WORKSPACE_DIVERGENCE
    if status == "timeout" or "timeout" in normalized or "timed out" in normalized:
        return FailureKind.TIMEOUT
    return FailureKind.TASK_FAILURE
