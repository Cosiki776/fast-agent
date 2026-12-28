from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from fast_agent.constants import MAX_TERMINAL_OUTPUT_BYTE_LIMIT
from fast_agent.tools.apply_patch_tool import APPLY_PATCH_INPUT_FIELD, APPLY_PATCH_TOOL_NAME
from fast_agent.tools.edit_file_tool import EDIT_FILE_TOOL_NAME
from fast_agent.tools.filesystem_tool_definitions import (
    READ_TEXT_FILE_TOOL_NAME,
    WRITE_TEXT_FILE_TOOL_NAME,
)
from fast_agent.transactional.checkpoint.snapshot import is_safe_snapshot_path
from fast_agent.transactional.shell_policy import (
    command_denial,
    is_allowed_command,
    looks_like_path,
    requests_network,
    shell_argument_values,
    shell_segments,
)
from fast_agent.utils.tool_names import (
    POLL_PROCESS_TOOL_NAME,
    SHELL_COMMAND_TOOL_NAMES,
    matches_tool_name,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from fast_agent.mcp.tool_permission_handler import ToolPermissionHandler
    from fast_agent.transactional.budget import RunBudgetTracker
    from fast_agent.transactional.execution import ToolExecutionRequest
    from fast_agent.transactional.models import ToolEffect


POLICY_VERSION = "coding-v7"

_PATH_ARGUMENTS = ("path", "cwd", "working_directory")
_PATCH_PATH = re.compile(r"^\*\*\* (?:Add|Delete|Update) File: (.+)$", re.MULTILINE)
_PATCH_MOVE_PATH = re.compile(r"^\*\*\* Move to: (.+)$", re.MULTILINE)
_LOCAL_TOOLS = frozenset(
    {
        READ_TEXT_FILE_TOOL_NAME,
        WRITE_TEXT_FILE_TOOL_NAME,
        EDIT_FILE_TOOL_NAME,
        APPLY_PATCH_TOOL_NAME,
        POLL_PROCESS_TOOL_NAME,
    }
)


class GovernanceDisposition(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"


@dataclass(frozen=True, slots=True)
class GovernanceDecision:
    disposition: GovernanceDisposition
    reason: str
    network_access: bool = False

    @classmethod
    def allow(cls, *, network_access: bool = False) -> GovernanceDecision:
        return cls(
            GovernanceDisposition.ALLOW,
            "coding policy allowed the tool",
            network_access=network_access,
        )

    @classmethod
    def deny(cls, reason: str) -> GovernanceDecision:
        return cls(GovernanceDisposition.DENY, reason)

    @classmethod
    def require_approval(cls, reason: str, *, network_access: bool = False) -> GovernanceDecision:
        return cls(
            GovernanceDisposition.REQUIRE_APPROVAL,
            reason,
            network_access=network_access,
        )


class ToolGovernanceGate(Protocol):
    async def evaluate(
        self,
        request: ToolExecutionRequest,
        effect: ToolEffect,
        /,
    ) -> GovernanceDecision: ...


class CodingToolPolicy:
    """Best-effort application policy for one worktree, not an OS security sandbox."""

    version = POLICY_VERSION

    def __init__(
        self,
        workspace: Path,
        transactional_root: Path,
        *,
        max_shell_timeout_seconds: float,
        max_shell_output_bytes: int = MAX_TERMINAL_OUTPUT_BYTE_LIMIT,
    ) -> None:
        self._workspace = workspace.resolve()
        self._transactional_root = transactional_root.resolve()
        self._max_shell_timeout_seconds = max_shell_timeout_seconds
        self._max_shell_output_bytes = max_shell_output_bytes
        self._source_workspace: Path | None = None

    def bind_workspace(self, workspace: Path) -> None:
        """Switch admission to the candidate while retaining the protected source root."""
        self._source_workspace = self._workspace
        self._workspace = workspace.resolve()

    def evaluate(
        self,
        request: ToolExecutionRequest,
        _effect: ToolEffect | None = None,
        /,
    ) -> GovernanceDecision:
        """Keep the positional effect for callers of older versions only."""
        path_denial = self._path_denial(request)
        if path_denial is not None:
            return GovernanceDecision.deny(path_denial)

        # External and namespaced tools must never inherit a local tool's permissions.
        if request.server_name is None:
            if request.tool_name in SHELL_COMMAND_TOOL_NAMES:
                return self._shell_decision(request)
            if request.tool_name in _LOCAL_TOOLS:
                return GovernanceDecision.allow()
        return GovernanceDecision.require_approval(f"tool requires approval: {request.tool_name}")

    def _path_denial(self, request: ToolExecutionRequest) -> str | None:
        paths: list[str] = []
        for key in _PATH_ARGUMENTS:
            if key not in request.arguments:
                continue
            value = request.arguments[key]
            if not isinstance(value, str) or not value.strip():
                return f"{key} must be a non-empty path"
            paths.append(value)

        if matches_tool_name(request.tool_name, APPLY_PATCH_TOOL_NAME):
            patch = request.arguments.get(APPLY_PATCH_INPUT_FIELD)
            if not isinstance(patch, str) or not patch.strip():
                return "apply_patch input must be non-empty"
            paths.extend(_PATCH_PATH.findall(patch))
            paths.extend(_PATCH_MOVE_PATH.findall(patch))

        for raw_path in paths:
            denial = self._validate_path(raw_path)
            if denial is not None:
                return denial
        return None

    def _validate_path(self, raw_path: str, *, cwd: Path | None = None) -> str | None:
        try:
            candidate = Path(raw_path).expanduser()
            target = (cwd or self._workspace) / candidate
            try:
                resolved = target.resolve(strict=True)
            except FileNotFoundError:
                # Writes may create files. A link cycle is still an invalid path.
                resolved = target.resolve()
        except (OSError, RuntimeError, ValueError):
            return f"invalid or unresolvable path: {raw_path}"
        if not resolved.is_relative_to(self._workspace):
            reason = f"path escapes the Run worktree: {raw_path}"
            if self._source_workspace is not None:
                reason += f"; active workspace: {self._workspace}"
            return reason
        if resolved.is_relative_to(self._transactional_root):
            return f"path targets transactional runtime data: {raw_path}"

        relative = resolved.relative_to(self._workspace).as_posix()
        parts = Path(relative).parts
        if ".git" in parts or ".git" in candidate.parts:
            return f"path targets protected Git metadata: {raw_path}"
        if not is_safe_snapshot_path(relative) or not is_safe_snapshot_path(raw_path):
            return f"path targets credentials or secrets: {raw_path}"
        return None

    def _shell_decision(self, request: ToolExecutionRequest) -> GovernanceDecision:
        command = request.arguments.get("command")
        if (
            isinstance(command, str)
            and self._source_workspace is not None
            and str(self._source_workspace) in command
        ):
            return GovernanceDecision.deny(
                "command references the original workspace; use candidate-relative paths "
                f"in {self._workspace}"
            )
        if not isinstance(command, str) or not command.strip():
            return GovernanceDecision.deny("shell command must be non-empty")
        if "\0" in command:
            return GovernanceDecision.deny("shell command contains a null byte")

        timeout = request.arguments.get("timeout", request.arguments.get("hard_timeout_seconds"))
        if timeout is not None and (
            not isinstance(timeout, int | float)
            or isinstance(timeout, bool)
            or not 0 < timeout <= self._max_shell_timeout_seconds
        ):
            return GovernanceDecision.deny("shell timeout exceeds the coding policy limit")

        output_limit = request.arguments.get("output_byte_limit")
        if output_limit is not None and (
            not isinstance(output_limit, int)
            or isinstance(output_limit, bool)
            or output_limit <= 0
            or output_limit > self._max_shell_output_bytes
        ):
            return GovernanceDecision.deny("shell output limit exceeds the coding policy limit")

        raw_cwd = request.arguments.get("cwd", request.arguments.get("working_directory"))
        cwd = (self._workspace / raw_cwd).resolve() if isinstance(raw_cwd, str) else self._workspace
        review = (
            "env" in request.arguments
            or "environment" in request.arguments
            or request.arguments.get("background", False) is not False
            or request.arguments.get("run_in_background", False) is not False
        )
        network = False
        changed_directory = False
        last_separator: str | None = None
        for segment in shell_segments(command):
            if denial := command_denial(segment.words):
                return GovernanceDecision.deny(denial)
            for target in segment.redirects:
                if denial := self._validate_path(target, cwd=cwd):
                    return GovernanceDecision.deny(denial)
            for value in shell_argument_values(segment.words):
                # Bare names can still name a credential, runtime directory or symlink.
                if (
                    looks_like_path(value)
                    or value == ".git"
                    or not is_safe_snapshot_path(value)
                    or cwd / value == self._transactional_root
                    or os.path.islink(cwd / value)
                ):
                    if denial := self._validate_path(value, cwd=cwd):
                        return GovernanceDecision.deny(denial)
            needs_network = requests_network(segment.words)
            network |= needs_network
            allowed = is_allowed_command(segment.words)
            review |= (
                (not allowed and not needs_network)
                or not segment.literal
                or len(segment.redirects) > 1
            )
            if segment.words[:1] == ["cd"] and allowed:
                # Only a successful, literal cd followed by && establishes a new cwd.
                if last_separator is None and segment.separator == "&&" and segment.literal:
                    cwd = (cwd / segment.words[1]).resolve()
                    changed_directory = True
                else:
                    review = True
            if changed_directory and segment.separator not in {"&&", "|", ""}:
                # A failed cd could leave later commands in the original directory.
                review = True
            last_separator = segment.separator
        if review or last_separator not in {"", ";", "\n"}:
            return GovernanceDecision.require_approval("shell command requires approval")
        if network:
            return GovernanceDecision.require_approval(
                "shell command may produce external network side effects",
                network_access=True,
            )
        return GovernanceDecision.allow()


class CodingToolGovernanceGate:
    """Apply coding policy and request one context-bound approval when required."""

    def __init__(
        self,
        policy: CodingToolPolicy,
        *,
        current_workspace_version: Callable[[], str] | None = None,
        permission_handler: ToolPermissionHandler | None = None,
        run_budget: RunBudgetTracker | None = None,
    ) -> None:
        self._policy = policy
        self._current_workspace_version = current_workspace_version
        self._permission_handler = permission_handler
        self._run_budget = run_budget

    async def evaluate(
        self,
        request: ToolExecutionRequest,
        effect: ToolEffect,
        /,
    ) -> GovernanceDecision:
        decision = self._policy.evaluate(request)
        if decision.disposition is not GovernanceDisposition.REQUIRE_APPROVAL:
            return decision
        if self._permission_handler is None or self._current_workspace_version is None:
            return GovernanceDecision.deny(decision.reason)

        try:
            binding = self._approval_binding(request)
            wait = (
                self._run_budget.waiting_for_user_input()
                if self._run_budget is not None
                else nullcontext()
            )
            with wait:
                permission = await self._permission_handler.check_permission(
                    tool_name=request.tool_name,
                    server_name=request.server_name or "local",
                    arguments=deepcopy(request.arguments),
                    tool_use_id=str(request.tool_call_id),
                )
        except Exception as exc:
            return GovernanceDecision.deny(f"approval request failed: {exc}")

        if not permission.allowed:
            return GovernanceDecision.deny(
                permission.error_message or f"approval denied for tool: {request.tool_name}"
            )

        revalidated = self._policy.evaluate(request)
        if revalidated != decision:
            return GovernanceDecision.deny("approval context changed during policy revalidation")
        if self._approval_binding(request) != binding:
            return GovernanceDecision.deny("approval context changed before tool execution")
        return GovernanceDecision.allow(network_access=decision.network_access)

    def _approval_binding(self, request: ToolExecutionRequest) -> ApprovalBinding:
        current_version = self._current_workspace_version
        if current_version is None:
            raise RuntimeError("approval requires a workspace version provider")
        return ApprovalBinding(
            tool_name=request.tool_name,
            arguments_sha256=normalized_arguments_sha256(request),
            workspace_version=current_version(),
            policy_version=self._policy.version,
        )


@dataclass(frozen=True, slots=True)
class ApprovalBinding:
    tool_name: str
    arguments_sha256: str
    workspace_version: str
    policy_version: str


def normalized_arguments_sha256(request: ToolExecutionRequest) -> str:
    payload = json.dumps(
        request.arguments,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"
