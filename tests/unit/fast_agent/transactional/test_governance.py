from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from fast_agent.mcp.tool_permission_handler import ToolPermissionResult
from fast_agent.transactional.budget import RunBudgetLimits, RunBudgetTracker
from fast_agent.transactional.execution import ToolExecutionRequest
from fast_agent.transactional.governance import (
    CodingToolGovernanceGate,
    CodingToolPolicy,
    GovernanceDecision,
    GovernanceDisposition,
)
from fast_agent.transactional.models import RunId, ToolCallId, ToolEffect

if TYPE_CHECKING:
    from pathlib import Path


def _request(tool_name: str, arguments: dict) -> ToolExecutionRequest:
    return ToolExecutionRequest(
        run_id=RunId("run-1"),
        tool_call_id=ToolCallId("call-1"),
        tool_name=tool_name,
        arguments=arguments,
    )


def _policy(tmp_path: Path) -> tuple[CodingToolPolicy, Path]:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return (
        CodingToolPolicy(
            workspace,
            tmp_path / "runtime",
            max_shell_timeout_seconds=30,
        ),
        workspace,
    )


@pytest.mark.parametrize(
    "path",
    [
        "../outside.txt",
        ".git/config",
        ".env",
        ".ssh/id_ed25519",
        ".kube/config",
        ".docker/config.json",
        ".git-credentials",
        ".netrc",
        ".npmrc",
        ".pypirc",
    ],
)
def test_policy_hard_denies_protected_paths(tmp_path: Path, path: str) -> None:
    policy, _ = _policy(tmp_path)

    decision = policy.evaluate(
        _request("write_text_file", {"path": path, "content": "unsafe"}),
        ToolEffect.WORKSPACE_WRITE,
    )

    assert decision.disposition is GovernanceDisposition.DENY


def test_policy_allows_workspace_file_write(tmp_path: Path) -> None:
    policy, workspace = _policy(tmp_path)

    decision = policy.evaluate(
        _request(
            "write_text_file",
            {"path": str(workspace / "src" / "app.py"), "content": "safe"},
        ),
        ToolEffect.WORKSPACE_WRITE,
    )

    assert decision.disposition is GovernanceDisposition.ALLOW


def test_policy_denies_patch_escape(tmp_path: Path) -> None:
    policy, _ = _policy(tmp_path)
    patch = "*** Begin Patch\n*** Update File: ../outside.py\n@@\n-old\n+new\n*** End Patch"

    decision = policy.evaluate(
        _request("apply_patch", {"input": patch}),
        ToolEffect.WORKSPACE_WRITE,
    )

    assert decision.disposition is GovernanceDisposition.DENY


@pytest.mark.parametrize(
    "command",
    [
        "cat src/../README.md",
        "cd src && cat ../README.md",
        "git status && git diff",
        "echo '../outside .git/config'",
        "grep -v '^./.git/' README.md",
        "grep -e '../outside' README.md",
        "cd src && find . -type f -not -path './.git/*'",
        "find . -path './.git' -prune -o -type f -print",
        "find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null",
        "python3 -c \"from pathlib import Path; Path('tracked.txt').write_text('ok')\"",
    ],
)
def test_shell_allows_local_paths_and_non_path_patterns(tmp_path: Path, command: str) -> None:
    policy, workspace = _policy(tmp_path)
    (workspace / "src").mkdir()
    decision = policy.evaluate(
        _request("execute", {"command": command}), ToolEffect.WORKSPACE_WRITE
    )
    assert decision.disposition is GovernanceDisposition.ALLOW


@pytest.mark.parametrize(
    ("working_directory", "expected"),
    [
        (".", GovernanceDisposition.ALLOW),
        ("src", GovernanceDisposition.ALLOW),
        ("../outside", GovernanceDisposition.DENY),
        (".git", GovernanceDisposition.DENY),
    ],
)
def test_shell_validates_structured_working_directory(
    tmp_path: Path,
    working_directory: str,
    expected: GovernanceDisposition,
) -> None:
    policy, workspace = _policy(tmp_path)
    (workspace / "src").mkdir()
    decision = policy.evaluate(
        _request(
            "execute",
            {"command": "python3 -c 'print(1)'", "working_directory": working_directory},
        ),
        ToolEffect.WORKSPACE_WRITE,
    )
    assert decision.disposition is expected


@pytest.mark.parametrize("negation", ["-not", "!"])
def test_policy_allows_find_excluding_git_metadata(tmp_path: Path, negation: str) -> None:
    policy, _ = _policy(tmp_path)
    command = (
        f'find . -type f {negation} -path "./.git/*" | head -50 '
        '&& echo "---" && ls -la order_service tests'
    )
    assert (
        policy.evaluate(
            _request("execute", {"command": command}), ToolEffect.WORKSPACE_WRITE
        ).disposition
        is GovernanceDisposition.ALLOW
    )


@pytest.mark.parametrize(
    "command",
    [
        'find . -type f -path "./.git/*"',
        'find .git -type f -not -path "./.git/*"',
        'find . -type f -not -path "./.git/*" -o -path "./.git/config"',
        'find . -type f -not -path "./.git/*" -exec cat .git/config \\;',
        'find . -type f -not -path "./.git/*" && cat .git/config',
        'find . -type f -not -path "./.git/*" > .git/config',
        'find . -type f -not -path "./.git/*" | cat /tmp/outside',
        'find . -type f -not -path "./.git/*"; cat ../outside',
    ],
)
def test_shell_policy_does_not_interpret_path_like_command_text(
    tmp_path: Path, command: str
) -> None:
    policy, _ = _policy(tmp_path)
    assert (
        policy.evaluate(
            _request("execute", {"command": command}), ToolEffect.WORKSPACE_WRITE
        ).disposition
        is GovernanceDisposition.ALLOW
    )


@pytest.mark.parametrize(
    "command",
    [
        "git push --force origin main",
        "git push --force-with-lease origin main",
        "git push --mirror origin",
        "git push --delete origin old-branch",
        "git push --prune origin",
        "git push origin +main:main",
        "git push origin :old-branch",
        "git update-ref refs/heads/main HEAD",
        "terraform destroy",
    ],
)
def test_policy_hard_denies_destructive_remote_commands(
    tmp_path: Path,
    command: str,
) -> None:
    policy, _ = _policy(tmp_path)

    decision = policy.evaluate(
        _request("execute", {"command": command}),
        ToolEffect.WORKSPACE_WRITE,
    )

    assert decision.disposition is GovernanceDisposition.DENY


@pytest.mark.parametrize(
    "command",
    [
        "git commit -m change",
        "/usr/bin/git commit -m change",
        "git checkout main",
        "git switch -c feature",
        "git branch feature",
        "git branch -D feature",
        "git tag v1.0.0",
        "git reset --hard HEAD~1",
    ],
)
def test_policy_denies_unrecoverable_git_metadata_mutation(
    tmp_path: Path,
    command: str,
) -> None:
    policy, _ = _policy(tmp_path)

    decision = policy.evaluate(
        _request("execute", {"command": command}),
        ToolEffect.WORKSPACE_WRITE,
    )

    assert decision == GovernanceDecision.deny(
        "Git HEAD or shared reference mutation is not transactionally recoverable"
    )


@pytest.mark.parametrize(
    "command",
    [
        "git status --short",
        "git diff --check",
        "git log -1",
        "git branch",
        "git branch -a",
        "git branch --list feature",
        "git tag --list",
        "git add src/app.py",
    ],
)
def test_policy_allows_local_recoverable_git_commands(tmp_path: Path, command: str) -> None:
    policy, _ = _policy(tmp_path)

    decision = policy.evaluate(
        _request("execute", {"command": command}),
        ToolEffect.WORKSPACE_WRITE,
    )

    assert decision.disposition is GovernanceDisposition.ALLOW


@pytest.mark.parametrize(
    "command",
    [
        "mount /dev/sda1 /mnt",
        "dd if=/dev/zero of=/dev/sda",
        "mkfs.ext4 /dev/sda1",
        "systemctl restart api.service",
        "service nginx stop",
        "crontab -e",
        "modprobe dummy",
    ],
)
def test_policy_hard_denies_host_system_mutation(tmp_path: Path, command: str) -> None:
    policy, _ = _policy(tmp_path)

    decision = policy.evaluate(
        _request("execute", {"command": command}),
        ToolEffect.WORKSPACE_WRITE,
    )

    assert decision == GovernanceDecision.deny("host system mutation command is forbidden")


@pytest.mark.parametrize(
    "command",
    [
        "kubectl delete namespace production",
        "kubectl delete crd widgets.example.test",
        "kubectl delete persistentvolume data",
        "kubectl delete clusterrole admin",
        "curl http://169.254.169.254/latest/meta-data/",
    ],
)
def test_policy_hard_denies_protected_external_targets(tmp_path: Path, command: str) -> None:
    policy, _ = _policy(tmp_path)

    decision = policy.evaluate(
        _request("execute", {"command": command}),
        ToolEffect.WORKSPACE_WRITE,
    )

    assert decision.disposition is GovernanceDisposition.DENY


@pytest.mark.parametrize(
    "command",
    ["sudo command", "/usr/bin/sudo command", "doas command", "pkexec command", "su -c command"],
)
def test_policy_hard_denies_explicit_privilege_escalation(
    tmp_path: Path,
    command: str,
) -> None:
    policy, _ = _policy(tmp_path)

    decision = policy.evaluate(
        _request("execute", {"command": command}),
        ToolEffect.WORKSPACE_WRITE,
    )

    assert decision == GovernanceDecision.deny("privilege escalation command is forbidden")


@pytest.mark.parametrize(
    "command",
    [
        "git push origin main",
        "/usr/bin/git push origin main",
        "gh pr create --title change",
        "gh pr merge 10",
        "npm publish",
        "docker push example/app:latest",
        "twine upload dist/package.whl",
        "terraform apply",
        "kubectl apply -f deployment.yaml",
        "kubectl delete deployment api",
        "git remote set-url origin https://example.test/repo.git",
        "npm install --global typescript",
        "pipx install ruff",
        "curl https://example.test",
        "/usr/bin/curl https://example.test",
    ],
)
def test_policy_requires_approval_for_external_shell_command(
    tmp_path: Path,
    command: str,
) -> None:
    policy, _ = _policy(tmp_path)

    decision = policy.evaluate(
        _request("execute", {"command": command}),
        ToolEffect.WORKSPACE_WRITE,
    )

    assert decision.disposition is GovernanceDisposition.REQUIRE_APPROVAL
    assert decision.network_access is True


@pytest.mark.asyncio
async def test_gate_fails_closed_when_approval_is_unavailable(tmp_path: Path) -> None:
    policy, _ = _policy(tmp_path)
    gate = CodingToolGovernanceGate(policy)

    decision = await gate.evaluate(
        _request("remote_tool", {"target": "external"}),
        ToolEffect.EXTERNAL_UNKNOWN,
    )

    assert decision.disposition is GovernanceDisposition.DENY


class _PermissionHandler:
    def __init__(self, result: ToolPermissionResult) -> None:
        self.result = result
        self.calls = 0

    async def check_permission(
        self,
        tool_name: str,
        server_name: str,
        arguments: dict | None = None,
        tool_use_id: str | None = None,
    ) -> ToolPermissionResult:
        del tool_name, server_name, arguments, tool_use_id
        self.calls += 1
        return self.result


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["allow", "deny", "error", "cancel"])
async def test_approval_wait_excluded_and_timing_restored(tmp_path: Path, outcome: str) -> None:
    now = 0.0
    budget = RunBudgetTracker(RunBudgetLimits(max_wall_time_seconds=10), clock=lambda: now)
    budget.start_llm_call()
    budget.start_tool_call()
    now = 2.0
    policy, _ = _policy(tmp_path)

    class Handler(_PermissionHandler):
        async def check_permission(
            self,
            tool_name: str,
            server_name: str,
            arguments: dict | None = None,
            tool_use_id: str | None = None,
        ) -> ToolPermissionResult:
            nonlocal now
            now = 102.0
            assert budget.snapshot.elapsed_seconds == 2.0
            assert budget.remaining_wall_time_seconds() == 8.0
            if outcome == "error":
                raise RuntimeError("approval unavailable")
            if outcome == "cancel":
                raise asyncio.CancelledError
            return ToolPermissionResult(allowed=outcome == "allow")

    gate = CodingToolGovernanceGate(
        policy,
        current_workspace_version=lambda: "version-1",
        permission_handler=Handler(ToolPermissionResult.allow()),
        run_budget=budget,
    )
    request = _request("remote_tool", {"target": "external"})
    if outcome == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await gate.evaluate(request, ToolEffect.EXTERNAL_UNKNOWN)
    else:
        decision = await gate.evaluate(request, ToolEffect.EXTERNAL_UNKNOWN)
        assert decision.disposition is (
            GovernanceDisposition.ALLOW if outcome == "allow" else GovernanceDisposition.DENY
        )
    now = 105.0
    assert budget.snapshot.elapsed_seconds == 5.0
    assert budget.snapshot.llm_calls == 1
    assert budget.snapshot.tool_calls == 1
    now = 110.0
    assert not budget.check_wall_time().allowed


@pytest.mark.asyncio
async def test_gate_allows_one_approved_unknown_tool(tmp_path: Path) -> None:
    policy, _ = _policy(tmp_path)
    handler = _PermissionHandler(ToolPermissionResult.allow())
    gate = CodingToolGovernanceGate(
        policy,
        current_workspace_version=lambda: "version-1",
        permission_handler=handler,
    )

    decision = await gate.evaluate(
        _request("remote_tool", {"target": "external"}),
        ToolEffect.EXTERNAL_UNKNOWN,
    )

    assert decision.disposition is GovernanceDisposition.ALLOW
    assert decision.network_access is False
    assert handler.calls == 1


@pytest.mark.asyncio
async def test_gate_grants_network_only_for_approved_shell_call(tmp_path: Path) -> None:
    policy, _ = _policy(tmp_path)
    gate = CodingToolGovernanceGate(
        policy,
        current_workspace_version=lambda: "version-1",
        permission_handler=_PermissionHandler(ToolPermissionResult.allow()),
    )

    decision = await gate.evaluate(
        _request("execute", {"command": "curl https://example.test"}),
        ToolEffect.WORKSPACE_WRITE,
    )

    assert decision.disposition is GovernanceDisposition.ALLOW
    assert decision.network_access is True


@pytest.mark.asyncio
async def test_gate_denies_when_workspace_changes_during_approval(tmp_path: Path) -> None:
    policy, _ = _policy(tmp_path)
    versions = iter(("version-1", "version-2"))
    gate = CodingToolGovernanceGate(
        policy,
        current_workspace_version=lambda: next(versions),
        permission_handler=_PermissionHandler(ToolPermissionResult.allow()),
    )

    decision = await gate.evaluate(
        _request("remote_tool", {"target": "external"}),
        ToolEffect.EXTERNAL_UNKNOWN,
    )

    assert decision == GovernanceDecision.deny("approval context changed before tool execution")
