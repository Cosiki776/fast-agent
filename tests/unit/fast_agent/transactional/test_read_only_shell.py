from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from fast_agent.transactional.execution import ToolExecutionRequest
from fast_agent.transactional.governance import CodingToolPolicy, GovernanceDisposition
from fast_agent.transactional.models import RunId, ToolCallId, ToolEffect
from fast_agent.transactional.read_only_shell import read_only_shell_paths
from fast_agent.transactional.recovery.classifier import LocalCodingEffectClassifier

if TYPE_CHECKING:
    from pathlib import Path


def request(command: str, server: str | None = None) -> ToolExecutionRequest:
    return ToolExecutionRequest(
        run_id=RunId("read-run"),
        tool_call_id=ToolCallId("read-call"),
        tool_name="execute",
        arguments={"command": command},
        server_name=server,
    )


@pytest.mark.parametrize(
    "command,paths",
    [
        ("pwd", ()),
        ("pwd -P", ()),
        ("ls -lah", (".",)),
        ("ls src tests", ("src", "tests")),
        ("cat 'my file.txt'", ("my file.txt",)),
        ("head -n 20 src/main.py", ("src/main.py",)),
        ("tail -c 100 README.md", ("README.md",)),
        ("wc -lw README.md", ("README.md",)),
        ("cat -- README.md", ("README.md",)),
        ("stat -L README.md", ("README.md",)),
        ("file -b README.md", ("README.md",)),
        ("rg -n TODO src tests", ("src", "tests")),
        ("rg TODO", (".",)),
        ("grep -n TODO README.md", ("README.md",)),
        ("jq -r .name package.json", ("package.json",)),
        ("git status --short", ()),
        ("git --no-optional-locks status --porcelain", ()),
        ("git diff --no-ext-diff --no-textconv -- src/main.py", ("src/main.py",)),
        ("git log --oneline --decorate", ()),
        ("git rev-parse HEAD", ()),
        ("git rev-parse --show-toplevel", ()),
        ("git ls-files --cached -- src", ("src",)),
        ("git branch --list", ()),
        ("git remote -v", ()),
        ("git describe --always --tags", ()),
        ("git blame --no-progress -- src/main.py", ("src/main.py",)),
        ("git --version", ()),
        ("python3 --version", ()),
        ("node --version", ()),
        ("pytest --version", ()),
    ],
)
def test_literal_read_forms(command: str, paths: tuple[str, ...]) -> None:
    assert read_only_shell_paths(command) == paths
    assert LocalCodingEffectClassifier()(request(command)) is ToolEffect.READ
    assert LocalCodingEffectClassifier()(request(command, "mcp")) is ToolEffect.EXTERNAL_UNKNOWN


@pytest.mark.parametrize(
    "command",
    [
        "cat a > b",
        "cat a >> b",
        "cat a | tee b",
        "cat a; touch b",
        "cat a && pwd",
        "cat $(touch b)",
        "cat `touch b`",
        "cat <(echo x)",
        "cat a &",
        "cat a\npwd",
        "cat $FILE",
        "cat *.py",
        "cat ~/file",
        "cat 'unterminated",
        "cat a\\ b",
        "tail -f a",
        "head --help",
        "ls --unknown",
        "cat -",
        "cat",
        "pwd -x",
        "env cat a",
        "/bin/cat a",
        "PATH=x cat a",
        "find . -delete",
        "rg --pre command pattern .",
        "grep -r pattern .",
        "jq --argfile data secret.json . input.json",
        "jq .",
        "git diff",
        "git diff --output=out",
        "git diff --no-ext-diff --no-textconv",
        "git diff --ext-diff -- src/main.py",
        "git show HEAD",
        "git status --porcelain=v1",
        "git log -p",
        "git branch -D topic",
        "git remote set-url origin example.invalid/repo",
        "git ls-files --error-unmatch secret",
        "git blame --contents other.txt -- src/main.py",
        "python3 -c pass",
        "date -s 2020-01-01",
        "npm audit",
        "pytest",
        "ls a -l",
        "cat -- -",
        "cat ''",
    ],
)
def test_other_shell_forms_still_require_write_protection(command: str) -> None:
    assert read_only_shell_paths(command) is None
    assert LocalCodingEffectClassifier()(request(command)) is ToolEffect.WORKSPACE_WRITE


@pytest.mark.parametrize(
    "command",
    [
        "cat ../secret",
        "cat .ssh/id_rsa",
        "ls .git",
        "cat link",
        "rg TODO ../outside",
        "jq . .env",
        "git diff --no-ext-diff --no-textconv -- .env",
        "git blame -- .ssh/id_rsa",
    ],
)
def test_read_classification_does_not_bypass_policy(tmp_path: Path, command: str) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "link").symlink_to(tmp_path / "secret")
    policy = CodingToolPolicy(workspace, tmp_path / "runtime", max_shell_timeout_seconds=30)
    call = request(command)
    assert LocalCodingEffectClassifier()(call) is ToolEffect.READ
    assert policy.evaluate(call, ToolEffect.READ).disposition is GovernanceDisposition.DENY


def test_read_paths_resolve_against_shell_cwd(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "src").mkdir()
    policy = CodingToolPolicy(workspace, tmp_path / "runtime", max_shell_timeout_seconds=30)
    call = request("cat ../README.md")
    call.arguments["cwd"] = str(workspace / "src")
    assert policy.evaluate(call, ToolEffect.READ).disposition is GovernanceDisposition.ALLOW
    call.arguments["cwd"] = str(workspace)
    assert policy.evaluate(call, ToolEffect.READ).disposition is GovernanceDisposition.DENY
