from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from fast_agent.transactional.recovery.local_shell import local_write_target, retryable_read

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.transactional.models import JsonValue


@pytest.mark.parametrize("command", ["ls", "cat main.py", "grep error app.log"])
def test_retryable_read_requires_a_literal_foreground_command(command: str) -> None:
    assert retryable_read({"command": command})
    assert not retryable_read({"command": command, "background": True})
    assert not retryable_read({"command": command, "env": {"PATH": "custom"}})
    assert not retryable_read({"command": command + " | tee out"})
    assert not retryable_read({"command": command + " > out"})


@pytest.mark.parametrize("command", ["git diff -- src", "python --version", "cat $FILE", "ls *"])
def test_ambiguous_commands_never_qualify_for_automatic_reissue(command: str) -> None:
    assert not retryable_read({"command": command})


@pytest.mark.parametrize(
    "command",
    [
        "printf draft > result.txt",
        "printf '%s' -finished >> result.txt",
        r"printf '%s\n' draft > ./result.txt",
        """echo "hello world" >> 'result.txt'""",
    ],
)
def test_literal_redirect_can_create_one_new_file(command: str, tmp_path: Path) -> None:
    assert local_write_target({"command": command, "cwd": "."}, tmp_path) == "result.txt"
    assert not (tmp_path / "result.txt").exists()


def test_literal_edit_requires_an_existing_regular_file(tmp_path: Path) -> None:
    package = tmp_path / "src"
    package.mkdir()
    arguments: dict[str, JsonValue] = {"command": "sed -i 's/old/new/g' src/main.py"}
    assert local_write_target(arguments, tmp_path) is None
    (package / "main.py").write_text("old")
    assert local_write_target(arguments, tmp_path) == "src/main.py"
    assert (package / "main.py").read_text() == "old"


@pytest.mark.parametrize(
    "command",
    [
        "echo $var > file",
        'printf "$(pwd)" > file',
        "echo data > *.py",
        "echo data > file; echo other > second",
        "echo data > file\ntrue",
        "echo data | tee file",
        "echo data > file 2>&1",
        "echo data > file &",
        "printf '%n' value > file",
        "sed -i.bak 's/old/new/' file",
        "sed -i 's/old/new/e' file",
        "sed -i 's/old/new/w second' file",
        "sed -i 's/x/y/' file second",
        "echo data > /tmp/file",
        "echo data > ../file",
        "echo data > .git/config",
        "echo data > .env",
        "echo data > credentials.json",
        "echo data > secrets/token",
        "echo data > directory",
        "echo data > missing/file",
    ],
)
def test_ambiguous_or_unmanaged_writes_are_not_recoverable(command: str, tmp_path: Path) -> None:
    (tmp_path / "file").touch()
    for name in (".git", "directory", "secrets"):
        (tmp_path / name).mkdir()
    assert local_write_target({"command": command}, tmp_path) is None


@pytest.mark.parametrize(
    "options",
    [
        {"background": True},
        {"run_in_background": True},
        {"lifecycle": "persistent"},
        {"cwd": "src"},
        {"working_directory": "/tmp"},
        {"env": {}},
    ],
)
def test_execution_overrides_cannot_expand_the_write_scope(
    options: dict[str, JsonValue], tmp_path: Path
) -> None:
    assert local_write_target({"command": "echo value > file", **options}, tmp_path) is None


def test_links_cannot_alias_a_recoverable_file(tmp_path: Path) -> None:
    package = tmp_path / "src"
    package.mkdir()
    target = package / "file"
    target.touch()
    (tmp_path / "linked").symlink_to(package, target_is_directory=True)
    (tmp_path / "link").symlink_to(target)
    (tmp_path / "alias").hardlink_to(target)
    for name in ("linked/new", "link", "src/file", "alias"):
        assert local_write_target({"command": f"printf draft > {name}"}, tmp_path) is None
