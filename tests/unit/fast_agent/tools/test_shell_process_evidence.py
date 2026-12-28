from __future__ import annotations

import asyncio
import logging
import os
import sys
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from fast_agent.tools import shell_process_evidence as evidence
from fast_agent.tools.local_shell_executor import LocalShellExecutor
from fast_agent.tools.shell_process_evidence import (
    ShellProcessState,
    discard_shell_process,
    shell_process_scope,
    shell_process_state,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux procfs")


@pytest.mark.asyncio
async def test_scope_tracks_only_spawned_shell_until_its_session_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = LocalShellExecutor(logger=logging.getLogger(__name__), working_directory=tmp_path)
    with shell_process_scope(tmp_path, "tx"):
        assert shell_process_state(tmp_path, "tx") is ShellProcessState.UNKNOWN
        task = asyncio.create_task(executor.execute("exec sleep 30"))
    try:
        async with asyncio.timeout(5):
            while shell_process_state(tmp_path, "tx") is ShellProcessState.UNKNOWN:
                await asyncio.sleep(0.01)
        assert shell_process_state(tmp_path, "tx") is ShellProcessState.ALIVE
        assert shell_process_state(tmp_path, "other") is ShellProcessState.UNKNOWN

        def missing_group(pgid: int, sig: int) -> None:
            assert sig == 0
            raise ProcessLookupError

        with monkeypatch.context() as patch:
            patch.setattr(os, "killpg", missing_group)
            # Session members still count if the initial process group is gone.
            assert shell_process_state(tmp_path, "tx") is ShellProcessState.ALIVE
        with monkeypatch.context() as patch:
            patch.setattr(evidence, "_pid_namespace", lambda: -1)
            assert shell_process_state(tmp_path, "tx") is ShellProcessState.UNKNOWN
        with monkeypatch.context() as patch:
            patch.setattr(evidence, "_boot", uuid4)
            assert shell_process_state(tmp_path, "tx") is ShellProcessState.STOPPED
            patch.setattr(evidence, "_machine", lambda: "different-machine")
            assert shell_process_state(tmp_path, "tx") is ShellProcessState.UNKNOWN
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert shell_process_state(tmp_path, "tx") is ShellProcessState.STOPPED


@pytest.mark.asyncio
async def test_missing_or_corrupt_evidence_never_proves_termination(tmp_path: Path) -> None:
    executor = LocalShellExecutor(logger=logging.getLogger(__name__), working_directory=tmp_path)
    with shell_process_scope(None, "disabled"):
        await executor.execute("true")
    await executor.execute("true")
    assert not list(tmp_path.iterdir())

    with shell_process_scope(tmp_path, "tx"):
        await executor.execute("true")
    assert shell_process_state(tmp_path, "tx") is ShellProcessState.STOPPED
    (record,) = tmp_path.glob("*.json")
    moved = record.rename(tmp_path / "moved")
    record.symlink_to(moved)
    assert shell_process_state(tmp_path, "tx") is ShellProcessState.UNKNOWN
    discard_shell_process(tmp_path, "tx")
    assert record.is_symlink() and moved.is_file()
    record.unlink()
    moved.rename(record)
    record.write_bytes(b"{")
    assert shell_process_state(tmp_path, "tx") is ShellProcessState.UNKNOWN
    discard_shell_process(tmp_path, "tx")
    assert not record.exists()
