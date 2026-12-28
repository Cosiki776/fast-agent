import asyncio
import shlex
from pathlib import Path
from shutil import which

import pytest

from fast_agent.tools.bubblewrap_environment import BubblewrapEnvironment
from fast_agent.tools.execution_environment import ShellExecutionRequest
from fast_agent.tools.execution_permissions import network_access_scope


@pytest.mark.asyncio
@pytest.mark.skipif(which("bwrap") is None, reason="Bubblewrap is not installed")
async def test_bubblewrap_limits_operations_to_bound_workspace(tmp_path: Path) -> None:
    source = tmp_path / "source"
    candidate = tmp_path / "candidate"
    source.mkdir()
    candidate.mkdir()
    environment = BubblewrapEnvironment(workspace=source)

    try:
        await environment.open()
        await environment.write_text("source.txt", "source")
        assert await environment.read_text("source.txt") == "source"

        environment.bind_workspace(source, read_only=True)
        with pytest.raises(OSError):
            await environment.write_text("blocked.txt", "blocked")

        environment.bind_workspace(candidate)
        await environment.write_text("candidate.txt", "candidate")
        execution = await environment.execute(
            ShellExecutionRequest(command="test ! -e /home && printf isolated")
        )

        assert execution.result.exit_code == 0
        assert execution.result.stdout == "isolated"
        assert (candidate / "candidate.txt").read_text(encoding="utf-8") == "candidate"
        assert not (source / "candidate.txt").exists()
        with pytest.raises(OSError, match="escapes Bubblewrap workspace"):
            environment.resolve_path(str(source / "source.txt"))
    finally:
        await environment.close()


@pytest.mark.asyncio
async def test_bubblewrap_fails_closed_when_binary_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("fast_agent.tools.bubblewrap_environment.shutil.which", lambda _: None)
    environment = BubblewrapEnvironment(workspace=tmp_path)

    with pytest.raises(RuntimeError, match="no unsandboxed fallback"):
        await environment.open()


@pytest.mark.asyncio
@pytest.mark.skipif(which("bwrap") is None, reason="Bubblewrap is not installed")
async def test_bubblewrap_shares_network_for_one_approved_call(tmp_path: Path) -> None:
    async def respond(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        del reader
        writer.write(b"approved")
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_server(respond, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    script = (
        "import socket,sys; "
        "s=socket.create_connection(('127.0.0.1',int(sys.argv[1])),2); "
        "print(s.recv(32).decode())"
    )
    command = shlex.join(["/usr/bin/python3", "-I", "-c", script, str(port)])
    environment = BubblewrapEnvironment(workspace=tmp_path, network="approved")

    try:
        await environment.open()
        blocked = await environment.execute(ShellExecutionRequest(command=command, timeout=5))
        assert blocked.result.exit_code != 0

        with network_access_scope(True):
            allowed = await environment.execute(ShellExecutionRequest(command=command, timeout=5))
        assert allowed.result.exit_code == 0
        assert allowed.result.stdout.strip() == "approved"

        blocked_again = await environment.execute(ShellExecutionRequest(command=command, timeout=5))
        assert blocked_again.result.exit_code != 0
    finally:
        await environment.close()
        server.close()
        await server.wait_closed()
