from __future__ import annotations

import sys
from unittest.mock import AsyncMock

import pytest

from fast_agent.cli.runtime.tool_approval import CliToolApprovalHandler, confirm_interrupted_action


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["Y", "yes", "n", "no", None, "", "continue"])
async def test_restart_review_requires_an_explicit_yes(
    monkeypatch: pytest.MonkeyPatch, selection: str | None
) -> None:
    choose = AsyncMock(return_value=selection)
    monkeypatch.setattr("fast_agent.cli.runtime.tool_approval.get_selection_input", choose)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    assert await confirm_interrupted_action("Resume") is (selection in {"Y", "yes"})
    choose.assert_awaited_once()
    assert "[y/N]" in choose.await_args_list[0].args[0]


@pytest.mark.asyncio
async def test_restart_review_never_consumes_piped_input(monkeypatch: pytest.MonkeyPatch) -> None:
    choose = AsyncMock(return_value="yes")
    monkeypatch.setattr("fast_agent.cli.runtime.tool_approval.get_selection_input", choose)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert not await confirm_interrupted_action("Resume")
    choose.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("selection", "allowed"), [("a", True), ("deny", False), (None, False)])
async def test_cli_tool_approval_is_allow_once_or_deny(
    monkeypatch: pytest.MonkeyPatch,
    selection: str | None,
    allowed: bool,
) -> None:
    async def choose(*args, **kwargs) -> str | None:
        del args, kwargs
        return selection

    monkeypatch.setattr("fast_agent.cli.runtime.tool_approval.get_selection_input", choose)

    result = await CliToolApprovalHandler().check_permission(
        "remote_tool",
        "example-server",
        {"target": "external"},
        "call-1",
    )

    assert result.allowed is allowed
    assert result.remember is False
    assert result.is_cancelled is (selection is None)
