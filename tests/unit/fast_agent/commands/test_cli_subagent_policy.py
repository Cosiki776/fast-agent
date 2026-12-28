from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from click.utils import strip_ansi
from typer.testing import CliRunner

from fast_agent import FastAgent
from fast_agent.agents.subagent_tool import SUBAGENT_TOOL_NAME, install_subagent_tool
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.cli.commands.go import app as go_app
from fast_agent.cli.runtime.agent_setup import (
    _apply_cli_subagent_overrides,
    _apply_transactional_request_constraints,
)
from fast_agent.cli.runtime.request_builders import build_command_run_request

if TYPE_CHECKING:
    from pathlib import Path


def _request(
    tmp_path: Path,
    *,
    subagents: bool | None = None,
    subagent_model: str | None = None,
    message: str | None = None,
):
    return build_command_run_request(
        name="test",
        instruction_option=None,
        config_path=None,
        servers=None,
        urls=None,
        auth=None,
        client_metadata_url=None,
        agent_cards=None,
        card_tools=None,
        model="passthrough",
        message=message,
        prompt_file=None,
        result_file=None,
        resume=None,
        npx=None,
        uvx=None,
        stdio=None,
        target_agent_name=None,
        skills_directory=None,
        home=tmp_path,
        shell_enabled=False,
        mode="interactive",
        subagents=subagents,
        subagent_model=subagent_model,
    )


@pytest.mark.unit
def test_cli_subagents_enable_a_generated_no_card_agent(tmp_path) -> None:
    fast = FastAgent("test", parse_cli_args=False)

    @fast.agent(name="agent", model="passthrough", default=True)
    async def generated_agent() -> None:
        pass

    _apply_cli_subagent_overrides(fast, _request(tmp_path, subagents=True))
    config = fast.agents["agent"]["config"]
    agent = ToolAgent(config)

    assert install_subagent_tool(agent)
    assert SUBAGENT_TOOL_NAME in agent._execution_tools


@pytest.mark.unit
def test_cli_no_subagents_overrides_enabled_card(tmp_path) -> None:
    card = tmp_path / "card.yaml"
    card.write_text(
        "type: agent\nname: card\nmodel: passthrough\nsubagents: true\n",
        encoding="utf-8",
    )
    fast = FastAgent("test", parse_cli_args=False)
    fast.load_agents(str(card))

    config = fast.agents["card"]["config"]
    assert install_subagent_tool(ToolAgent(config)) is True

    _apply_cli_subagent_overrides(fast, _request(tmp_path, subagents=False))
    assert config.subagents is False
    assert config.subagent_activation_source == "cli"
    assert install_subagent_tool(ToolAgent(config)) is False


@pytest.mark.unit
def test_card_disable_overrides_positive_cli_activation(tmp_path) -> None:
    card = tmp_path / "card.yaml"
    card.write_text(
        "type: agent\nname: card\nmodel: passthrough\nsubagents: false\n",
        encoding="utf-8",
    )
    fast = FastAgent("test", parse_cli_args=False)
    fast.load_agents(str(card))

    config = fast.agents["card"]["config"]
    _apply_cli_subagent_overrides(
        fast,
        _request(tmp_path, subagent_model="child-model"),
    )

    assert config.subagents is False
    assert config.subagent_activation_source == "configuration"
    assert config.subagent_model is None
    assert install_subagent_tool(ToolAgent(config)) is False


@pytest.mark.unit
def test_cli_rejects_no_subagents_with_subagent_model() -> None:
    result = CliRunner().invoke(
        go_app,
        ["--no-subagents", "--subagent-model", "child-model"],
    )

    assert result.exit_code == 2
    output = strip_ansi(result.output)
    assert "Cannot combine --subagent-model with" in output
    assert "--no-subagents." in output


@pytest.mark.unit
def test_transactional_profile_disables_subagents_and_runtime_reenable(tmp_path: Path) -> None:
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text("transactional:\n  profile: reducer\n", encoding="utf-8")
    request = _request(tmp_path, subagents=True)
    request.config_path = str(config_path)
    fast = FastAgent("test", parse_cli_args=False)

    @fast.agent(name="agent", model="passthrough", default=True)
    async def generated_agent() -> None:
        pass

    _apply_transactional_request_constraints(request)
    _apply_cli_subagent_overrides(fast, request)
    config = fast.agents["agent"]["config"]

    assert request.subagents is False
    assert config.subagents is False
    assert config.subagent_activation_source == "configuration"
    assert install_subagent_tool(ToolAgent(config)) is False


@pytest.mark.unit
@pytest.mark.parametrize(
    ("profile", "field", "value"), [("full", "no_home", True), ("reducer", "resume", "latest")]
)
def test_transactional_profile_rejects_unsupported_startup_before_build(
    tmp_path: Path,
    profile: str,
    field: str,
    value: object,
) -> None:
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text(f"transactional:\n  profile: {profile}\n", encoding="utf-8")
    request = _request(tmp_path)
    request.config_path = str(config_path)
    setattr(request, field, value)

    with pytest.raises(ValueError, match="transactional"):
        _apply_transactional_request_constraints(request)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("message", "resume", "auto_resume"),
    [
        (None, "chosen-session", True),
        (None, "chosen-session", False),
        ("Different task", None, True),
        (None, None, False),
    ],
)
def test_full_cli_does_not_select_another_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    message: str | None,
    resume: str | None,
    auto_resume: bool,
) -> None:
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text(f"transactional:\n  profile: full\n  auto_resume: {auto_resume}\n")
    monkeypatch.setattr(
        "fast_agent.transactional.restart.discover_interrupted_session",
        lambda *_: "unrequested-session",
    )
    request = _request(tmp_path, message=message)
    request.config_path = str(config_path)
    request.resume = resume

    _apply_transactional_request_constraints(request)

    assert request.resume == resume
    assert request.transactional_restart is (message is None)
