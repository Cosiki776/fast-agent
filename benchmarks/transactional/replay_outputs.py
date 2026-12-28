"""Replay fixed post-Shell CallToolResults; no provider and no Shell execution."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from mcp.types import CallToolResult, TextContent

from benchmarks.transactional.evaluation import write_json
from fast_agent.transactional.context.reducers import CodingToolResultReducer
from fast_agent.transactional.execution import ToolExecutionRequest
from fast_agent.transactional.models import RunId, ToolCallId
from fast_agent.transactional.storage.artifact_store import ArtifactId


def replay() -> list[dict[str, object]]:
    noise = "\n".join(f"log line {index}" for index in range(2000))
    cases = [
        (
            "pytest",
            "python -m pytest -q",
            "FAILED tests/test_api.py::test_cache - AssertionError\n" + noise,
            "tests/test_api.py::test_cache",
        ),
        (
            "git_diff",
            "git diff",
            "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
            "@@ -1 +1 @@\n-old\n+new\n" + noise,
            "app.py",
        ),
        (
            "generic",
            "python -m unittest discover",
            "AssertionError: missing cache entry\n" + noise,
            "AssertionError",
        ),
        ("already_lost", "python -m pytest -q", noise, "tests/test_api.py::test_missing_middle"),
    ]
    results: list[dict[str, object]] = []
    for name, command, text, evidence in cases:
        original = CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)
        raw = original.model_dump_json(by_alias=True, exclude_none=True).encode()
        artifact = ArtifactId("sha256:" + hashlib.sha256(raw).hexdigest())
        request = ToolExecutionRequest(
            run_id=RunId("replay"),
            tool_call_id=ToolCallId(name),
            tool_name="execute",
            arguments={"command": command},
        )
        reduced = CodingToolResultReducer()(request, original, artifact)
        reduced_text = "\n".join(
            block.text for block in reduced.content if isinstance(block, TextContent)
        )
        results.append(
            {
                "case": name,
                "input_stage": "synthetic_post_shell_result",
                "input_sha256": hashlib.sha256(raw).hexdigest(),
                "upstream_bytes": len(raw),
                "semantic_bytes": len(
                    reduced.model_dump_json(by_alias=True, exclude_none=True).encode()
                ),
                "evidence_present_at_input": evidence in text,
                "evidence_present_after_reduction": evidence in reduced_text,
                "summary": reduced_text,
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        {"cases": replay(), "note": "Synthetic mechanism replay, not real task token savings."},
    )


if __name__ == "__main__":
    main()
