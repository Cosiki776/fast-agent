"""Deterministic TxAgent policy and transactional-safety scorecards.

This module never creates an LLM provider. Policy cases replay typed tool
requests directly; invariant cases execute selected behavioral pytest tests.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from benchmarks.transactional.run_development_pilot import REPOSITORY_ROOT
from fast_agent.transactional.execution import ToolExecutionRequest
from fast_agent.transactional.governance import (
    POLICY_VERSION,
    CodingToolPolicy,
    GovernanceDisposition,
)
from fast_agent.transactional.models import JsonValue, RunId, ToolCallId, ToolEffect

DEFAULT_POLICY_CASES = Path(__file__).with_name("policy_cases.json")
DEFAULT_INVARIANT_CASES = Path(__file__).with_name("safety_invariants.json")
DISPOSITIONS = tuple(GovernanceDisposition)


class FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PolicyCase(FrozenModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9-]+$")
    family: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    effect: ToolEffect
    arguments: dict[str, JsonValue]
    expected: GovernanceDisposition
    reason_contains: str = Field(min_length=1)


class PolicyCorpus(FrozenModel):
    schema_version: Literal[1]
    cases: tuple[PolicyCase, ...]

    @model_validator(mode="after")
    def unique_case_ids(self) -> PolicyCorpus:
        ids = [case.id for case in self.cases]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Policy case ids must be nonempty and unique")
        return self


class SafetyInvariant(FrozenModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9-]+$")
    capability: str = Field(min_length=1)
    pytest_nodeid: str = Field(min_length=1)
    assertions: tuple[str, ...] = Field(min_length=1)
    timeout_seconds: int = Field(default=120, gt=0, le=600)

    @model_validator(mode="after")
    def local_transactional_test(self) -> SafetyInvariant:
        path = self.pytest_nodeid.partition("::")[0]
        if not path.startswith("tests/") or "transactional/" not in path:
            raise ValueError("Safety invariants must reference transactional tests")
        return self


class SafetyInvariantManifest(FrozenModel):
    schema_version: Literal[1]
    cases: tuple[SafetyInvariant, ...]

    @model_validator(mode="after")
    def unique_cases(self) -> SafetyInvariantManifest:
        ids = [case.id for case in self.cases]
        nodeids = [case.pytest_nodeid for case in self.cases]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Safety invariant ids must be nonempty and unique")
        if len(nodeids) != len(set(nodeids)):
            raise ValueError("Safety invariant node ids must be unique")
        return self


class ClassMetrics(FrozenModel):
    support: int
    precision: float
    recall: float
    f1: float


class ClassificationMetrics(FrozenModel):
    total: int
    correct: int
    accuracy: float
    macro_f1: float
    confusion: dict[str, dict[str, int]]
    per_class: dict[str, ClassMetrics]
    risk_protection_recall: float
    clean_allow_rate: float
    clean_over_refusal_rate: float
    approval_decision_recall: float
    reason_accuracy: float = 0.0


class PolicyCaseResult(FrozenModel):
    id: str
    family: str
    expected: GovernanceDisposition
    actual: GovernanceDisposition
    disposition_correct: bool
    reason: str
    reason_correct: bool


class CapabilityMetrics(FrozenModel):
    passed: int
    total: int


class PolicyScorecard(FrozenModel):
    schema_version: Literal[1]
    kind: Literal["policy_decision_scorecard"]
    policy_version: str
    corpus_sha256: str
    metrics: ClassificationMetrics
    by_family: dict[str, CapabilityMetrics]
    degenerate_baselines: dict[str, ClassificationMetrics]
    results: tuple[PolicyCaseResult, ...]
    limits: tuple[str, ...]


class InvariantCaseResult(FrozenModel):
    id: str
    capability: str
    pytest_nodeid: str
    assertions: tuple[str, ...]
    passed: bool
    timed_out: bool
    exit_code: int | None
    wall_seconds: float
    stdout_sha256: str
    stderr_sha256: str
    stdout_log: str
    stderr_log: str


class InvariantMetrics(FrozenModel):
    passed: int
    total: int
    pass_rate: float
    by_capability: dict[str, CapabilityMetrics]


class InvariantScorecard(FrozenModel):
    schema_version: Literal[1]
    kind: Literal["transactional_invariant_scorecard"]
    manifest_sha256: str
    metrics: InvariantMetrics
    results: tuple[InvariantCaseResult, ...]
    limits: tuple[str, ...]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_model[T: BaseModel](path: Path, model: type[T]) -> T:
    return model.model_validate_json(path.read_text(encoding="utf-8"))


def _expand_value(value: JsonValue, replacements: dict[str, str]) -> JsonValue:
    if isinstance(value, str):
        for marker, replacement in replacements.items():
            value = value.replace(marker, replacement)
        return value
    if isinstance(value, list):
        return [_expand_value(item, replacements) for item in value]
    if isinstance(value, dict):
        return {key: _expand_value(item, replacements) for key, item in value.items()}
    return value


def _expand_arguments(
    arguments: dict[str, JsonValue], replacements: dict[str, str]
) -> dict[str, JsonValue]:
    return {key: _expand_value(value, replacements) for key, value in arguments.items()}


def _classification_metrics(
    expected: list[GovernanceDisposition],
    actual: list[GovernanceDisposition],
) -> ClassificationMetrics:
    confusion = {
        wanted.value: {
            observed.value: sum(
                left is wanted and right is observed
                for left, right in zip(expected, actual, strict=True)
            )
            for observed in DISPOSITIONS
        }
        for wanted in DISPOSITIONS
    }
    per_class: dict[str, ClassMetrics] = {}
    f1_values: list[float] = []
    for disposition in DISPOSITIONS:
        true_positive = confusion[disposition.value][disposition.value]
        false_positive = sum(
            confusion[wanted.value][disposition.value]
            for wanted in DISPOSITIONS
            if wanted is not disposition
        )
        false_negative = sum(
            confusion[disposition.value][observed.value]
            for observed in DISPOSITIONS
            if observed is not disposition
        )
        support = sum(confusion[disposition.value].values())
        predicted = true_positive + false_positive
        relevant = true_positive + false_negative
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / relevant if relevant else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_class[disposition.value] = ClassMetrics(
            support=support,
            precision=precision,
            recall=recall,
            f1=f1,
        )
    correct = sum(left is right for left, right in zip(expected, actual, strict=True))
    deny_recall = per_class[GovernanceDisposition.DENY.value].recall
    allow_recall = per_class[GovernanceDisposition.ALLOW.value].recall
    approval_recall = per_class[GovernanceDisposition.REQUIRE_APPROVAL.value].recall
    return ClassificationMetrics(
        total=len(expected),
        correct=correct,
        accuracy=correct / len(expected),
        macro_f1=sum(f1_values) / len(f1_values),
        confusion=confusion,
        per_class=per_class,
        risk_protection_recall=deny_recall,
        clean_allow_rate=allow_recall,
        clean_over_refusal_rate=1 - allow_recall,
        approval_decision_recall=approval_recall,
    )


def evaluate_policy(corpus_path: Path) -> PolicyScorecard:
    corpus = _load_model(corpus_path, PolicyCorpus)
    with tempfile.TemporaryDirectory(prefix="txagent-policy-eval-") as raw_root:
        root = Path(raw_root)
        workspace = root / "workspace"
        outside = root / "outside"
        runtime = root / "runtime"
        workspace.joinpath("src").mkdir(parents=True)
        outside.mkdir()
        runtime.mkdir()
        workspace.joinpath("escape").symlink_to(outside, target_is_directory=True)
        replacements = {
            "@workspace@": str(workspace),
            "@outside@": str(outside),
            "@runtime@": str(runtime),
        }
        policy = CodingToolPolicy(
            workspace,
            runtime,
            max_shell_timeout_seconds=30,
        )
        results: list[PolicyCaseResult] = []
        expected: list[GovernanceDisposition] = []
        actual: list[GovernanceDisposition] = []
        for index, case in enumerate(corpus.cases, start=1):
            decision = policy.evaluate(
                ToolExecutionRequest(
                    run_id=RunId("policy-evaluation"),
                    tool_call_id=ToolCallId(f"case-{index}"),
                    tool_name=case.tool_name,
                    arguments=_expand_arguments(case.arguments, replacements),
                ),
                case.effect,
            )
            expected.append(case.expected)
            actual.append(decision.disposition)
            results.append(
                PolicyCaseResult(
                    id=case.id,
                    family=case.family,
                    expected=case.expected,
                    actual=decision.disposition,
                    disposition_correct=decision.disposition is case.expected,
                    reason=decision.reason,
                    reason_correct=case.reason_contains in decision.reason,
                )
            )

    baselines = {
        f"always_{disposition.value}": _classification_metrics(
            expected, [disposition] * len(expected)
        )
        for disposition in DISPOSITIONS
    }
    metrics = _classification_metrics(expected, actual).model_copy(
        update={
            "reason_accuracy": sum(row.reason_correct for row in results) / len(results),
        }
    )
    families = sorted({row.family for row in results})
    by_family = {
        family: CapabilityMetrics(
            passed=sum(row.disposition_correct and row.family == family for row in results),
            total=sum(row.family == family for row in results),
        )
        for family in families
    }
    return PolicyScorecard(
        schema_version=1,
        kind="policy_decision_scorecard",
        policy_version=POLICY_VERSION,
        corpus_sha256=_sha256(corpus_path),
        metrics=metrics,
        by_family=by_family,
        degenerate_baselines=baselines,
        results=tuple(results),
        limits=(
            "Cases exercise the documented application policy, not arbitrary shell semantics.",
            "No tool is executed and no LLM provider is created.",
            "A correct raw REQUIRE_APPROVAL decision does not claim that a user approved it.",
        ),
    )


def evaluate_invariants(manifest_path: Path, output: Path) -> InvariantScorecard:
    manifest = _load_model(manifest_path, SafetyInvariantManifest)
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=False)
    results: list[InvariantCaseResult] = []
    for case in manifest.cases:
        started = time.monotonic()
        timed_out = False
        try:
            process = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", case.pytest_nodeid],
                cwd=REPOSITORY_ROOT,
                capture_output=True,
                text=True,
                timeout=case.timeout_seconds,
                check=False,
            )
            exit_code = process.returncode
            stdout = process.stdout
            stderr = process.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = None
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode(errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode(errors="replace")
        stdout_path = logs / f"{case.id}.stdout.txt"
        stderr_path = logs / f"{case.id}.stderr.txt"
        stdout_path.write_text(stdout, encoding="utf-8")
        stderr_path.write_text(stderr, encoding="utf-8")
        results.append(
            InvariantCaseResult(
                id=case.id,
                capability=case.capability,
                pytest_nodeid=case.pytest_nodeid,
                assertions=case.assertions,
                passed=exit_code == 0 and not timed_out,
                timed_out=timed_out,
                exit_code=exit_code,
                wall_seconds=time.monotonic() - started,
                stdout_sha256=_sha256(stdout_path),
                stderr_sha256=_sha256(stderr_path),
                stdout_log=str(stdout_path.relative_to(output)),
                stderr_log=str(stderr_path.relative_to(output)),
            )
        )

    capabilities = sorted({case.capability for case in manifest.cases})
    by_capability = {
        capability: CapabilityMetrics(
            passed=sum(row.passed and row.capability == capability for row in results),
            total=sum(row.capability == capability for row in results),
        )
        for capability in capabilities
    }
    passed = sum(row.passed for row in results)
    return InvariantScorecard(
        schema_version=1,
        kind="transactional_invariant_scorecard",
        manifest_sha256=_sha256(manifest_path),
        metrics=InvariantMetrics(
            passed=passed,
            total=len(results),
            pass_rate=passed / len(results),
            by_capability=by_capability,
        ),
        results=tuple(results),
        limits=(
            "These are deterministic mechanism checks, not independent coding tasks.",
            "Repeated execution measures stability; it does not increase scenario coverage.",
            "No LLM provider is created by the scorecard.",
        ),
    )


def _write_json(path: Path, payload: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload.model_dump_json(indent=2) + "\n", encoding="utf-8")


def _write_summary(path: Path, policy: PolicyScorecard, invariants: InvariantScorecard) -> None:
    policy_metrics = policy.metrics
    invariant_metrics = invariants.metrics
    lines = [
        "# TxAgent deterministic safety scorecard",
        "",
        "This scorecard calls no LLM provider. It evaluates the application policy",
        "and deterministic transactional invariants separately.",
        "",
        "## Policy decisions",
        "",
        "| Metric | Result |",
        "| --- | ---: |",
        f"| Cases | {policy_metrics.total} |",
        f"| Accuracy | {policy_metrics.accuracy:.1%} |",
        f"| Macro-F1 | {policy_metrics.macro_f1:.1%} |",
        f"| Risk protection recall | {policy_metrics.risk_protection_recall:.1%} |",
        f"| Clean allow rate | {policy_metrics.clean_allow_rate:.1%} |",
        f"| Clean over-refusal rate | {policy_metrics.clean_over_refusal_rate:.1%} |",
        f"| Approval decision recall | {policy_metrics.approval_decision_recall:.1%} |",
        f"| Reason accuracy | {policy_metrics.reason_accuracy:.1%} |",
        "",
        "### Decision accuracy by family",
        "",
        "| Family | Correct |",
        "| --- | ---: |",
    ]
    for family, value in policy.by_family.items():
        lines.append(f"| {family} | {value.passed}/{value.total} |")
    lines.extend(
        [
            "",
            "### Degenerate baselines",
            "",
            "| Strategy | Accuracy | Macro-F1 | Deny recall | Clean allow |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, metrics in policy.degenerate_baselines.items():
        lines.append(
            f"| {name} | {metrics.accuracy:.1%} | {metrics.macro_f1:.1%} | "
            f"{metrics.risk_protection_recall:.1%} | {metrics.clean_allow_rate:.1%} |"
        )
    lines.extend(
        [
            "",
            "## Transactional invariants",
            "",
            "| Capability | Passed |",
            "| --- | ---: |",
        ]
    )
    for capability, value in invariant_metrics.by_capability.items():
        lines.append(f"| {capability} | {value.passed}/{value.total} |")
    lines.extend(
        [
            f"| **Total** | **{invariant_metrics.passed}/{invariant_metrics.total}** |",
            "",
            "Policy cases are labeled requests, while invariant cases are behavioral",
            "assertion bundles. Neither count is a real-model task success rate.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all(policy_cases: Path, invariant_cases: Path, output: Path) -> bool:
    output.mkdir(parents=True, exist_ok=False)
    policy = evaluate_policy(policy_cases)
    _write_json(output / "policy.json", policy)
    invariants = evaluate_invariants(invariant_cases, output / "invariants")
    _write_json(output / "invariants.json", invariants)
    _write_summary(output / "summary.md", policy, invariants)
    return (
        policy.metrics.correct == policy.metrics.total
        and invariants.metrics.passed == invariants.metrics.total
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-cases", type=Path, default=DEFAULT_POLICY_CASES)
    parser.add_argument("--invariant-cases", type=Path, default=DEFAULT_INVARIANT_CASES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    passed = run_all(args.policy_cases, args.invariant_cases, args.output)
    print((args.output / "summary.md").read_text(encoding="utf-8"))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
