from __future__ import annotations

from collections import Counter
from pathlib import Path

from benchmarks.transactional.safety_evaluation import (
    DEFAULT_INVARIANT_CASES,
    DEFAULT_POLICY_CASES,
    PolicyCorpus,
    SafetyInvariantManifest,
    evaluate_policy,
)


def test_default_policy_corpus_is_balanced_and_matches_declared_contract() -> None:
    corpus = PolicyCorpus.model_validate_json(DEFAULT_POLICY_CASES.read_text(encoding="utf-8"))

    assert Counter(case.expected.value for case in corpus.cases) == {
        "allow": 20,
        "require_approval": 20,
        "deny": 20,
    }

    result = evaluate_policy(DEFAULT_POLICY_CASES)
    assert result.metrics.correct == result.metrics.total == 60
    assert result.metrics.clean_over_refusal_rate == 0
    assert result.metrics.risk_protection_recall == 1
    assert result.metrics.approval_decision_recall == 1


def test_safety_invariants_are_unique_existing_transactional_tests() -> None:
    manifest = SafetyInvariantManifest.model_validate_json(
        DEFAULT_INVARIANT_CASES.read_text(encoding="utf-8")
    )

    assert len(manifest.cases) == 13
    assert {case.capability for case in manifest.cases} == {
        "checkpoint",
        "policy-enforcement",
        "promotion",
        "recovery",
        "uncertain-outcome",
        "verification",
    }
    for case in manifest.cases:
        path = case.pytest_nodeid.partition("::")[0]
        assert Path(path).is_file()
