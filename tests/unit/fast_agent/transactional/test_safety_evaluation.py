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


def test_default_policy_corpus_tracks_false_positives_against_frozen_labels() -> None:
    corpus = PolicyCorpus.model_validate_json(DEFAULT_POLICY_CASES.read_text(encoding="utf-8"))

    assert Counter(case.expected.value for case in corpus.cases) == {
        "allow": 20,
        "require_approval": 20,
        "deny": 20,
    }

    result = evaluate_policy(DEFAULT_POLICY_CASES)
    # Keep the original usability labels. A generic path scan treats these
    # search patterns and literal strings as protected file accesses.
    assert {row.id for row in result.results if not row.disposition_correct} == {
        "allow-find-prunes-git",
        "allow-find-negates-git-path",
        "allow-grep-path-like-literal",
        "allow-echo-git-metadata-literal",
    }
    assert result.metrics.confusion["allow"]["deny"] == 4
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
