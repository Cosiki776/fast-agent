from __future__ import annotations

import pytest

from fast_agent.transactional.budget import (
    BudgetDimension,
    RunBudgetLimits,
    RunBudgetSnapshot,
    RunBudgetTracker,
)


def test_waiting_for_verification_input_preserves_consumption() -> None:
    now = 0.0
    budget = RunBudgetTracker(RunBudgetLimits(max_wall_time_seconds=10), clock=lambda: now)
    budget.start_llm_call()
    budget.start_tool_call()
    now = 4.0
    budget.pause_for_user_input()
    now = 100.0
    assert budget.snapshot.elapsed_seconds == 4.0
    budget.resume_after_user_input()
    now = 103.0
    assert budget.snapshot.elapsed_seconds == 7.0
    assert budget.snapshot.llm_calls == 1
    assert budget.snapshot.tool_calls == 1
    now = 106.0
    assert not budget.check_wall_time().allowed


def test_nested_user_wait_does_not_resume_outer_pause() -> None:
    now = 0.0
    budget = RunBudgetTracker(RunBudgetLimits(), clock=lambda: now)
    now = 2.0
    budget.pause_for_user_input()
    with budget.waiting_for_user_input():
        now = 10.0
        with budget.waiting_for_user_input():
            now = 20.0
    now = 30.0
    assert budget.snapshot.elapsed_seconds == 2.0
    budget.resume_after_user_input()
    now = 33.0
    assert budget.snapshot.elapsed_seconds == 5.0


def test_tool_call_budget_refuses_the_next_action_at_hard_limit() -> None:
    tracker = RunBudgetTracker(RunBudgetLimits(max_tool_calls=2))

    assert tracker.start_tool_call().allowed is True
    second = tracker.start_tool_call()
    exhausted = tracker.start_tool_call()

    assert second.allowed is True
    assert second.warnings == (BudgetDimension.TOOL_CALLS,)
    assert exhausted.allowed is False
    assert exhausted.exhausted == (BudgetDimension.TOOL_CALLS,)
    assert tracker.snapshot.tool_calls == 2


def test_artifact_output_budget_blocks_the_following_tool_call() -> None:
    tracker = RunBudgetTracker(RunBudgetLimits(max_artifact_output_bytes=100))

    assert tracker.start_tool_call().allowed is True
    tracker.record_artifact_output(100)
    decision = tracker.start_tool_call()

    assert decision.allowed is False
    assert decision.exhausted == (BudgetDimension.ARTIFACT_OUTPUT_BYTES,)
    assert tracker.snapshot.artifact_output_bytes == 100


def test_llm_and_token_budgets_share_run_state() -> None:
    tracker = RunBudgetTracker(RunBudgetLimits(max_llm_calls=3, max_tokens=10))

    assert tracker.start_llm_call().allowed is True
    tracker.record_token_usage(10)
    decision = tracker.start_llm_call()

    assert decision.allowed is False
    assert decision.exhausted == (BudgetDimension.TOKENS,)
    assert tracker.snapshot.llm_calls == 1
    assert tracker.snapshot.total_tokens == 10


def test_missing_provider_usage_is_unknown_and_not_estimated() -> None:
    tracker = RunBudgetTracker(RunBudgetLimits(max_llm_calls=2, max_tokens=1))

    assert tracker.start_llm_call().allowed is True
    tracker.record_token_usage(None)
    second = tracker.start_llm_call()

    assert second.allowed is True
    assert tracker.snapshot.total_tokens is None
    assert tracker.start_llm_call().exhausted == (BudgetDimension.LLM_CALLS,)


def test_wall_time_uses_injected_monotonic_clock() -> None:
    now = 10.0

    def clock() -> float:
        return now

    tracker = RunBudgetTracker(RunBudgetLimits(max_wall_time_seconds=5), clock=clock)
    now = 15.0

    decision = tracker.check_wall_time()

    assert decision.allowed is False
    assert decision.exhausted == (BudgetDimension.WALL_TIME,)
    assert tracker.snapshot.elapsed_seconds == 5.0


def test_remaining_wall_time_is_bounded_at_zero() -> None:
    now = 10.0

    def clock() -> float:
        return now

    tracker = RunBudgetTracker(RunBudgetLimits(max_wall_time_seconds=5), clock=clock)
    now = 12.0
    assert tracker.remaining_wall_time_seconds() == 3.0
    now = 20.0
    assert tracker.remaining_wall_time_seconds() == 0.0


def test_recovery_budget_has_a_separate_controlled_action() -> None:
    tracker = RunBudgetTracker(RunBudgetLimits(max_recovery_attempts=1))

    assert tracker.start_recovery().allowed is True
    decision = tracker.start_recovery()

    assert decision.allowed is False
    assert decision.exhausted == (BudgetDimension.RECOVERY_ATTEMPTS,)
    assert tracker.snapshot.recovery_attempts == 1


def test_recovery_remains_available_after_wall_time_is_exhausted() -> None:
    now = 0.0

    def clock() -> float:
        return now

    tracker = RunBudgetTracker(
        RunBudgetLimits(max_wall_time_seconds=1, max_recovery_attempts=1),
        clock=clock,
    )
    now = 1.0

    assert tracker.start_recovery().allowed is True
    assert tracker.start_llm_call().exhausted == (BudgetDimension.WALL_TIME,)


def test_budget_limits_reject_negative_values() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        RunBudgetLimits(max_tool_calls=-1)
    with pytest.raises(ValueError, match="non-negative"):
        RunBudgetLimits(max_wall_time_seconds=-0.1)


def test_restart_preserves_spent_budget_and_charges_only_active_time() -> None:
    now = 80.0
    limits = RunBudgetLimits(
        max_llm_calls=1,
        max_tokens=10,
        max_tool_calls=1,
        max_artifact_output_bytes=32,
        max_recovery_attempts=1,
        max_wall_time_seconds=10,
    )
    saved: list[RunBudgetSnapshot] = []
    original = RunBudgetTracker(limits, clock=lambda: now)
    original.on_change(saved.append)
    original.start_llm_call()
    original.record_token_usage(10)
    original.start_tool_call()
    original.record_artifact_output(32)
    now += 7
    original.start_recovery()

    now = 1.0
    resumed = RunBudgetTracker(limits, clock=lambda: now)
    resumed.restore(saved[-1])
    resumed.on_change(saved.append)
    assert resumed.start_llm_call().exhausted == (BudgetDimension.LLM_CALLS, BudgetDimension.TOKENS)
    assert resumed.start_tool_call().exhausted == (
        BudgetDimension.TOOL_CALLS,
        BudgetDimension.ARTIFACT_OUTPUT_BYTES,
    )
    assert resumed.start_recovery().exhausted == (BudgetDimension.RECOVERY_ATTEMPTS,)
    assert resumed.remaining_wall_time_seconds() == 3.0
    now += 3
    assert not resumed.check_wall_time().allowed

    resumed.reset()
    assert saved[-1].llm_calls == 0
    assert resumed.start_tool_call().allowed
    assert saved[-1].tool_calls == 1


def test_restart_charges_inflight_calls_and_preserves_unknown_usage() -> None:
    limits = RunBudgetLimits(max_llm_calls=2)
    original = RunBudgetTracker(limits)
    saved: list[RunBudgetSnapshot] = []
    original.on_change(saved.append)
    original.start_llm_call()
    original.record_token_usage(None)
    original.start_llm_call()

    resumed = RunBudgetTracker(limits)
    resumed.restore(saved[-1])
    assert resumed.snapshot.total_tokens is None
    assert not resumed.start_llm_call().allowed
