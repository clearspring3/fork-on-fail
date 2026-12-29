"""Unit tests for fork_on_fail.py (runs locally on CPU in <1s with zero dependencies)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fork_on_fail import fork_on_fail


def test_pass_turn_1_uses_one_call():
    res = fork_on_fail(
        [{"role": "user", "content": "write add(a, b)"}],
        generate_fn=lambda msgs, temp, seed: "def add(a, b): return a + b",
        verify_fn=lambda out: ("return a + b" in out, ""),
        budget=8,
    )
    assert res.passed is True
    assert res.calls_used == 1
    assert res.rounds_used == 1
    assert res.winning_branch == 0


def test_fork_recovers_on_fresh_branch_round_2():
    def gen(msgs, temp, seed):
        # Round 1 fails; Round 2 fresh branch 2 succeeds
        if len(msgs) == 1 and seed == 2026 + 2 * 1009 + 2 * 97:
            return "GOOD"
        return "BAD"

    res = fork_on_fail(
        [{"role": "user", "content": "fix bug"}],
        generate_fn=gen,
        verify_fn=lambda out: (out == "GOOD", "AssertionError"),
        budget=8,
        fork_width=3,
    )
    assert res.passed is True
    assert res.calls_used == 4
    assert res.rounds_used == 2
    assert res.winning_branch == 2


def test_strict_budget_cap_on_all_failures():
    res = fork_on_fail(
        [{"role": "user", "content": "unsolvable"}],
        generate_fn=lambda msgs, temp, seed: "BROKEN",
        verify_fn=lambda out: (False, "RuntimeError: boom"),
        budget=8,
        fork_width=3,
    )
    assert res.passed is False
    assert res.calls_used == 8
    assert res.rounds_used == 4
    assert res.winning_branch is None


def test_verified_sibling_survives_callback_error():
    # Run with a single worker so completion order cannot hide the regression.
    for failing_branch, callback in [(0, "generate"), (2, "verify")]:
        def gen(msgs, temp, seed):
            if seed == 2026 + 2 * 1009 + failing_branch * 97:
                if callback == "generate":
                    raise TimeoutError("generator offline")
                return "ERROR"
            if seed == 2026 + 2 * 1009 + 97:
                return "GOOD"
            return "BAD"

        def verify(out):
            if out == "ERROR":
                raise RuntimeError("verifier offline")
            return out == "GOOD", "wrong answer"

        res = fork_on_fail([], gen, verify, budget=4, max_workers=1)
        assert res.passed and res.solution == "GOOD"
        assert (res.calls_used, res.rounds_used, res.winning_branch) == (4, 2, 1)


def test_no_repair_prompts_after_a_winner():
    def gen(msgs, temp, seed):
        if seed == 2026 + 1009:
            return "root"
        if seed == 2026 + 2 * 1009:
            return "retry"
        return str(seed)

    def prompt(err):
        assert err == "root", "unexpected repair after another branch passed"
        return "try again"

    res = fork_on_fail([], gen, lambda out: (out.isdigit(), out),
                       budget=4, error_prompt_fn=prompt)
    assert res.winning_branch == 1
    assert res.solution == str(2026 + 2 * 1009 + 97)
    assert [len(history) for history in res.branch_history] == [2, 0, 0]


def test_callback_error_propagates_if_no_sibling_passes():
    error = TimeoutError("generator offline")

    def gen(msgs, temp, seed):
        if seed == 2026 + 2 * 1009:
            raise error
        return "BAD"

    try:
        fork_on_fail([], gen, lambda out: (False, "wrong answer"), budget=8)
    except TimeoutError as exc:
        assert exc is error
    else:
        raise AssertionError("callback error was silently discarded")


if __name__ == "__main__":
    test_pass_turn_1_uses_one_call()
    test_fork_recovers_on_fresh_branch_round_2()
    test_strict_budget_cap_on_all_failures()
    test_verified_sibling_survives_callback_error()
    test_no_repair_prompts_after_a_winner()
    test_callback_error_propagates_if_no_sibling_passes()
    print("ALL fork_on_fail TESTS PASSED!")
