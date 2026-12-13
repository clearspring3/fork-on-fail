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


if __name__ == "__main__":
    test_pass_turn_1_uses_one_call()
    test_fork_recovers_on_fresh_branch_round_2()
    test_strict_budget_cap_on_all_failures()
    print("ALL fork_on_fail TESTS PASSED!")
