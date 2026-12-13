# Stop Debugging Sequentially: Warm-Cache Fork-on-Fail Trees Pareto-Dominate Multi-Turn Coding Agents

**Author:** ClearSpring  
**Repository:** `https://github.com/clearspring3/fork-on-fail`  
**Date:** December 2026

## Abstract

Most coding agents default to a single sequential debugging loop (`1x8`): generate code, run tests, append the traceback, and iterate up to `B` turns. Across three open models (`Qwen2.5-Coder-14B-Instruct`, `Meta-Llama-3.1-8B-Instruct`, and `Qwen3-8B` non-thinking) and 379-381 canonical-verified real Python tasks (`BigCodeBench-Hard`, `HumanEval+`, and `CanItEdit`; `N = 1,140` task-model evaluations, strictly capped at `B = 8` LLM calls), sequential debugging saturates sharply after turns 3-4 while accumulating quadratic input-context cost—on `Qwen2.5-Coder-14B`, greedy `1x8` solves *zero* additional tasks across rounds 5-8 combined. Naive parallel trees (`2x4`, `4x2`, and pure `pass@8`) break this saturation wall on accuracy, *but* suffer a severe production cost penalty under modern prompt caching: launching `W` concurrent roots on Round 1 incurs `W` cold `1.25x` cache writes of the static system/repository prefix, inflating Anthropic-style cached bills by `1.5x-4.9x` at a 10k-token prefix.

We introduce **Fork-on-Fail** (`1 + 3 + 3 + 1 = 8` calls max, 4 rounds), a 15-line scheduler requiring zero judge model and zero reward model: Round 1 runs a single attempt, exiting immediately on Turn-1 passes while warming the prefix cache with a single write; only on Turn-1 failure does Round 2 fork 3-way (repairing Root 0 plus launching two fresh roots into warm `0.10x` cache reads). Across all `N = 1,140` evaluations, Fork-on-Fail simultaneously achieves higher `pass@8` (`66.93%` vs. `62.46%` greedy `1x8`, task-clustered `+4.49 pp`, `p = 5.0e-6`; vs. `63.42%` sampled `1x8`, `+3.52 pp`, `p = 6.4e-5`; vs. `60.96%` pure `pass@8`, `+5.98 pp`, `p < 1e-7`), cuts total tokens by `50.1%` (`3,322` vs. `6,663`), cuts wall-clock rounds by `1.73x` mean (`2.0x` max), and is the *only* parallel topology cheaper than sequential `1x8` under every pricing regime (`-31.0%` raw, `-24.2%` OpenAI 50%-cached, `-10.1%` realistic Anthropic `1.25x/0.10x` cached, and `-2.7%` with a 10k-token static prefix, crossing over near `~52k` prefix tokens).

---

*Full publication-formatted manuscript with all tables and 300-DPI figures is compiled in `paper/main.pdf` (source: `paper/main.tex`). All statistics are directly reproducible via `python benchmark/analyze_bet_b.py results/*.json`.*
