# Stop Debugging Sequentially: Warm-Cache Fork-on-Fail Trees Beat 8-Turn Agents on Accuracy, Cost, and Latency

**Paper:** [PDF (`paper/main.pdf`)](paper/main.pdf) · [LaTeX Source (`paper/main.tex`)](paper/main.tex) · [Summary (`paper/draft.md`)](paper/draft.md) · **Drop-in Code:** [`fork_on_fail.py`](fork_on_fail.py)

> **TL;DR:** Across **3 open coding/general models** (`Qwen2.5-Coder-14B`, `Meta-Llama-3.1-8B-Instruct`, `Qwen3-8B` non-thinking) and **379–381 verified real Python tasks** (`BigCodeBench-Hard`, `HumanEval+`, `CanItEdit`; **`N = 1,140`** task-model evaluations, strictly capped at `B = 8` LLM calls), replacing a standard 8-turn sequential debugging loop (`1×8`, greedy or sampled) with a **15-line 3-way Fork-on-Failure loop (`1 + 3 + 3 + 1 = 8`)** simultaneously:
> - **Increases pass@8:** **`+4.49 pp`** over greedy `1×8` (task-clustered `p = 0.000005`, 95% CI `[+2.64, +6.33] pp`), **`+3.52 pp`** over sampled `1×8` (`p = 0.000064`), and **`+5.98 pp`** over pure parallel `pass@8` (`p < 10⁻⁷`).
> - **Cuts total tokens in half:** **`-50.1%`** vs. sampled `1×8` (`3,322` vs. `6,663` tokens/task).
> - **Lowers API cost under *every* realistic caching regime:** **`-31.0%`** raw (`$3/$15`), **`-24.2%`** OpenAI 50% cache, **`-10.1%`** realistic Anthropic caching (`1.25×` cache write / `0.10×` cache read), and stays cheaper even with a **10,000-token static system/repo prefix** (`$66.27` vs. `$68.08/1k`, crossover at `~52k` tokens).
> - **Cuts wall-clock rounds by `1.73×` mean (`2.0×` max):** `2.23` vs. `3.86` mean rounds (`4` vs. `8` max).
> - **Requires zero judge model, zero PRM, and zero extra dependencies** — our `T5_Tournament_4_2` vs. `T5_Random_4_2` ablation (`p = 0.549`) shows heuristic error-class ranking adds no statistically significant gain over blind random pruning.

![Under realistic Anthropic prompt caching (1.25x write / 0.10x read), ONLY Fork-on-Fail strictly Pareto-dominates sequential 1x8 across all three models](figures/fig1_pareto_cached_cost.png)

---

## Why Naive Parallel Trees Lose Money — And Why Turn-1 Cache Warming Fixes Them

Most coding agents default to a single sequential loop (`1×8`): generate code, run tests, append the traceback, repeat up to 8 turns. On real benchmarks, sequential debugging hits a wall after Turn 3–4 (on `Qwen2.5-Coder-14B`, greedy `1×8` solved **`0` additional tasks** across Rounds 5, 6, 7, and 8 combined while burning quadratically growing context).

The obvious fix—running a fixed parallel tree (`2×4`, `4×2`, or `pass@8`)—beats sequential `1×8` on accuracy, **but has a fatal hidden cost bug under production prompt caching**:
- Launching `W` parallel branches on Round 1 simultaneously incurs **`W` cold `1.25×` cache writes** of the system/tool/repo prefix. With a 10k-token static prefix, `Tree 4×2` (`$182/1k`) and `Par 8×1` (`$335/1k`) cost **`2.7×–4.9×` more** than sequential `1×8` (`$68/1k`).
- **`Fork-on-Fail` (`1 + 3 + 3 + 1 = 8`) fixes both problems at once:**
  1. **Round 1 (1 call):** Try once. The ~40–60% of tasks that pass on Turn 1 exit immediately (zero wasted parallelism) **and warm the prompt cache with a single write**.
  2. **Round 2 (3 parallel calls, only if Round 1 fails):** Repair Branch 0 with its traceback + launch 2 fresh independent roots **into the already-warm prefix cache (`0.10×` reads)**.
  3. **Round 3 (3 parallel calls) & Round 4 (1 call on Branch 1):** Repair surviving branches in parallel until any branch passes the test suite or the `B = 8` budget is reached.

![Production prompt-caching economics across 0k to 60k static system/repo prefix tokens](figures/fig2_prefix_cache_economics.png)

---

## Full Reviewer-Audited Results (`N = 1,140` Real Task-Model Evaluations)

Benchmarks: `bigcode/bigcodebench-hard` (`N=122–123`), `evalplus/humanevalplus` (`N=160`), and `nuprl/CanItEdit` (`N=97–98` existing human codebases). Every task was canonical-verified before evaluation; output cap `max_tokens = 1536` (`0–8` truncations per arm out of 1,500–3,040 calls).

### Pooled Across All 3 Models (`N = 1,140` task-model evaluations)

| Topology | `pass@8` | Mean Calls | Mean Rounds | Mean Total Tokens | Raw `$3/$15` | **Anthropic Real (`1.25×` w / `0.10×` r)** | **OpenAI 50% (`$2.50/$10`)** | **Anthropic `+10k` Prefix** | vs. `Greedy 1×8` (McNemar) | vs. `Seq 1×8` (McNemar) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`T0_Seq_1x8_Greedy` (`T=0.0`)** | `62.46%` (712) | 3.84 | 3.84 | `6,585` | `$31.91` | `$21.79` | `$18.88` | `$67.82` | — | `+47/-58` (`p=0.329`) |
| **`T1_Seq_1x8` (`T=0.7`)** | `63.42%` (723) | 3.86 | 3.86 | `6,663` | `$32.25` | `$22.01` | `$19.08` | `$68.08` | `+58/-47` (`p=0.329`) | — |
| **`T2_Par_8x1` (`pass@8`)** | `60.96%` (695) | 8.00 | 1.00 | `4,075` | `$33.47` | `$35.20` | `$23.46` | `$335.20` | `+68/-85` (`p=0.196`) | `+63/-91` (`p=0.029`) |
| **`T3_Tree_4x2` (4×2, 2 rnds)** | `66.58%` (759) | 5.71 | 1.43 | `3,653` | `$26.89` | `$26.87` | `$18.45` | `$182.00` | `+80/-33` (`p=0.00001`) | `+71/-35` (`p=0.00061`) |
| **`T4_Tree_2x4` (2×4, 4 rnds)** | **`66.93%`** (763) | 4.37 | 2.19 | `4,275` | `$26.07` | `$22.82` | `$16.93` | `$104.94` | `+78/-27` (`p<10⁻⁶`) | `+58/-18` (`p=0.000004`) |
| **`T6_ForkOnFail_3way` (`1+3+3+1`)** | **`66.93%`** (763) | **4.00** | **2.23** | **`3,322` (-50.1%)** | **`$22.24` (-31%)** | **`$19.78` (-10.1%)** | **`$14.46` (-24.2%)** | **`$66.27` (-2.7%)** | **`+80/-29` (`p<10⁻⁶`)** | **`+70/-30` (`p=0.00008`)** |

*All costs are USD per 1,000 tasks computed turn-by-turn from exact per-task prompt lengths (`P₀ = T2.in_tokens / 8`) and observed per-task input/output tokens. See `benchmark/analyze_bet_b.py` to reproduce every number from `results/*.json`.*

### Per-Model Summary (`pass@8` and Realistic Anthropic Cached Cost `/ 1,000 tasks`)

| Model | `N` | `Greedy 1×8` | `Seq 1×8` (`T=0.7`) | `Par 8×1` | `Tree 4×2` | `Tree 2×4` | **`Fork-on-Fail`** | `Fork` vs. `Greedy 1×8` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Qwen/Qwen2.5-Coder-14B-Instruct`** | 380 | `69.2%` (`$20.49`) | `71.1%` (`$19.93`) | `67.9%` (`$38.55`) | `73.4%` (`$27.39`) | **`74.2%`** (`$21.65`) | **`73.9%` (`$18.25`)** | **`+4.7 pp` (`p=0.0021`)** |
| **`Meta-Llama-3.1-8B-Instruct`** | 381 | `54.1%` (`$25.64`) | `54.6%` (`$26.54`) | `55.6%` (`$34.36`) | **`59.8%`** (`$27.91`) | `59.1%` (`$25.93`) | **`59.3%` (`$23.14`)** | **`+5.2 pp` (`p=0.0066`)** |
| **`Qwen/Qwen3-8B`** *(non-thinking)* | 379 | `64.1%` (`$19.22`) | `64.6%` (`$19.54`) | `59.4%` (`$32.67`) | `66.5%` (`$25.32`) | **`67.5%`** (`$20.88`) | **`67.5%` (`$17.93`)** | **`+3.4 pp` (`p=0.0192`)** |

### Task-Clustered & Adversarial Sensitivity Checks

Because the same `379` unique tasks appear across all 3 models, naive pooled McNemar treats correlated task-model rows as independent. We verified every core claim under strict robustness checks:
- **Task-clustered inference (`N = 379` unique tasks, 10,000 bootstrap resamples):**
  - `T6_ForkOnFail` vs. `T0_Seq_1x8_Greedy`: **`+4.49 pp`** (`SE = 0.98 pp`, `z = 4.57`, **`p = 0.000005`**, 95% CI `[+2.64, +6.33] pp`)
  - `T6_ForkOnFail` vs. `T1_Seq_1x8`: **`+3.52 pp`** (`SE = 0.88 pp`, `z = 4.00`, **`p = 0.000064`**, 95% CI `[+1.85, +5.28] pp`)
  - `T6_ForkOnFail` vs. `T2_Par_8x1`: **`+5.98 pp`** (`SE = 1.09 pp`, `z = 5.48`, **`p < 10⁻⁷`**, 95% CI `[+3.87, +8.18] pp`)
- **`BothFail@1` sensitivity** (controls for minor Turn-1 CRN drift across resumed sessions on `14B`/`Qwen3-8B`; `N = 564` hard evals): `T6` vs. `T1` = **`+64 / -27`** (`p = 0.000132`).
- **Matched total tokens** (`T6@B=8` vs. `T1@B=5`, equal token spend): `14B`: `73.9%` vs. `70.8%` (`+3.2 pp`), `Llama-3.1-8B`: `59.3%` vs. `51.2%` (`+8.1 pp`), `Qwen3-8B`: `67.5%` vs. `63.9%` (`+3.7 pp`).
- **Prompt-truncation exclusion** (removing the 15/1,140 long `CanItEdit` runs where Turn-8 sequential context approached `max_in = 6592`): `T6` vs. `T1` = **`+68 / -30`** (`p = 0.000156`).

![Matched-token comparison and null heuristic-ranking ablation](figures/fig4_token_matched_and_null_ablation.png)

![Per-benchmark breakdown across CanItEdit, BigCodeBench-Hard, and HumanEval+](figures/fig3_benchmark_breakdown.png)

---

## Drop-In Usage (`fork_on_fail.py` — Zero Dependencies)

Copy `fork_on_fail.py` (or `pip install -e .`) and wrap any OpenAI, Anthropic, vLLM, or local LLM call:

```python
from fork_on_fail import fork_on_fail

def call_llm(messages: list[dict[str, str]], temperature: float, seed: int) -> str:
    # Plug in Anthropic, OpenAI, vLLM, Ollama, etc.
    ...

def run_tests(response_text: str) -> tuple[bool, str]:
    # Extract code, run pytest / unittest inside a sandbox or git worktree
    # Return (passed, short_traceback_if_failed)
    ...

res = fork_on_fail(
    messages=[
        {"role": "system", "content": "Output only the complete Python implementation in ```python ... ```."},
        {"role": "user", "content": task_prompt},
    ],
    generate_fn=call_llm,
    verify_fn=run_tests,
    budget=8,         # strict cap: 1 + 3 + 3 + 1 (max 4 rounds)
    fork_width=3,
    temperature=0.7,
)
print(res.passed, res.calls_used, res.rounds_used, res.winning_branch)
```

---

## Honest Limitations, Null Results & Trade-offs

We report negative and borderline findings with the same prominence as wins:

1. **No frontier API / multi-file SWE-bench validation yet:** All results are on 8B–14B open models (`Qwen3-8B` evaluated with `enable_thinking=False`) on single-file/single-module Python benchmarks with fast local test suites. Whether the exact `+3.5 to +4.5 pp` magnitude transfers to Claude Sonnet/Opus or GPT/o3 on multi-file repositories remains an empirical question—though the Turn-1 cache-warming economics apply identically.
2. **Per-benchmark variance & honest null spots:**
   - On `CanItEdit`, `T6_ForkOnFail` beat `T1_Seq_1x8` on `14B` (`78.4%` vs. `72.2%`, `p=0.070`) and `Llama-3.1-8B` (`63.3%` vs. `55.1%`, `p=0.022`), **but tied `0.0 pp` on `Qwen3-8B`** (`63.9%` vs. `63.9%`, `+4/-4`).
   - On `BigCodeBench-Hard`, `T6` edged `T1` on all 3 models (`+1.6`, `+2.4`, `+3.3 pp`), but the pooled per-benchmark difference (`41.0%` vs. `38.6%`, `p = 0.253`) is underpowered on its own; most of the pooled significance comes from `HumanEval+` (`+3.54 pp`, `p = 0.0009`) and `CanItEdit` (`+4.79 pp`, `p = 0.0094`).
3. **Informative null ablation (`T5_Tournament_4_2` vs. `T5_Random_4_2`):** Ranking branches after Round 1 by execution progress (`ASSERTION > RUNTIME > TIMEOUT > SYNTAX`) did **not** significantly outperform keeping 2 branches at random (`73.9% vs. 73.9%` on `14B`, `59.8% vs. 59.1%` on `Llama-3.1-8B`; pooled `+7/-4`, `p = 0.549`). The topology itself—not heuristic branch scoring—drives the gain.
4. **Static prefix crossover (`~52k` tokens) & sandbox overhead:** Because `T6` averages slightly more LLM calls per task than `T1` (`4.00` vs. `3.86`), its per-task cost advantage on Anthropic caching narrows as static system/repo prefix size grows, crossing over around `~52k–60k` tokens (though cost per *solved* task stays lower). In multi-file repos, running 3 parallel branches on Round-1 failures also requires isolated worktrees or ephemeral containers.

---

## Reproduce Everything Locally in 2 Seconds

```bash
# 1. Run zero-dependency library unit tests
python tests/test_fork_on_fail.py

# 2. Recompute all pooled, per-model, realistic-caching, and task-clustered statistics from raw JSONs
python benchmark/analyze_bet_b.py results/bet_b__qwen25_coder14b.json results/bet_b__llama31_8b.json results/bet_b__qwen3_8b.json

# 3. Regenerate all 4 publication figures (300 DPI)
python benchmark/plot_bet_b.py figures results/bet_b__qwen25_coder14b.json results/bet_b__llama31_8b.json results/bet_b__qwen3_8b.json
```

---

## License

MIT — ClearSpring (2026).
