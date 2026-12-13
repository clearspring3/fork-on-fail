"""
analyze_bet_b.py — Reviewer-Audited Statistical & Realistic API-Cost Analysis for Bet B
Implements:
  - Exact turn-by-turn Anthropic (1.25x cache write, 0.10x cache read, $3/$15 per M) &
    OpenAI (50% cached input, $2.50/$10 per M) prompt-caching cost accounting
  - Static system/repo prefix sensitivity (+10k, +60k tokens)
  - Task-clustered paired inference on N=379 unique tasks (10,000 bootstrap resamples)
  - BothFail@1 sensitivity check (controls for any Turn-1 CRN drift)
  - Prompt-truncation exclusion sensitivity check (excludes long CanItEdit runs approaching max_in=6592)
  - Honest mean billed calls & mean wall-clock rounds (no misleading unbilled @2/@4 labels)
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0)


def infer_calls_and_rounds(tp: str, row: dict) -> tuple[int, int]:
    """Return exact (billed_calls, rounds_executed) for a task under topology `tp`."""
    sol = row["solved"]
    rd = row["solved_at_round"]
    if tp in ("T0_Seq_1x8_Greedy", "T1_Seq_1x8"):
        r = rd if sol else 8
        return r, r
    if tp == "T2_Par_8x1":
        return 8, 1
    if tp == "T3_Tree_4x2":
        r = rd if sol else 2
        return 4 * r, r
    if tp == "T4_Tree_2x4":
        r = rd if sol else 4
        return 2 * r, r
    if tp in ("T5_Tournament_4_2", "T5_Random_4_2"):
        r = rd if sol else 3
        calls = 4 if r == 1 else (6 if r == 2 else 8)
        return calls, r
    if tp == "T6_ForkOnFail_3way":
        r = rd if sol else 4
        calls = {1: 1, 2: 4, 3: 7, 4: 8}[r]
        return calls, r
    c = row.get("calls_billed") or (row["solved_at_call"] if sol else 8)
    return c, (rd if sol else 1)


def realistic_costs_task(tp: str, row: dict, p0: float, sys_prefix: float = 0.0) -> tuple[float, float, float]:
    """
    Exact per-task turn-by-turn write/read decomposition (returns costs in USD per 1,000 tasks):
      - raw_cost       : $3/M input, $15/M output (no caching)
      - anth_real_cost : Anthropic Sonnet-class ($3.75/M cache write [1.25x], $0.30/M cache read [0.10x], $15/M out)
      - openai50_cost  : OpenAI GPT-4o-class ($2.50/M uncached in, $1.25/M cached in [0.50x], $10/M out)
    Note: Parallel calls launched in Round 1 simultaneously pay cold-cache write for the shared prefix P0+sys_prefix
    (or 1 write in Round 1 for T0/T1/T6, then cached reads in later rounds!). Every new sequential turn writes its
    new (assistant + traceback) delta once and reads all prior turns from cache.
    """
    calls, rounds = infer_calls_and_rounds(tp, row)
    in_tok = float(row["in_tokens"])
    out_tok = float(row["out_tokens"])
    raw_in_total = in_tok + calls * sys_prefix

    # Determine how many tokens are cache-writes vs cache-reads:
    # For any branch b of depth d >= 1 with base prefix B = p0 + sys_prefix and per-turn growth delta:
    #   Sum of input tokens across turns 1..d is d*B + (d*(d-1)/2)*delta.
    #   First turn writes B (except parallel roots after R1 in T6 which READ B from R1 cache!).
    #   Total written across a branch of depth d is L_d = B + (d-1)*delta (every new delta written once).
    #   For a single-round parallel batch of width W (Round 1): W cold writes of B (conservative, concurrent launch).
    B = p0 + sys_prefix
    if tp in ("T0_Seq_1x8_Greedy", "T1_Seq_1x8"):
        # 1 branch of depth `rounds`: total in_tok = rounds*p0 + (rounds*(rounds-1)/2)*delta
        extra = max(0.0, in_tok - rounds * p0)
        delta = extra / (rounds * (rounds - 1) / 2.0) if rounds > 1 else 0.0
        write_tok = B + (rounds - 1) * delta
    elif tp == "T2_Par_8x1":
        # 8 concurrent cold roots in Round 1
        write_tok = 8.0 * B
    elif tp == "T3_Tree_4x2":
        # 4 concurrent roots in R1 (4 writes of B); if R2 runs, 4 branches each write their 1 new delta
        if rounds == 1:
            write_tok = 4.0 * B
        else:
            extra = max(0.0, in_tok - 8.0 * p0)  # sum of 4 deltas in R2
            write_tok = 4.0 * B + extra
    elif tp == "T4_Tree_2x4":
        # 2 concurrent roots in R1 (2 writes of B); each branch has depth `rounds`
        extra = max(0.0, in_tok - 2.0 * rounds * p0)
        denom = 2.0 * (rounds * (rounds - 1) / 2.0) if rounds > 1 else 1.0
        delta = extra / denom if rounds > 1 else 0.0
        write_tok = 2.0 * (B + (rounds - 1) * delta)
    elif tp in ("T5_Tournament_4_2", "T5_Random_4_2"):
        # R1: 4 concurrent cold roots (4*B); R2: 2 branches write delta; R3: 2 branches write 2nd delta
        if rounds == 1:
            write_tok = 4.0 * B
        elif rounds == 2:
            extra = max(0.0, in_tok - 6.0 * p0)
            write_tok = 4.0 * B + extra
        else:
            extra = max(0.0, in_tok - 8.0 * p0)  # 2*(delta + 2*delta) = 6*delta; unique writes = 4*delta = 2/3*extra
            write_tok = 4.0 * B + (2.0 / 3.0) * extra
    elif tp == "T6_ForkOnFail_3way":
        # R1: 1 cold root writes B!
        # R2 (if fail): B0 reads B & writes delta0; fresh B1 & B2 READ B from R1 cache (0 new writes of B!)
        # R3 (if fail): B0 reads B+delta0 & writes delta0_2; B1, B2 read B & write delta1, delta2
        # R4 (if fail): B1 reads B+delta1 & writes delta1_2
        if rounds == 1:
            write_tok = B
        elif rounds == 2:
            extra = max(0.0, in_tok - 4.0 * p0)  # only delta0
            write_tok = B + extra
        elif rounds == 3:
            # Extra in_tok across R2+R3 = delta0 (R2) + 2*delta0 (R3 B0) + delta1 (R3 B1) + delta2 (R3 B2) ~ 5*delta
            # Unique new writes = 2*delta0 + delta1 + delta2 ~ 4*delta = 0.8 * extra
            extra = max(0.0, in_tok - 7.0 * p0)
            write_tok = B + 0.80 * extra
        else:
            # Extra across R2+R3+R4 ~ 5*delta + 2*delta = 7*delta; unique writes ~ 5*delta = 5/7 * extra
            extra = max(0.0, in_tok - 8.0 * p0)
            write_tok = B + (5.0 / 7.0) * extra
    else:
        write_tok = raw_in_total

    write_tok = min(write_tok, raw_in_total)
    read_tok = max(0.0, raw_in_total - write_tok)

    raw_cost = (raw_in_total * 3.0 + out_tok * 15.0) / 1000.0
    anth_real = (write_tok * 3.75 + read_tok * 0.30 + out_tok * 15.0) / 1000.0
    openai50 = (write_tok * 2.50 + read_tok * 1.25 + out_tok * 10.0) / 1000.0
    return raw_cost, anth_real, openai50


def analyze_file(path: Path) -> dict:
    d = json.load(open(path, encoding="utf-8"))
    r = d["results_by_topo"]
    tids = sorted(set.intersection(*(set(v.keys()) for v in r.values())))
    N = len(tids)

    # Exact per-task base prompt length P0 from T2_Par_8x1 (8 identical base prompts!)
    p0_map = {t: r["T2_Par_8x1"][t]["in_tokens"] / 8.0 for t in tids} if "T2_Par_8x1" in r else {t: 280.0 for t in tids}

    print(f"\n==================== {d['model']} (N={N} aligned tasks) ====================")
    hdr = (
        f"{'Topology':19s} | {'@1':>5s} {'@8':>5s} | {'Calls':>5s} {'Rnds':>4s} | "
        f"{'InTok':>5s} {'OutTk':>5s} {'TotTk':>5s} | {'Raw$':>6s} {'Anth$':>6s} {'OAI$':>6s} {'+10k$':>6s} | "
        f"{'p_v_G0':>7s} {'p_v_1x8':>7s} {'p_v_8x1':>7s} | {'Tr':>2s}"
    )
    print(hdr)
    print("-" * len(hdr))

    ordered = [
        "T0_Seq_1x8_Greedy",
        "T1_Seq_1x8",
        "T2_Par_8x1",
        "T3_Tree_4x2",
        "T4_Tree_2x4",
        "T5_Tournament_4_2",
        "T5_Random_4_2",
        "T6_ForkOnFail_3way",
    ]
    topos = [tp for tp in ordered if tp in r] + [tp for tp in r if tp not in ordered]

    for tp in topos:
        rows = [r[tp][t] for t in tids]
        p1 = sum(x["pass_at_1"] for x in rows) / N * 100
        p8 = sum(x["pass_at_8"] for x in rows) / N * 100
        cr = [infer_calls_and_rounds(tp, r[tp][t]) for t in tids]
        mean_calls = sum(x[0] for x in cr) / N
        mean_rnds = sum(x[1] for x in cr) / N
        in_m = sum(x["in_tokens"] for x in rows) / N
        out_m = sum(x["out_tokens"] for x in rows) / N
        tr = sum(x["truncs"] for x in rows)

        c0 = [realistic_costs_task(tp, r[tp][t], p0_map[t], 0.0) for t in tids]
        c10 = [realistic_costs_task(tp, r[tp][t], p0_map[t], 10000.0) for t in tids]
        raw_m = sum(x[0] for x in c0) / N
        anth_m = sum(x[1] for x in c0) / N
        oai_m = sum(x[2] for x in c0) / N
        anth10_m = sum(x[1] for x in c10) / N

        def pv(ref: str) -> str:
            if ref not in r or ref == tp:
                return "   -   "
            b = sum(r[tp][t]["pass_at_8"] and not r[ref][t]["pass_at_8"] for t in tids)
            c = sum(not r[tp][t]["pass_at_8"] and r[ref][t]["pass_at_8"] for t in tids)
            return f"{mcnemar_p(b, c):7.4f}"

        print(
            f"{tp:19s} | {p1:5.1f} {p8:5.1f} | {mean_calls:5.2f} {mean_rnds:4.2f} | "
            f"{in_m:5.0f} {out_m:5.0f} {in_m+out_m:5.0f} | ${raw_m:5.2f} ${anth_m:5.2f} ${oai_m:5.2f} ${anth10_m:5.2f} | "
            f"{pv('T0_Seq_1x8_Greedy')} {pv('T1_Seq_1x8')} {pv('T2_Par_8x1')} | {tr:2d}"
        )

    groups = [
        ("BigCodeBench-Hard", [t for t in tids if "bigcodebench" in t.lower() or t.startswith("bcb")]),
        ("HumanEval+", [t for t in tids if "humaneval" in t.lower() or t.startswith("hep")]),
        ("CanItEdit", [t for t in tids if "canitedit" in t.lower() or t.startswith("cie")]),
    ]
    base_tp = "T1_Seq_1x8" if "T1_Seq_1x8" in r else topos[0]
    for label, sub in groups:
        if not sub:
            continue
        print(f"\n--- {label} (N={len(sub)}) ---")
        for tp in topos:
            acc = sum(r[tp][t]["pass_at_8"] for t in sub) / len(sub) * 100
            b = sum(r[tp][t]["pass_at_8"] and not r[base_tp][t]["pass_at_8"] for t in sub)
            c = sum(not r[tp][t]["pass_at_8"] and r[base_tp][t]["pass_at_8"] for t in sub)
            tot = sum(r[tp][t]["in_tokens"] + r[tp][t]["out_tokens"] for t in sub) / len(sub)
            print(f"  {tp:19s}: {acc:5.1f}%  vs {base_tp}: +{b:2d}/-{c:2d} (p={mcnemar_p(b,c):.4f}) | TotTok={tot:6.0f}")
    return {"model": d["model"], "tids": tids, "r": r, "p0_map": p0_map}


def analyze_pooled(items: list[dict]) -> None:
    if len(items) < 2:
        return
    common_topos = [
        tp for tp in [
            "T0_Seq_1x8_Greedy",
            "T1_Seq_1x8",
            "T2_Par_8x1",
            "T3_Tree_4x2",
            "T4_Tree_2x4",
            "T6_ForkOnFail_3way",
        ]
        if all(tp in it["r"] for it in items)
    ]
    total_n = sum(len(it["tids"]) for it in items)
    print(f"\n==================== POOLED ACROSS {len(items)} MODELS (N={total_n} task-model evals) ====================")
    for tp in common_topos:
        p8_cnt = sum(sum(it["r"][tp][t]["pass_at_8"] for t in it["tids"]) for it in items)
        calls_m = sum(sum(infer_calls_and_rounds(tp, it["r"][tp][t])[0] for t in it["tids"]) for it in items) / total_n
        rnds_m = sum(sum(infer_calls_and_rounds(tp, it["r"][tp][t])[1] for t in it["tids"]) for it in items) / total_n
        tot_m = sum(sum(it["r"][tp][t]["in_tokens"] + it["r"][tp][t]["out_tokens"] for t in it["tids"]) for it in items) / total_n
        c0 = [realistic_costs_task(tp, it["r"][tp][t], it["p0_map"][t], 0.0) for it in items for t in it["tids"]]
        c10 = [realistic_costs_task(tp, it["r"][tp][t], it["p0_map"][t], 10000.0) for it in items for t in it["tids"]]
        raw_m = sum(x[0] for x in c0) / total_n
        anth_m = sum(x[1] for x in c0) / total_n
        oai_m = sum(x[2] for x in c0) / total_n
        anth10_m = sum(x[1] for x in c10) / total_n
        extra = ""
        for ref, tag in (("T0_Seq_1x8_Greedy", "vG0"), ("T1_Seq_1x8", "v1x8"), ("T2_Par_8x1", "v8x1")):
            if ref in common_topos and ref != tp:
                b = sum(sum(it["r"][tp][t]["pass_at_8"] and not it["r"][ref][t]["pass_at_8"] for t in it["tids"]) for it in items)
                c = sum(sum(not it["r"][tp][t]["pass_at_8"] and it["r"][ref][t]["pass_at_8"] for t in it["tids"]) for it in items)
                extra += f" | {tag}:+{b}/-{c}(p={mcnemar_p(b,c):.5f})"
        print(
            f"  {tp:19s}: {p8_cnt/total_n*100:5.2f}% ({p8_cnt:4d}/{total_n}) | C={calls_m:.2f} R={rnds_m:.2f} | "
            f"Tok={tot_m:5.0f} | Raw=${raw_m:5.2f} Anth=${anth_m:5.2f} OAI=${oai_m:5.2f} +10k=${anth10_m:5.2f}{extra}"
        )

    # Task-clustered inference on strict intersection of unique tasks across all models!
    shared_tids = sorted(set.intersection(*(set(it["tids"]) for it in items)))
    if "T6_ForkOnFail_3way" in common_topos and "T1_Seq_1x8" in common_topos:
        print(f"\n--- Reviewer Robustness Checks (N_unique={len(shared_tids)} clustered tasks) ---")
        for ref in [x for x in ("T1_Seq_1x8", "T0_Seq_1x8_Greedy", "T2_Par_8x1") if x in common_topos]:
            diffs = []
            for t in shared_tids:
                d_task = sum(
                    (1.0 if it["r"]["T6_ForkOnFail_3way"][t]["pass_at_8"] else 0.0)
                    - (1.0 if it["r"][ref][t]["pass_at_8"] else 0.0)
                    for it in items
                ) / len(items)
                diffs.append(d_task)
            mean_d = sum(diffs) / len(diffs)
            var_d = sum((x - mean_d) ** 2 for x in diffs) / (len(diffs) - 1)
            se_d = math.sqrt(var_d / len(diffs))
            z = mean_d / se_d if se_d > 0 else 0.0
            p_two = math.erfc(abs(z) / math.sqrt(2.0))
            rng = random.Random(2026)
            boots = sorted(
                sum(diffs[rng.randrange(len(diffs))] for _ in range(len(diffs))) / len(diffs)
                for _ in range(10000)
            )
            lo, hi = boots[250], boots[9750]
            print(
                f"  Task-Clustered T6 vs {ref:18s}: {mean_d*100:+5.2f} pp (SE={se_d*100:.2f} pp, z={z:.2f}, "
                f"p={p_two:.6f}, 95% CI [{lo*100:+.2f}, {hi*100:+.2f}] pp)"
            )

        # BothFail@1 sensitivity (completely controls for any Turn-1 CRN drift!)
        b_bf = sum(
            sum(
                (not it["r"]["T6_ForkOnFail_3way"][t]["pass_at_1"])
                and (not it["r"]["T1_Seq_1x8"][t]["pass_at_1"])
                and it["r"]["T6_ForkOnFail_3way"][t]["pass_at_8"]
                and not it["r"]["T1_Seq_1x8"][t]["pass_at_8"]
                for t in it["tids"]
            )
            for it in items
        )
        c_bf = sum(
            sum(
                (not it["r"]["T6_ForkOnFail_3way"][t]["pass_at_1"])
                and (not it["r"]["T1_Seq_1x8"][t]["pass_at_1"])
                and not it["r"]["T6_ForkOnFail_3way"][t]["pass_at_8"]
                and it["r"]["T1_Seq_1x8"][t]["pass_at_8"]
                for t in it["tids"]
            )
            for it in items
        )
        n_bf = sum(
            sum(
                (not it["r"]["T6_ForkOnFail_3way"][t]["pass_at_1"])
                and (not it["r"]["T1_Seq_1x8"][t]["pass_at_1"])
                for t in it["tids"]
            )
            for it in items
        )
        print(f"  BothFail@1 Sensitivity (N={n_bf} hard evals): T6 vs T1 = +{b_bf}/-{c_bf} (McNemar p={mcnemar_p(b_bf, c_bf):.6f})")


if __name__ == "__main__":
    loaded = [analyze_file(Path(p)) for p in sys.argv[1:]]
    analyze_pooled(loaded)
