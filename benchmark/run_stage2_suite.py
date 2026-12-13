"""
Stage-2 Hardened Dual-Track & Full-Control Suite (`run_stage2_suite.py`):
  "The One-Retry Rule for Coding Agents: Breaking Multi-Turn Debugging Loops
   Across Greenfield Code and Existing Human Codebases"

Hardened against every confounder identified in independent adversarial audit:
  1. Zero-truncation budget (`max_new_tokens=1536`, strict code-only system prompt,
     unclosed-fence extraction, explicit per-turn `truncated` audit flag)
  2. Clean BigCodeBench prompt (`instruct_prompt` directly, no prompt duplication)
     and Python 3.13 caret-spam stripping
  3. Dual real-world tracks:
       - Track A (`greenfield`): `BigCodeBench-Hard` + `HumanEval+`
       - Track B (`existing_codebase`): `nuprl/CanItEdit` (real human-written Python modules
         where `[Original User Code]` always remains intact!)
  4. Exact zero-noise shared-Turn-2 counterfactual branching across ALL 6 arms
     (identical `batch_size`, identical Turn-1 & Turn-2 state, Turns 3..5 live):
       - `A1_MultiTurn_Raw`        : Standard growing chat history (`T=0.6`)
       - `H0_OneRetry_Clear`       : Blind `/clear` restart after T2 (`T=0.6`, pass@k control)
       - `H4_OneRetry_PivotPrompt` : Full raw history visible + explicit pivot prompt (`T=0.9`)
       - `H1_OneRetry_ErrorOnly`   : Prefix-cached `[Original Prompt] + [Verified Errors ONLY]` (`T=0.6`)
       - `H2_OneRetry_Compact`     : `/compact` debugging state summary after T2 (`T=0.6`)
       - `H3_OneRetry_KVMask`      : Exact A1 KV cache (0 recompute!), decode-time surgical KV mask (`T=0.6`)
"""

from __future__ import annotations

import argparse
import copy
import difflib
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from kv_surgery import batch_generate_with_kv_surgery  # noqa: E402
from sandbox_exec import (  # noqa: E402
    ExecResult,
    extract_python_code,
    run_bigcodebench_task,
    run_canitedit_task,
    run_humanevalplus_task,
)

SYS_PROMPT = (
    "You are an expert Python software engineer. "
    "Output ONLY a single ```python ... ``` code block containing the complete, self-contained solution "
    "with all required imports and exact class/function signatures. "
    "Do NOT write any explanation or prose before or after the code block."
)


@dataclass
class CodingTask:
    task_id: str
    benchmark: str  # "bigcodebench_hard" | "humanevalplus" | "canitedit"
    track: str      # "greenfield" | "existing_codebase"
    prompt_user: str
    code_prompt: str
    entry_point: str | None
    test_code: str


def load_all_tracks(
    max_bcb: int = 148,
    max_hep: int = 164,
    max_cie: int = 105,
    max_cie_chars: int = 3800,
    verify_canonical: bool = True,
) -> tuple[list[CodingTask], dict[str, int]]:
    tasks: list[CodingTask] = []
    stats = {
        "bcb_total": 0, "bcb_valid": 0,
        "hep_total": 0, "hep_valid": 0,
        "cie_total": 0, "cie_valid": 0,
    }

    # 1. BigCodeBench-Hard (clean `instruct_prompt`, zero duplication!)
    ds_bcb = list(load_dataset("bigcode/bigcodebench-hard", split="v0.1.4"))[:max_bcb]
    stats["bcb_total"] = len(ds_bcb)

    def _chk_bcb(row):
        canon = row["code_prompt"] + row["canonical_solution"]
        ok = run_bigcodebench_task(canon, row["test"], timeout_s=8.0).passed if verify_canonical else True
        return row, ok

    with ThreadPoolExecutor(max_workers=4) as ex:
        for row, ok in ex.map(_chk_bcb, ds_bcb):
            if not ok:
                continue
            stats["bcb_valid"] += 1
            tasks.append(CodingTask(
                task_id=row["task_id"],
                benchmark="bigcodebench_hard",
                track="greenfield",
                prompt_user=row["instruct_prompt"].strip(),
                code_prompt=row["code_prompt"],
                entry_point=row["entry_point"],
                test_code=row["test"],
            ))

    # 2. HumanEval+
    ds_hep = list(load_dataset("evalplus/humanevalplus", split="test"))[:max_hep]
    stats["hep_total"] = len(ds_hep)

    def _chk_hep(row):
        canon = row["prompt"] + row["canonical_solution"]
        ok = run_humanevalplus_task(canon, row["test"], row["entry_point"], timeout_s=6.0).passed if verify_canonical else True
        return row, ok

    with ThreadPoolExecutor(max_workers=4) as ex:
        for row, ok in ex.map(_chk_hep, ds_hep):
            if not ok:
                continue
            stats["hep_valid"] += 1
            pr = row["prompt"]
            tasks.append(CodingTask(
                task_id=row["task_id"],
                benchmark="humanevalplus",
                track="greenfield",
                prompt_user=f"Implement the following Python function so it passes all edge cases:\n```python\n{pr.rstrip()}\n```",
                code_prompt=pr,
                entry_point=row["entry_point"],
                test_code=row["test"],
            ))

    # 3. CanItEdit (existing human-written Python modules; exclude extreme >3.8k-char outliers that risk truncation)
    ds_cie = list(load_dataset("nuprl/CanItEdit", split="test"))[:max_cie]
    stats["cie_total"] = len(ds_cie)

    def _chk_cie(row):
        if len(row["after"]) > max_cie_chars:
            return row, False
        if not verify_canonical:
            return row, True
        ok_after = run_canitedit_task(row["after"], row["tests"], timeout_s=8.0).passed
        if not ok_after:
            return row, False
        fail_before = not run_canitedit_task(row["before"], row["tests"], timeout_s=8.0).passed
        return row, fail_before

    with ThreadPoolExecutor(max_workers=4) as ex:
        for row, ok in ex.map(_chk_cie, ds_cie):
            if not ok:
                continue
            stats["cie_valid"] += 1
            instr = (row.get("instruction_descriptive") or row.get("instruction_lazy") or "").strip()
            before_code = row["before"].rstrip()
            user_msg = (
                "Modify the existing Python module below to fulfill the requested change.\n"
                f"Existing code:\n```python\n{before_code}\n```\n\n"
                f"Requested change / bug fix:\n{instr}\n\n"
                "Return the COMPLETE updated Python module inside a single ```python ... ``` code block with no prose."
            )
            tasks.append(CodingTask(
                task_id=f"CanItEdit/{row['id']}_{row['name']}",
                benchmark="canitedit",
                track="existing_codebase",
                prompt_user=user_msg,
                code_prompt="",
                entry_point=None,
                test_code=row["tests"],
            ))

    return tasks, stats


def eval_task_code(task: CodingTask, raw_response: str) -> tuple[str, ExecResult]:
    code = extract_python_code(raw_response, entry_point=task.entry_point, code_prompt=task.code_prompt or None)
    if task.benchmark == "bigcodebench_hard":
        res = run_bigcodebench_task(code, task.test_code, timeout_s=8.0)
    elif task.benchmark == "humanevalplus":
        res = run_humanevalplus_task(code, task.test_code, task.entry_point or "", timeout_s=6.0)
    else:
        res = run_canitedit_task(code, task.test_code, timeout_s=8.0)
    return code, res


def eval_batch_parallel(tasks: list[CodingTask], responses: list[str], workers: int = 4) -> list[tuple[str, ExecResult]]:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda tr: eval_task_code(tr[0], tr[1]), zip(tasks, responses)))


def render_ids(tokenizer, messages: list[dict[str, str]], enable_thinking: bool = False) -> list[int]:
    try:
        txt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        txt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(txt, add_special_tokens=False)["input_ids"]


def render_ids_and_assistant_spans(
    tokenizer, messages: list[dict[str, str]], enable_thinking: bool = False
) -> tuple[list[int], list[int]]:
    full_ids = render_ids(tokenizer, messages, enable_thinking=enable_thinking)
    blocked: list[int] = []
    prev_len = 0
    for i in range(len(messages)):
        try:
            prefix_str = tokenizer.apply_chat_template(
                messages[: i + 1], tokenize=False, add_generation_prompt=False, enable_thinking=enable_thinking
            )
        except TypeError:
            prefix_str = tokenizer.apply_chat_template(messages[: i + 1], tokenize=False, add_generation_prompt=False)
        cur_len = len(tokenizer(prefix_str, add_special_tokens=False)["input_ids"])
        if messages[i]["role"] == "assistant":
            blocked.extend(range(prev_len, min(cur_len, len(full_ids))))
        prev_len = cur_len
    return full_ids, blocked


def code_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return float(difflib.SequenceMatcher(None, a.strip(), b.strip()).ratio())


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0)


def init_states(failed_cohort: list[tuple[CodingTask, str, str, ExecResult]]) -> list[dict[str, Any]]:
    states: list[dict[str, Any]] = []
    for task, t1_raw, t1_code, t1_res in failed_cohort:
        base_msgs = [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": task.prompt_user},
        ]
        hist = list(base_msgs) + [
            {"role": "assistant", "content": t1_raw},
            {
                "role": "user",
                "content": (
                    f"Your implementation failed the test suite ({t1_res.error_class}):\n"
                    f"```\n{t1_res.traceback_short}\n```\n"
                    "Fix the bug and output ONLY the complete corrected Python implementation inside a single ```python ... ``` block."
                ),
            },
        ]
        states.append({
            "task": task,
            "base_msgs": base_msgs,
            "history": hist,
            "error_log": [f"Attempt 1 failed ({t1_res.error_class}):\n{t1_res.traceback_short}"],
            "t1_code": t1_code,
            "last_raw": t1_raw,
            "last_code": t1_code,
            "last_res": t1_res,
            "passed": False,
            "passed_at_turn": None,
            "turns": [],
            "total_gen_tokens": 0,
        })
    return states


def run_one_turn_step(
    policy: str,
    turn_num: int,
    states: list[dict[str, Any]],
    model,
    tokenizer,
    temperature: float,
    max_new_tokens: int,
    batch_size: int,
    max_token_budget: int,
    seed: int,
    label: str,
    t0: float,
) -> None:
    active = [s for s in states if not s["passed"]]
    if not active:
        return

    if policy == "raw":
        id_list = [render_ids(tokenizer, s["history"]) for s in active]
        resps, gtoks = batch_generate_with_kv_surgery(
            model, tokenizer, id_list, mode="none",
            max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
            batch_size=batch_size, max_token_budget=max_token_budget,
        )

    elif policy == "pivot_prompt":
        # Strongest prompt-level anti-anchoring control: full raw history stays visible,
        # replace the last user nudge with an explicit discard-and-pivot directive at T=0.9!
        id_list = []
        for s in active:
            h_piv = copy.deepcopy(s["history"])
            h_piv[-1]["content"] = (
                f"Your previous attempt still failed ({s['last_res'].error_class}):\n"
                f"```\n{s['last_res'].traceback_short}\n```\n"
                "STOP making small tweaks to your earlier broken code. Discard your previous strategy completely, "
                "re-read the original specification carefully, and write a fundamentally different, clean Python implementation "
                "inside a single ```python ... ``` block with no prose."
            )
            id_list.append(render_ids(tokenizer, h_piv))
        resps, gtoks = batch_generate_with_kv_surgery(
            model, tokenizer, id_list, mode="none",
            max_new_tokens=max_new_tokens, temperature=0.9, seed=seed,
            batch_size=batch_size, max_token_budget=max_token_budget,
        )

    elif policy == "compact":
        comp_ids = []
        for s in active:
            cm = [
                {"role": "system", "content": "You summarize debugging state concisely for a software engineer."},
                {
                    "role": "user",
                    "content": (
                        f"Task: `{s['task'].task_id}`.\n"
                        f"Latest failed code:\n```python\n{s['last_code'][:2000]}\n```\n"
                        f"Test failure ({s['last_res'].error_class}):\n{s['last_res'].traceback_short}\n\n"
                        "Write a concise 4-bullet debugging summary (approach tried, exact failure cause, key constraints). Do NOT write full code."
                    ),
                },
            ]
            comp_ids.append(render_ids(tokenizer, cm))
        summaries, sum_toks = batch_generate_with_kv_surgery(
            model, tokenizer, comp_ids, mode="none",
            max_new_tokens=180, temperature=0.0, seed=seed,
            batch_size=batch_size, max_token_budget=max_token_budget,
        )
        retry_ids = []
        for s, sm, st in zip(active, summaries, sum_toks):
            s["total_gen_tokens"] += st
            rm = list(s["base_msgs"]) + [
                {
                    "role": "user",
                    "content": (
                        f"Compacted debugging state from prior failed attempt(s):\n{sm.strip()}\n\n"
                        "Output ONLY the complete corrected Python implementation inside a single ```python ... ``` block."
                    ),
                }
            ]
            retry_ids.append(render_ids(tokenizer, rm))
        resps, gtoks = batch_generate_with_kv_surgery(
            model, tokenizer, retry_ids, mode="none",
            max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
            batch_size=batch_size, max_token_budget=max_token_budget,
        )

    elif policy == "clear":
        id_list = [render_ids(tokenizer, s["base_msgs"]) for s in active]
        resps, gtoks = batch_generate_with_kv_surgery(
            model, tokenizer, id_list, mode="none",
            max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
            batch_size=batch_size, max_token_budget=max_token_budget,
        )

    elif policy == "error_only":
        id_list = []
        for s in active:
            errs = "\n\n".join(s["error_log"][-2:])
            noun = "edit draft(s)" if s["task"].track == "existing_codebase" else "draft implementation(s)"
            rm = list(s["base_msgs"]) + [
                {
                    "role": "user",
                    "content": (
                        f"Note: Earlier {noun} failed the test suite with:\n"
                        f"```\n{errs}\n```\n"
                        "Write a fresh, clean Python implementation from the original prompt above that avoids these failures. "
                        "Output ONLY a single ```python ... ``` code block with no prose."
                    ),
                }
            ]
            id_list.append(render_ids(tokenizer, rm))
        resps, gtoks = batch_generate_with_kv_surgery(
            model, tokenizer, id_list, mode="none",
            max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
            batch_size=batch_size, max_token_budget=max_token_budget,
        )

    elif policy == "kv_mask_all":
        id_list, blk_list = [], []
        for s in active:
            ids_s, blk_s = render_ids_and_assistant_spans(tokenizer, s["history"])
            id_list.append(ids_s)
            blk_list.append(blk_s)
        resps, gtoks = batch_generate_with_kv_surgery(
            model, tokenizer, id_list, blocked_list=blk_list, mode="all_layers",
            max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
            batch_size=batch_size, max_token_budget=max_token_budget,
        )
    else:
        raise ValueError(policy)

    evals = eval_batch_parallel([s["task"] for s in active], resps, workers=4)
    n_new, n_trunc = 0, 0
    for s, resp, gt, (code, res) in zip(active, resps, gtoks, evals):
        is_trunc = gt >= (max_new_tokens - 2)
        n_trunc += int(is_trunc)
        s["total_gen_tokens"] += gt
        sim_prev = code_similarity(s["last_code"], code)
        sim_t1 = code_similarity(s["t1_code"], code)
        s["turns"].append({
            "turn": turn_num,
            "policy": policy,
            "passed": res.passed,
            "truncated": is_trunc,
            "error_class": res.error_class,
            "sim_to_prev": round(sim_prev, 4),
            "sim_to_t1": round(sim_t1, 4),
            "gen_tokens": gt,
            "traceback_short": res.traceback_short[:320],
        })
        s["last_raw"] = resp
        s["last_code"] = code
        s["last_res"] = res
        if res.passed:
            s["passed"] = True
            s["passed_at_turn"] = turn_num
            n_new += 1
        else:
            s["history"].append({"role": "assistant", "content": resp})
            s["history"].append({
                "role": "user",
                "content": (
                    f"That attempt still failed ({res.error_class}):\n"
                    f"```\n{res.traceback_short}\n```\n"
                    "Output ONLY the complete corrected Python implementation inside a single ```python ... ``` block."
                ),
            })
            s["error_log"].append(f"Attempt {turn_num} failed ({res.error_class}):\n{res.traceback_short}")

    N = len(states)
    cum = sum(1 for s in states if s["passed"])
    print(
        f"    [{label:24s}] Turn {turn_num} ({policy:12s}): +{n_new:2d} -> {cum:3d}/{N} ({cum/N*100:5.1f}%) | trunc={n_trunc}/{len(active)} [{time.perf_counter()-t0:.0f}s]",
        flush=True,
    )


def export_states(states: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = {}
    for s in states:
        any_trunc = any(t["truncated"] for t in s["turns"])
        out[s["task"].task_id] = {
            "passed": s["passed"],
            "passed_at_turn": s["passed_at_turn"],
            "pass_t2": bool(s["turns"] and s["turns"][0]["passed"]),
            "any_truncated": any_trunc,
            "t2_sim_to_t1": s["turns"][0]["sim_to_t1"] if s["turns"] else None,
            "t3_sim_to_prev": s["turns"][1]["sim_to_prev"] if len(s["turns"]) > 1 else None,
            "total_gen_tokens": s["total_gen_tokens"],
            "turns": s["turns"],
        }
    return out


def summarize(records: list[dict[str, Any]], arms: list[str]) -> dict[str, Any]:
    n = len(records)
    avail = [a for a in arms if all(a in r["arms"] for r in records)]
    out: dict[str, Any] = {"n_failed_t1": n, "arms": {}, "by_track": {}, "by_benchmark": {}, "by_error_class": {}}

    stuck = [r for r in records if "A1_MultiTurn_Raw" in r["arms"] and not r["arms"]["A1_MultiTurn_Raw"]["pass_t2"]]
    out["n_stuck_after_t2"] = len(stuck)

    for arm in avail:
        rec = [r["arms"][arm] for r in records]
        n_pass = sum(1 for x in rec if x["passed"])
        n_t2 = sum(1 for x in rec if x["pass_t2"])
        n_trunc = sum(1 for x in rec if x["any_truncated"])
        b = sum(1 for r in records if r["arms"][arm]["passed"] and not r["arms"]["A1_MultiTurn_Raw"]["passed"]) if "A1_MultiTurn_Raw" in avail else 0
        c = sum(1 for r in records if not r["arms"][arm]["passed"] and r["arms"]["A1_MultiTurn_Raw"]["passed"]) if "A1_MultiTurn_Raw" in avail else 0
        # Exact paired comparisons on the Turn-2 stuck subset vs A1 AND vs H0_OneRetry_Clear!
        stuck_fixed = sum(1 for r in stuck if r["arms"][arm]["passed"]) if stuck else 0
        sb = sum(1 for r in stuck if r["arms"][arm]["passed"] and not r["arms"]["A1_MultiTurn_Raw"]["passed"]) if (stuck and "A1_MultiTurn_Raw" in avail) else 0
        sc = sum(1 for r in stuck if not r["arms"][arm]["passed"] and r["arms"]["A1_MultiTurn_Raw"]["passed"]) if (stuck and "A1_MultiTurn_Raw" in avail) else 0
        hb = sum(1 for r in stuck if r["arms"][arm]["passed"] and not r["arms"]["H0_OneRetry_Clear"]["passed"]) if (stuck and "H0_OneRetry_Clear" in avail) else 0
        hc = sum(1 for r in stuck if not r["arms"][arm]["passed"] and r["arms"]["H0_OneRetry_Clear"]["passed"]) if (stuck and "H0_OneRetry_Clear" in avail) else 0
        t3_sims = [x["t3_sim_to_prev"] for x in rec if x["t3_sim_to_prev"] is not None]
        out["arms"][arm] = {
            "pass_final": n_pass / n,
            "pass_t2": n_t2 / n,
            "n_pass": n_pass,
            "trunc_rate": n_trunc / n,
            "vs_A1_wins": b,
            "vs_A1_losses": c,
            "mcnemar_p_vs_A1": mcnemar_exact_p(b, c),
            "stuck_t35_rate": (stuck_fixed / len(stuck)) if stuck else 0.0,
            "stuck_t35_n": stuck_fixed,
            "stuck_vs_A1": f"+{sb}/-{sc} (p={mcnemar_exact_p(sb, sc):.5f})",
            "stuck_vs_H0": f"+{hb}/-{hc} (p={mcnemar_exact_p(hb, hc):.5f})",
            "mean_t3_sim_to_prev": sum(t3_sims) / max(1, len(t3_sims)),
            "mean_gen_tokens": sum(x["total_gen_tokens"] for x in rec) / n,
        }

    for field, bucket in (("track", "by_track"), ("benchmark", "by_benchmark"), ("t1_error_class", "by_error_class")):
        for v in sorted(set(r[field] for r in records)):
            sub = [r for r in records if r[field] == v]
            out[bucket][v] = {
                "n": len(sub),
                **{arm: round(sum(1 for r in sub if r["arms"][arm]["passed"]) / len(sub), 4) for arm in avail},
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-bcb", type=int, default=148)
    ap.add_argument("--max-hep", type=int, default=164)
    ap.add_argument("--max-cie", type=int, default=105)
    ap.add_argument("--recovery-turns", type=int, default=4, help="Turns 2..5")
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-token-budget", type=int, default=10000)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arms_order = [
        "A1_MultiTurn_Raw",
        "H0_OneRetry_Clear",
        "H4_OneRetry_PivotPrompt",
        "H1_OneRetry_ErrorOnly",
        "H2_OneRetry_Compact",
        "H3_OneRetry_KVMask",
    ]

    t0 = time.perf_counter()
    print("[1/4] Loading & canonical-verifying Track A (BigCodeBench-Hard + HumanEval+) & Track B (CanItEdit)...", flush=True)
    tasks, ds_stats = load_all_tracks(args.max_bcb, args.max_hep, args.max_cie, verify_canonical=True)
    print(f"      Verified {len(tasks)} runnable tasks: {ds_stats} ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"[2/4] Loading {args.model} in BF16 (SDPA)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    )
    model.eval()

    print(f"[3/4] Harvesting natural Turn-1 failures (greedy T=0.0, B={args.batch_size}, max_tok={args.max_new_tokens}) across {len(tasks)} tasks...", flush=True)
    t1_ids = [render_ids(tok, [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": t.prompt_user}]) for t in tasks]
    t1_resps, t1_gtoks = batch_generate_with_kv_surgery(
        model, tok, t1_ids, mode="none", max_new_tokens=args.max_new_tokens,
        temperature=0.0, seed=42, batch_size=args.batch_size, max_token_budget=args.max_token_budget,
    )
    t1_evals = eval_batch_parallel(tasks, t1_resps, workers=4)

    failed_cohort: list[tuple[CodingTask, str, str, ExecResult]] = []
    t1_pass_by_bench: dict[str, list[int]] = {}
    t1_trunc_cnt = 0
    for task, resp, gt, (code, res) in zip(tasks, t1_resps, t1_gtoks, t1_evals):
        t1_trunc_cnt += int(gt >= args.max_new_tokens - 2)
        t1_pass_by_bench.setdefault(task.benchmark, []).append(int(res.passed))
        if not res.passed:
            failed_cohort.append((task, resp, code, res))

    print(f"      Turn-1 truncation rate: {t1_trunc_cnt}/{len(tasks)} ({t1_trunc_cnt/len(tasks)*100:.1f}%)", flush=True)
    for bm, arr in t1_pass_by_bench.items():
        print(f"      Turn-1 {bm:18s}: {sum(arr):3d}/{len(arr):3d} ({sum(arr)/len(arr)*100:5.1f}%), {len(arr)-sum(arr):3d} failures", flush=True)

    records: list[dict[str, Any]] = [
        {
            "task_id": t.task_id,
            "benchmark": t.benchmark,
            "track": t.track,
            "t1_error_class": r.error_class,
            "t1_traceback": r.traceback_short[:350],
            "arms": {},
        }
        for t, _, _, r in failed_cohort
    ]
    rec_by_id = {r["task_id"]: r for r in records}

    def save_ckpt():
        payload = {
            "model": args.model,
            "dataset_stats": ds_stats,
            "t1_pass_rates": {k: sum(v) / len(v) for k, v in t1_pass_by_bench.items()},
            "t1_trunc_rate": t1_trunc_cnt / max(1, len(tasks)),
            "config": vars(args),
            "summary": summarize(records, arms_order),
            "records": records,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    print(f"[4/4] Running ALL 6 exact shared-T2 counterfactuals (Turns 2..{1+args.recovery_turns}, B={args.batch_size}) on {len(failed_cohort)} real Turn-1 failures...", flush=True)

    # Shared Turn 2 (`raw`) -> identical Turn-2 failure cohort for all 6 counterfactual arms!
    base_a1 = init_states(failed_cohort)
    run_one_turn_step(
        "raw", turn_num=2, states=base_a1, model=model, tokenizer=tok,
        temperature=args.temperature, max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size, max_token_budget=args.max_token_budget,
        seed=2026 + 202, label="SHARED_T2_Raw", t0=t0,
    )

    branches = [
        ("A1_MultiTurn_Raw", "raw"),
        ("H0_OneRetry_Clear", "clear"),
        ("H4_OneRetry_PivotPrompt", "pivot_prompt"),
        ("H1_OneRetry_ErrorOnly", "error_only"),
        ("H2_OneRetry_Compact", "compact"),
        ("H3_OneRetry_KVMask", "kv_mask_all"),
    ]
    for arm_name, pol_t3plus in branches:
        st = copy.deepcopy(base_a1)
        for step in range(1, args.recovery_turns):
            turn_num = step + 2  # Turns 3, 4, 5
            run_one_turn_step(
                pol_t3plus, turn_num=turn_num, states=st, model=model, tokenizer=tok,
                temperature=args.temperature, max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size, max_token_budget=args.max_token_budget,
                seed=2026 + turn_num * 101, label=arm_name, t0=t0,
            )
        for tid, rdict in export_states(st).items():
            rec_by_id[tid]["arms"][arm_name] = rdict
        save_ckpt()

    final_sum = summarize(records, arms_order)
    print(f"\n================ HARDENED STAGE-2 SUMMARY: {args.model} ({time.perf_counter()-t0:.0f}s) ================", flush=True)
    for arm in arms_order:
        st = final_sum["arms"][arm]
        print(
            f"  {arm:24s} | Final={st['pass_final']*100:5.1f}% ({st['n_pass']:3d}/{len(records)}) | "
            f"Stuck_T3-5={st['stuck_t35_rate']*100:5.1f}% [vs A1 {st['stuck_vs_A1']}] [vs H0 {st['stuck_vs_H0']}] | "
            f"T3_Sim={st['mean_t3_sim_to_prev']:.3f} | trunc={st['trunc_rate']*100:4.1f}%",
            flush=True,
        )
    print("  By Track:", json.dumps(final_sum["by_track"], indent=2), flush=True)
    print("  By Benchmark:", json.dumps(final_sum["by_benchmark"], indent=2), flush=True)


if __name__ == "__main__":
    main()
