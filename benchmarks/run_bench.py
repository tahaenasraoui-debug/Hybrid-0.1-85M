#!/usr/bin/env python3
"""
Benchmark speculative decoding against plain decoding of the same target model.

- Both modes run through SpeculativeEngine with the same target_pad_to, so the baseline
  benefits from input padding too. Plain decoding is k=0: no drafting at all.
- Modes are interleaved per prompt, so clock or temperature drift affects all of them.
- Decoding is greedy and every speculative output is compared with the plain output.
- Times include prompt processing.
"""

import argparse
import csv
import os
import random
import sys
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmarks.prompts import BENCHMARK_PROMPTS
from speculative.loading import DEFAULT_TARGET, load_draft, load_target
from src.speculative import SpeculativeEngine
from train import get_compatible_device

BASELINE = "plain"
UNPADDED = "plain, no padding"
FIELDS = ["mode", "prompt", "tokens", "seconds", "drafted", "accepted", "rounds", "target_passes", "identical"]


def run_one(engine: SpeculativeEngine, prompt_ids: List[int], k: int, max_tokens: int) -> Dict[str, Any]:
    return engine.generate(prompt_ids, max_new_tokens=max_tokens, k=k, temperature=0.0)


def speed(rows: List[Dict[str, Any]]) -> float:
    return sum(r["tokens"] for r in rows) / sum(r["seconds"] for r in rows)


def bootstrap_speedup(
    base: List[Dict[str, Any]], rows: List[Dict[str, Any]], samples: int = 2000, seed: int = 0
) -> Tuple[float, float]:
    """95% interval for the speedup, resampling prompts (paired by position)."""
    rng = random.Random(seed)
    n = len(rows)
    ratios = []
    for _ in range(samples):
        idx = [rng.randrange(n) for _ in range(n)]
        ratios.append(speed([rows[i] for i in idx]) / speed([base[i] for i in idx]))
    ratios.sort()
    return ratios[int(0.025 * samples)], ratios[int(0.975 * samples) - 1]


def summarize(rows: List[Dict[str, Any]]) -> str:
    """Build the Markdown results table. Each mode is compared on the prompts it ran."""
    base_by_prompt = {r["prompt"]: r for r in rows if r["mode"] == BASELINE}
    lines = [
        "| Mode | Prompts | Tokens/s | Speedup (95% CI) | Acceptance | Accepted per round | Same output |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode in dict.fromkeys(r["mode"] for r in rows):
        mode_rows = [r for r in rows if r["mode"] == mode]
        base = [base_by_prompt[r["prompt"]] for r in mode_rows]
        drafted = sum(r["drafted"] for r in mode_rows)
        accepted = sum(r["accepted"] for r in mode_rows)
        rounds = sum(r["rounds"] for r in mode_rows)
        if mode == BASELINE:
            ratio, same = "1.00x", "—"
        else:
            low, high = bootstrap_speedup(base, mode_rows)
            ratio = f"{speed(mode_rows) / speed(base):.2f}x ({low:.2f}–{high:.2f})"
            same = f"{sum(r['identical'] for r in mode_rows)}/{len(mode_rows)}"
        lines.append(
            f"| {mode} | {len(mode_rows)} | {speed(mode_rows):.2f} | {ratio} | "
            f"{f'{accepted / drafted:.1%}' if drafted else '—'} | "
            f"{f'{accepted / rounds:.2f}' if rounds else '—'} | {same} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark speculative vs. plain decoding")
    parser.add_argument("--target", type=str, default=DEFAULT_TARGET, help="Target model name or path")
    parser.add_argument("--checkpoint", type=str, default=None, help="Draft weights (default: download published)")
    parser.add_argument("--max_tokens", type=int, default=128, help="Max new tokens per prompt")
    parser.add_argument("--k_values", type=int, nargs="+", default=[2, 4], help="Draft lengths to test")
    parser.add_argument("--num_prompts", type=int, default=len(BENCHMARK_PROMPTS), help="Use the first N prompts")
    parser.add_argument("--target_pad_to", type=int, default=16, help="Pad target passes, baseline included (0 = off)")
    parser.add_argument("--unpadded_prompts", type=int, default=0, help="Also time plain decoding unpadded on N prompts")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (default: auto)")
    parser.add_argument("--offline", action="store_true", help="Use the local Hugging Face cache only")
    parser.add_argument("--out_dir", type=str, default="results", help="Where to write the CSV and Markdown table")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    local_only = args.offline or os.environ.get("HF_HUB_OFFLINE") == "1"
    device = args.device or str(get_compatible_device())
    print(f"Target: {args.target} | Device: {device} | Padding: {args.target_pad_to}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=local_only)
    target = load_target(args.target, device, local_only=local_only)
    draft = load_draft(args.checkpoint, device, local_only=local_only)
    engine = SpeculativeEngine(target, draft, tokenizer, device=device, target_pad_to=args.target_pad_to)
    unpadded = SpeculativeEngine(target, draft, tokenizer, device=device)

    prompts = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=True, add_generation_prompt=True)
        for p in BENCHMARK_PROMPTS[: args.num_prompts]
    ]
    run_one(engine, prompts[0], k=max(args.k_values), max_tokens=8)  # warm-up

    os.makedirs(args.out_dir, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    with open(os.path.join(args.out_dir, "benchmark_runs.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for i, prompt_ids in enumerate(prompts):
            jobs = [(BASELINE, engine, 0)] + [(f"speculative, k={k}", engine, k) for k in args.k_values]
            if i < args.unpadded_prompts:
                jobs.append((UNPADDED, unpadded, 0))
            expected: List[int] = []
            for mode, eng, k in jobs:
                res = run_one(eng, prompt_ids, k, args.max_tokens)
                if mode == BASELINE:
                    expected = res["generated_ids"]
                row = {
                    "mode": mode,
                    "prompt": i,
                    "tokens": res["num_generated"],
                    "seconds": round(res["wall_time_s"], 4),
                    "drafted": res["num_drafted"],
                    "accepted": res["num_accepted"],
                    "rounds": res["num_speculative_rounds"],
                    "target_passes": res["target_forward_passes"],
                    "identical": int(res["generated_ids"] == expected),
                }
                rows.append(row)
                writer.writerow(row)
                f.flush()
                print(
                    f"[{i + 1}/{len(prompts)}] {mode}: {row['tokens'] / row['seconds']:.2f} tok/s "
                    f"({row['tokens']} tokens, identical={bool(row['identical'])})",
                    flush=True,
                )

    table = summarize(rows)
    with open(os.path.join(args.out_dir, "benchmark_table.md"), "w") as f:
        f.write(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
