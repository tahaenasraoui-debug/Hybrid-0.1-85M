#!/usr/bin/env python3
"""
Benchmark speculative decoding against plain decoding of the same target model.

- All modes run through SpeculativeEngine. Plain decoding is k=0: no drafting at all.
- By default the baseline pads its target passes like the other modes do. With --unpack it
  feeds one token at a time and skips bitsandbytes' slow kernel for short inputs instead,
  which is the fastest plain decoding we know on a GTX 1050. The other modes are not
  affected by --unpack, because their passes are never that short.
- Every prompt runs in every mode before the next prompt, and the order of the modes rotates,
  so clock or temperature drift affects all of them alike.
- Every output is compared with the plain output. With --temperature, all modes use the same
  seed, and tree drafting should then reproduce the plain text exactly. Chain drafting uses
  random numbers differently, so it only matches in distribution.
- With --exclusive_gpu, a prompt is repeated in every mode if another program used the GPU
  meanwhile. That choice never looks at the timings, so it does not favour any mode.
- With --repeats, each mode keeps its fastest run of a prompt. The text is the same every time,
  and other programs can only add time, so this filters out interference.
- Times include prompt processing.
"""

import argparse
import csv
import glob
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmarks.prompts import BENCHMARK_PROMPTS
from speculative.engine import SpeculativeEngine, TreeConfig
from speculative.loading import DEFAULT_TARGET, DEFAULT_PAD, get_compatible_device, load_draft, load_target, unpack_weights

BASELINE = "plain"
UNPACKED = "plain, unpacked weights"
UNPADDED = "plain, no padding"
FIELDS = ["mode", "prompt", "tokens", "seconds", "drafted", "accepted", "rounds", "target_passes", "identical"]
FIELDS += ["gpu_mhz", "gpu_c", "cpu_mhz", "load", "gpu_shared"]  # machine state right after the run


def describe_environment(args: argparse.Namespace, device: str) -> str:
    """One line with everything needed to interpret the numbers later."""
    import bitsandbytes
    import transformers

    name = torch.cuda.get_device_name() if device.startswith("cuda") else platform.processor() or platform.machine()
    return (
        f"{name}; Python {platform.python_version()}, torch {torch.__version__}, transformers "
        f"{transformers.__version__}, bitsandbytes {bitsandbytes.__version__}; target {args.target}; "
        f"padding {args.target_pad_to}; max {args.max_tokens} tokens; temperature {args.temperature}"
    )


def machine_state() -> Dict[str, Any]:
    """GPU clock and temperature, fastest CPU core clock, 1-minute load average. Empty where unavailable."""
    state: Dict[str, Any] = {"gpu_mhz": "", "gpu_c": "", "cpu_mhz": "", "load": ""}
    if hasattr(os, "getloadavg"):
        state["load"] = round(os.getloadavg()[0], 1)
    try:
        clocks = glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")
        state["cpu_mhz"] = max(int(Path(path).read_text()) for path in clocks) // 1000
    except (OSError, ValueError):
        pass
    try:
        query = ["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu", "--format=csv,noheader,nounits"]
        out = subprocess.run(query, capture_output=True, text=True, check=True, timeout=10).stdout
        state["gpu_mhz"], state["gpu_c"] = (int(x) for x in out.splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    return state


def gpu_is_shared() -> bool:
    """
    True if another process is computing on the GPU. This misses programs that only draw on it, such
    as a browser, and may miss programs outside a container.
    """
    try:
        query = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
        out = subprocess.run(query, capture_output=True, text=True, check=True, timeout=10).stdout
        return any(int(pid) != os.getpid() for pid in out.split())
    except (OSError, subprocess.SubprocessError, ValueError):
        return False


def wait_until_cool(limit: int) -> None:
    """Wait for the GPU to drop to `limit` degrees C. A laptop that overheats can slow its CPU for minutes."""
    while (machine_state()["gpu_c"] or 0) > limit:
        time.sleep(5)


def run_modes(
    jobs: List[Tuple[str, SpeculativeEngine, Dict[str, Any]]], prompt_ids: List[int], exclusive: bool, **settings: Any
) -> Dict[str, Dict[str, Any]]:
    """Generate once per mode. If exclusive, start over until no other program touched the GPU."""
    while True:
        while exclusive and gpu_is_shared():
            print("Another program is using the GPU, waiting...", flush=True)
            time.sleep(15)
        results: Dict[str, Dict[str, Any]] = {}
        shared = False
        for mode, eng, options in jobs:
            before = gpu_is_shared()
            results[mode] = eng.generate(prompt_ids, **settings, **options)
            shared = before or gpu_is_shared()
            results[mode].update(machine_state(), gpu_shared=int(shared))
            if exclusive and shared:
                break
        if not (exclusive and shared):
            return results


def baseline_drift(rows: List[Dict[str, Any]]) -> float:
    """Slowest quarter of the session relative to the fastest, by baseline speed (1.0 = steady)."""
    base = [r for r in rows if r["mode"] == rows[0]["mode"]]
    size = max(1, len(base) // 4)
    quarters = [speed(base[i : i + size]) for i in range(0, len(base) - size + 1, size)]
    return min(quarters) / max(quarters)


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
    """Build the Markdown results table. The first mode is the baseline, compared on the prompts each mode ran."""
    baseline = rows[0]["mode"]
    base_by_prompt = {r["prompt"]: r for r in rows if r["mode"] == baseline}
    lines = [
        "| Mode | Prompts | Tokens/s | Speedup (95% CI) | Accepted per round | Same output |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode in dict.fromkeys(r["mode"] for r in rows):
        mode_rows = [r for r in rows if r["mode"] == mode]
        base = [base_by_prompt[r["prompt"]] for r in mode_rows]
        accepted = sum(r["accepted"] for r in mode_rows)
        rounds = sum(r["rounds"] for r in mode_rows)
        if mode == baseline:
            ratio, same = "1.00x", "—"
        else:
            low, high = bootstrap_speedup(base, mode_rows)
            ratio = f"{speed(mode_rows) / speed(base):.2f}x ({low:.2f}–{high:.2f})"
            same = f"{sum(r['identical'] for r in mode_rows)}/{len(mode_rows)}"
        lines.append(
            f"| {mode} | {len(mode_rows)} | {speed(mode_rows):.2f} | {ratio} | "
            f"{f'{accepted / rounds:.2f}' if rounds else '—'} | {same} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark speculative vs. plain decoding")
    parser.add_argument("--target", type=str, default=DEFAULT_TARGET, help="Target model name or path")
    parser.add_argument("--checkpoint", type=str, default=None, help="Draft weights (default: download published)")
    parser.add_argument("--max_tokens", type=int, default=128, help="Max new tokens per prompt")
    parser.add_argument("--k_values", type=int, nargs="*", default=[2, 4], help="Chain draft lengths to test")
    parser.add_argument("--no_tree", action="store_true", help="Skip tree drafting")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed, the same for every mode")
    parser.add_argument("--num_prompts", type=int, default=len(BENCHMARK_PROMPTS), help="Use the first N prompts")
    parser.add_argument("--target_pad_to", type=int, default=DEFAULT_PAD, help="Pad target passes, baseline included (0 = off)")
    parser.add_argument("--unpack", action="store_true", help="Use the faster, unpadded baseline (4-bit CUDA only)")
    parser.add_argument("--unpadded_prompts", type=int, default=0, help="Also time plain decoding unpadded on N prompts")
    parser.add_argument("--exclusive_gpu", action="store_true", help="Wait for the GPU, and repeat prompts it was shared on")
    parser.add_argument("--repeats", type=int, default=1, help="Run each prompt N times per mode, keep the fastest")
    parser.add_argument("--cool_to", type=int, default=0, help="Before each prompt, let the GPU cool to this (C)")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (default: auto)")
    parser.add_argument("--offline", action="store_true", help="Use the local Hugging Face cache only")
    parser.add_argument("--out_dir", type=str, default="results", help="Where to write the CSV and Markdown table")
    args = parser.parse_args()
    if args.unpack and args.unpadded_prompts:
        parser.error("--unpadded_prompts times the kernel that --unpack turns off; use one of them")

    from transformers import AutoTokenizer

    local_only = args.offline or os.environ.get("HF_HUB_OFFLINE") == "1"
    device = args.device or str(get_compatible_device())
    print(f"Target: {args.target} | Device: {device} | Padding: {args.target_pad_to}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=local_only)
    target = load_target(args.target, device, local_only=local_only)
    if args.unpack and not unpack_weights(target):
        parser.error("--unpack needs a target with bitsandbytes 4-bit layers")
    draft = load_draft(args.checkpoint, device, local_only=local_only)
    engine = SpeculativeEngine(target, draft, tokenizer, device=device, target_pad_to=args.target_pad_to)
    unpadded = SpeculativeEngine(target, draft, tokenizer, device=device)

    prompts = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=True, add_generation_prompt=True)
        for p in BENCHMARK_PROMPTS[: args.num_prompts]
    ]
    modes: List[Tuple[str, SpeculativeEngine, Dict[str, Any]]] = [
        (UNPACKED, unpadded, {"k": 0}) if args.unpack else (BASELINE, engine, {"k": 0})
    ]
    modes += [(f"speculative, k={k}", engine, {"k": k}) for k in args.k_values]
    if not args.no_tree:
        modes.append(("speculative, tree", engine, {"tree": TreeConfig()}))
    for _, eng, options in modes:  # warm-up
        eng.generate(prompts[0], max_new_tokens=8, **options)

    os.makedirs(args.out_dir, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    with open(os.path.join(args.out_dir, "benchmark_runs.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for i, prompt_ids in enumerate(prompts):
            results: Dict[str, Dict[str, Any]] = {}
            for turn in range(i, i + args.repeats):
                jobs = modes[turn % len(modes) :] + modes[: turn % len(modes)]
                if i < args.unpadded_prompts:
                    jobs = jobs + [(UNPADDED, unpadded, {"k": 0})]
                if args.cool_to:
                    wait_until_cool(args.cool_to)
                settings = {"max_new_tokens": args.max_tokens, "temperature": args.temperature, "seed": args.seed + i}
                for mode, res in run_modes(jobs, prompt_ids, args.exclusive_gpu, **settings).items():
                    # Other programs can only add time, so the fastest run is the least disturbed one.
                    if mode not in results or res["wall_time_s"] < results[mode]["wall_time_s"]:
                        results[mode] = res
            expected = results[modes[0][0]]["generated_ids"]
            for mode in [m for m, _, _ in modes] + [UNPADDED]:
                if mode not in results:
                    continue
                res = results[mode]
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
                    **{field: res[field] for field in ("gpu_mhz", "gpu_c", "cpu_mhz", "load", "gpu_shared")},
                }
                rows.append(row)
                writer.writerow(row)
                f.flush()
                print(
                    f"[{i + 1}/{len(prompts)}] {mode}: {row['tokens'] / row['seconds']:.2f} tok/s "
                    f"({row['tokens']} tokens, identical={bool(row['identical'])})",
                    flush=True,
                )

    table = f"{describe_environment(args, device)}\n\n{summarize(rows)}"
    with open(os.path.join(args.out_dir, "benchmark_table.md"), "w") as f:
        f.write(table + "\n")
    print("\n" + table)
    drift = baseline_drift(rows)
    print(f"\nPlain decoding held {drift:.0%} of its best speed through the session.")
    if drift < 0.9:
        print("WARNING: the machine slowed down during the run. Check the last columns of the CSV, then rerun.")
    if any(r["gpu_shared"] for r in rows):
        print("WARNING: another program used the GPU during the run. Try --exclusive_gpu.")


if __name__ == "__main__":
    main()
