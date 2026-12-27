#!/usr/bin/env python3
"""
The two measurements behind token trees: what a target pass costs, and how often the draft
model has the right token among its guesses. Used in docs/technical-report.md.

    python benchmarks/measure_costs.py passes   # about 4 minutes
    python benchmarks/measure_costs.py draft    # about 5 minutes

- passes: time of a target pass and of a single 4-bit layer, by number of input tokens, of a
  draft pass, and of short target passes that skip bitsandbytes' own kernel. Every width is timed once per repeat, in a new random order, so drift affects
  all widths alike. The CSV holds medians.
- draft: the target writes greedy answers to the first benchmark prompts. At every position
  after the first, the CSV records the rank the draft model gave to the target's token, and
  the probability of the draft's top choice.
"""

import argparse
import csv
import os
import random
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Sequence

import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmarks.prompts import BENCHMARK_PROMPTS
from speculative.cache_manager import KVCacheManager
from speculative.engine import SpeculativeEngine, TreeConfig
from speculative.loading import DEFAULT_PAD, DEFAULT_TARGET, load_draft, load_target, unpack_weights

WIDTHS = [1, 2, 4, 5, 6, 7, 8, 12, 15, 16, 17, 20, 24, 28, 31, 32, 33, 40, 48, 56, 64]


def median_ms(jobs: Dict[Any, Callable[[], Any]], repeats: int) -> Dict[Any, float]:
    """Median time of each job over `repeats` shuffled sweeps, after one untimed sweep."""
    times: Dict[Any, List[float]] = {name: [] for name in jobs}
    order = list(jobs)
    rng = random.Random(0)
    for sweep in range(repeats + 1):
        rng.shuffle(order)
        for name in order:
            torch.cuda.synchronize()
            start = time.perf_counter()
            jobs[name]()
            torch.cuda.synchronize()
            if sweep:
                times[name].append(1000 * (time.perf_counter() - start))
    return {name: statistics.median(values) for name, values in times.items()}


def write_csv(path: str, fields: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)
    print(f"Wrote {path}")


def measure_passes(engine: SpeculativeEngine, context: int, repeats: int, out_dir: str) -> None:
    import bitsandbytes

    prompt = [1000 + i for i in range(context)]

    def pass_job(model: Any, width: int) -> Callable[[], Any]:
        _, cache = engine._forward(model, prompt, None)

        def job() -> None:
            nonlocal cache
            _, new_cache = engine._forward(model, prompt[:1] * width, cache)
            cache = KVCacheManager.truncate_cache(new_cache, context)

        return job

    jobs: Dict[Any, Callable[[], Any]] = {("target pass", w): pass_job(engine.target_model, w) for w in WIDTHS}
    jobs.update({("draft pass", w): pass_job(engine.draft_model, w) for w in (1, 8)})
    rows = [(what, w, round(ms, 3)) for (what, w), ms in median_ms(jobs, repeats).items()]

    # The same layer as bitsandbytes runs it, and split into its two steps.
    layer = engine.target_model.model.layers[0].mlp.up_proj
    packed = layer.weight
    weight = bitsandbytes.functional.dequantize_4bit(packed, packed.quant_state).half()

    def layer_jobs(w: int) -> Dict[Any, Callable[[], Any]]:
        x = torch.randn(1, w, layer.in_features, device="cuda", dtype=torch.float16)
        return {
            ("4-bit layer", w): lambda: [layer(x) for _ in range(10)],
            ("FP16 multiply", w): lambda: [F.linear(x, weight) for _ in range(10)],
        }

    jobs = {("dequantize", 0): lambda: [
        bitsandbytes.functional.dequantize_4bit(packed, packed.quant_state) for _ in range(10)
    ]}  # fmt: skip
    for w in WIDTHS:
        jobs.update(layer_jobs(w))
    rows += [(what, w, round(ms / 10, 3)) for (what, w), ms in median_ms(jobs, repeats).items()]

    # The last step, because it changes the model.
    unpack_weights(engine.target_model)
    jobs = {("target pass, unpacked", w): pass_job(engine.target_model, w) for w in (1, 2, 4, 7, 32)}
    rows += [(what, w, round(ms, 3)) for (what, w), ms in median_ms(jobs, repeats).items()]
    for row in rows:
        print("{:>21} {:>3} tokens {:>9.3f} ms".format(*row))
    write_csv(os.path.join(out_dir, "pass_times.csv"), ["what", "tokens", "ms"], rows)


def measure_draft(engine: SpeculativeEngine, num_prompts: int, max_tokens: int, out_dir: str) -> None:
    rows: List[Sequence[Any]] = []
    for i, text in enumerate(BENCHMARK_PROMPTS[:num_prompts]):
        prompt = engine.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True
        )
        answer = engine.generate(prompt, max_new_tokens=max_tokens, tree=TreeConfig())["generated_ids"]
        logits, _ = engine._forward(engine.draft_model, prompt + answer[:-1], None)
        logits = logits[len(prompt) :].float()  # the first token comes from the prompt pass, never from a draft
        token = torch.tensor(answer[1:], device=logits.device)
        own = logits.gather(1, token[:, None])
        ranks = (logits > own).sum(dim=1) + 1
        top = logits.softmax(dim=-1).max(dim=-1).values
        rows += [(i, j + 1, r, round(p, 4)) for j, (r, p) in enumerate(zip(ranks.tolist(), top.tolist(), strict=True))]
        print(f"[{i + 1}/{num_prompts}] {len(answer)} tokens", flush=True)
    for n in (1, 2, 4, 8, 16, 31):
        print(f"right token in the draft's top {n:>2}: {sum(r[2] <= n for r in rows) / len(rows):.1%}")
    write_csv(os.path.join(out_dir, "draft_ranks.csv"), ["prompt", "position", "rank", "top_probability"], rows)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Measure pass times and draft quality (needs a CUDA GPU)")
    parser.add_argument("what", choices=["passes", "draft"])
    parser.add_argument("--checkpoint", type=str, default=None, help="Draft weights (default: download published)")
    parser.add_argument("--context", type=int, default=100, help="passes: tokens already in the cache")
    parser.add_argument("--repeats", type=int, default=21, help="passes: timed sweeps")
    parser.add_argument("--num_prompts", type=int, default=16, help="draft: use the first N benchmark prompts")
    parser.add_argument("--max_tokens", type=int, default=128, help="draft: length of each answer")
    parser.add_argument("--offline", action="store_true", help="Use the local Hugging Face cache only")
    parser.add_argument("--out_dir", type=str, default="results", help="Where to write the CSV")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        sys.exit("This script needs a CUDA GPU.")

    from transformers import AutoTokenizer

    local_only = args.offline or os.environ.get("HF_HUB_OFFLINE") == "1"
    engine = SpeculativeEngine(
        load_target(DEFAULT_TARGET, "cuda", local_only=local_only),
        load_draft(args.checkpoint, "cuda", local_only=local_only),
        AutoTokenizer.from_pretrained(DEFAULT_TARGET, local_files_only=local_only),
        device="cuda",
        target_pad_to=DEFAULT_PAD,
    )
    os.makedirs(args.out_dir, exist_ok=True)
    if args.what == "passes":
        measure_passes(engine, args.context, args.repeats, args.out_dir)
    else:
        measure_draft(engine, args.num_prompts, args.max_tokens, args.out_dir)


if __name__ == "__main__":
    main()
