"""
Draft model on CPU: PyTorch against the C++ engine, in milliseconds per token.

Needs the compiled bindings (python setup_cpp.py build_ext --inplace) and an exported
weights file (python scripts/export_weights_bin.py --help).
"""

import argparse
import os
import statistics
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch  # must be imported before hybrid_cpp, which shares its OpenMP runtime

import hybrid_cpp
from speculative.cache_manager import KVCacheManager
from speculative.loading import load_draft

PROMPT = [151644, 872, 198, 108386, 151645, 198, 151644, 77091, 198]


@torch.no_grad()
def time_pytorch(model, steps: int) -> list:
    _, _, cache = model(torch.tensor([PROMPT]), use_cache=True)
    token, times = PROMPT[-1], []
    for _ in range(steps):
        start = time.perf_counter()
        logits, _, cache = model(
            torch.tensor([[token]]), kv_caches=cache, use_cache=True, start_pos=KVCacheManager.get_seq_len(cache)
        )
        token = int(logits[0, -1].argmax())
        times.append((time.perf_counter() - start) * 1000)
    return times


def time_cpp(engine, steps: int) -> list:
    engine.reset_cache()
    for token in PROMPT:
        engine.forward_token(token, False)
    token, times = PROMPT[-1], []
    for _ in range(steps):
        start = time.perf_counter()
        token = engine.forward_token(token, False)
        times.append((time.perf_counter() - start) * 1000)
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="draft .pt file (default: download the published weights)")
    parser.add_argument("--bin", default=os.path.join(PROJECT_ROOT, "csrc/hybrid_85m_fp32.bin"), help="exported weights")
    parser.add_argument("--steps", type=int, default=30, help="tokens per run")
    parser.add_argument("--rounds", type=int, default=5, help="runs per engine, alternating")
    args = parser.parse_args()

    model = load_draft(args.checkpoint, "cpu")
    engine = hybrid_cpp.HybridCPPEngine()
    engine.load_model(args.bin)

    time_pytorch(model, 5), time_cpp(engine, 5)  # warm up
    pytorch, cpp = [], []
    for _ in range(args.rounds):
        pytorch += time_pytorch(model, args.steps)
        cpp += time_cpp(engine, args.steps)

    print(f"{torch.get_num_threads()} PyTorch threads, median of {len(cpp)} tokens each")
    print(f"PyTorch: {statistics.median(pytorch):.1f} ms per token")
    print(f"C++:     {statistics.median(cpp):.1f} ms per token")


if __name__ == "__main__":
    main()
