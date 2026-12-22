# Hybrid-0.1-85M

[![CI](https://github.com/tahaenasraoui-debug/Hybrid-0.1-85M/actions/workflows/ci.yml/badge.svg)](https://github.com/tahaenasraoui-debug/Hybrid-0.1-85M/actions/workflows/ci.yml)

An 85M-parameter draft model trained from scratch, and a speculative decoding engine written in plain PyTorch, that make **Qwen2.5-1.5B-Instruct** generate faster on a 3 GB laptop GPU without changing its greedy output.

**1.23x faster than plain decoding on a GTX 1050**, averaged over 40 prompts, with identical output on every one.

Weights: [Tahary/Hybrid-0.1-85M](https://huggingface.co/Tahary/Hybrid-0.1-85M) on Hugging Face.

## How it works

A small draft model guesses the next `k` tokens. The large target model checks all of them in one forward pass and keeps the ones it agrees with. When the guesses are good, one pass of the slow model yields several tokens.

Each round in [`src/speculative.py`](src/speculative.py):

1. **Draft.** The 85M model proposes up to `k` tokens, one at a time.
2. **Verify.** The target runs once on the last emitted token plus the `k` drafts.
3. **Accept or replace.** With greedy decoding, drafts are kept until the first one that differs from the target's choice. With sampling, draft token `x` is accepted with probability `min(1, p(x) / q(x))`; on rejection, a replacement is drawn from the normalized `max(0, p - q)`. This is the method from [Leviathan et al. (2023)](https://arxiv.org/abs/2211.17192), and it preserves the target's distribution.
4. **Roll back.** Rejected tokens are cut from both KV caches. The replacement (or bonus) token is fed with the next round's drafts, so a round never needs a second target pass.

Every round produces at least one token, so even a useless draft model needs no more target passes than plain decoding.

## Benchmark

GTX 1050 (3 GB), Qwen2.5-1.5B-Instruct in 4-bit NF4, draft model in FP16, greedy decoding, batch size 1, up to 128 new tokens per prompt, prompt processing included. All rows except the last pad target passes to 16 tokens.

| Mode | Prompts | Tokens/s | Speedup (95% CI) | Drafts accepted | Accepted per round | Same output as plain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Plain decoding | 40 | 3.94 | 1.00x | — | — | — |
| **Speculative, k=2** | 40 | **4.86** | **1.23x** (1.19–1.27) | 22.6% | 0.45 | 40/40 |
| Speculative, k=4 | 40 | 4.48 | 1.14x (1.08–1.20) | 13.0% | 0.50 | 40/40 |
| Plain decoding, no padding | 4 | 2.93 | 0.68x | — | — | 3/4 |

At k=2, no prompt ran slower than plain decoding (range 1.02x to 1.71x). At k=4, 8 of the 40 did. The 40 prompts cover coding, reasoning, knowledge and writing. Per-prompt data is in [`benchmarks/results/`](benchmarks/results/gtx1050_qwen2.5-1.5b.csv).

Reproduce it (this downloads the published draft weights):

```bash
python benchmarks/run_bench.py --k_values 2 4 --unpadded_prompts 4
```

### Why the inputs are padded

On the GTX 1050, bitsandbytes uses a much slower 4-bit kernel for short inputs. Measured on Qwen2.5-1.5B (4-bit, GTX 1050):

| Tokens in the pass | Time |
| :---: | :---: |
| 1 | 333 ms |
| 5 | 1304 ms |
| 16 | 217 ms |
| 64 | 219 ms |

Verifying four drafts means a 5-token pass, which lands on the slow kernel and cancels the benefit of speculation. Padding every target pass to 16 tokens avoids it. The padding is dropped from the logits and the KV cache. It speeds up plain decoding too, which is why the baseline above also uses it.

Padding is mathematically neutral, but it can switch the 4-bit kernel, and rounding differences can occasionally flip a close choice. One of the four unpadded runs above produced different text. Compare outputs only between runs with the same padding.

Newer GPUs may not need this. Set `target_pad_to=0` to turn it off.

### Limits

- The numbers are for one target model on one GPU. Other pairs have not been benchmarked.
- The published draft model only partly matches the target, so most drafted tokens are rejected. At k=4 it averages 0.5 accepted tokens per round, which caps the speedup near 1.5x even if drafting were free. A better draft model is the main way to go faster.

## Quickstart

```bash
git clone https://github.com/tahaenasraoui-debug/Hybrid-0.1-85M.git
cd Hybrid-0.1-85M
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt

python chat_speculative.py --prompt "Why is the sky blue?"
```

GTX 10-series cards need a PyTorch build that still includes Pascal support, such as `torch==2.5.1` from the `cu121` index.

From Python:

```python
from transformers import AutoTokenizer

from speculative.loading import DEFAULT_TARGET, load_draft, load_target
from src.speculative import SpeculativeEngine

engine = SpeculativeEngine(
    target_model=load_target(DEFAULT_TARGET, "cuda"),
    draft_model=load_draft(None, "cuda"),  # None downloads the published weights
    tokenizer=AutoTokenizer.from_pretrained(DEFAULT_TARGET),
    device="cuda",
    target_pad_to=16,
)
print(engine.generate("Explain how a refrigerator works.", k=2)["text"])
```

## Draft model

A causal transformer defined in [`model.py`](model.py), using Qwen's tokenizer so its tokens line up with the target's.

| | |
| :--- | :--- |
| Parameters | 85.0M, of which 72.9M are the shared input/output embedding |
| Layers / width | 5 / 480 |
| Attention | Grouped-query, 8 query heads and 2 key-value heads |
| Feed-forward | SwiGLU, hidden size 1280 |
| Positions | RoPE, theta 1,000,000 |
| Vocabulary | 151,936 |

### Training

The published checkpoint was trained from scratch with [`scripts/train_sft.py`](scripts/train_sft.py): cross-entropy on about 67,000 Alpaca and Dolly instruction pairs for 15,000 steps. It was **not** distilled from Qwen.

Two distillation scripts are included for training a better draft:

- [`scripts/distill_colab.py`](scripts/distill_colab.py), with a [Colab notebook](notebooks/train_hybrid_85m_colab.ipynb): combines KL divergence against the target with cross-entropy, starting from the published weights.
- [`scripts/distill.py`](scripts/distill.py): a smaller local version with forward KL, reverse KL or teacher-label cross-entropy.

## C++ draft engine

[`csrc/`](csrc) is a standalone CPU implementation of the draft model with AVX2 and OpenMP. It is a side project: it runs only the draft model, and the benchmark above does not use it.

It matches the PyTorch logits (checked in [`tests/test_cpp_engine.py`](tests/test_cpp_engine.py)). On an i5-9300H it took 23.8 ms per token, against 26.3 ms for PyTorch on the same CPU.

```bash
python scripts/export_weights_bin.py --help   # convert a .pt checkpoint
make -C csrc && ./csrc/hybrid_infer csrc/hybrid_85m_fp32.bin
python setup_cpp.py build_ext --inplace       # optional Python bindings
```

To cross-compile for Windows with MinGW-w64, run `make -C csrc windows`.

## Tests

```bash
uvx ruff check .
pytest
```

The tests check that greedy output matches plain decoding, that sampled tokens follow the target's distribution, that cache rollback leaves nothing behind, and that each round uses exactly one target pass. Tests that need Qwen or the trained weights are skipped when those files are missing.

## Contributing

Issues and pull requests are welcome. For larger changes, open an issue first. Keep pull requests to one change, run the checks above, and do not commit model weights.

## License

Code is under the [MIT License](LICENSE). The model weights on Hugging Face are under Apache-2.0.

The weights were trained on [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) (CC BY-NC 4.0, non-commercial) and [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0). Check those terms before commercial use.
