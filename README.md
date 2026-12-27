# Hybrid-0.1-85M

[![CI](https://github.com/tahaenasraoui-debug/Hybrid-0.1-85M/actions/workflows/ci.yml/badge.svg)](https://github.com/tahaenasraoui-debug/Hybrid-0.1-85M/actions/workflows/ci.yml)

An 85M-parameter draft model trained from scratch, and a speculative decoding engine written in plain PyTorch, for running **Qwen2.5-1.5B-Instruct** on a 3 GB laptop GPU without changing what it writes.

On a GTX 1050, drafting with token trees gives **1.67x** the speed of plain decoding with the same padding (95% interval 1.62 to 1.74, 40 prompts). But most of that gain is available **without** a draft model: a better kernel choice for single tokens makes plain decoding just as fast, and against that baseline the tree is slightly slower, at **0.94x** (0.90 to 0.98, 10 prompts). The [technical report](docs/technical-report.md) explains both results.

Weights: [Tahary/Hybrid-0.1-85M](https://huggingface.co/Tahary/Hybrid-0.1-85M) on Hugging Face.

## The idea

Speculative decoding lets a small draft model guess ahead, and the large target model checks the guesses in one pass. This draft model is tiny, and its first guess is right only 34% of the time. That normally limits the speedup.

Two measurements change the picture:

- **The right token is usually among its guesses.** It is in the draft's top 31 choices 74% of the time.
- **Checking 31 guesses costs less than checking 15.** On this GPU, the time of a 4-bit target pass is a staircase in the number of tokens (see [below](#why-every-pass-has-32-tokens)). A pass that has to be padded to 32 tokens anyway has 31 free slots.

So instead of padding with zeros, the engine fills the slots with a tree of alternative continuations.

## How it works

Each round in [`speculative/engine.py`](speculative/engine.py):

1. **Draft a tree.** The draft model scores the possible next tokens, then the tokens after the most promising ones. The 31 nodes with the highest path probability are kept ([`speculative/tree.py`](speculative/tree.py)).
2. **Check it in one pass.** The target scores all nodes at once. An attention mask lets each node see only the text before it and its own ancestors, so each gets the same prediction as if it were alone.
3. **Walk down.** The target picks its next token. If that token is a child of the current node, its prediction is already there, and the walk continues. If not, the round ends.
4. **Clean up.** The accepted path is kept in both KV caches and everything else is dropped.

Every round emits at least one token, so even a useless draft model never needs more target passes than plain decoding.

### Why the output does not change

Every emitted token is chosen by the target, from its own prediction. The tree only decides whether the *next* prediction has already been computed. This holds for greedy decoding and for sampling, and it gives a strict test: with the same seed, tree drafting must produce exactly the same sampled text as plain decoding.

This is exact in exact arithmetic. In FP16, a differently shaped pass rounds differently in the last bit, which can tip a near-tie the other way. This happened on 2 of 40 greedy prompts and 5 of 16 sampled ones, and went away in 32-bit (see [Benchmark](#benchmark)).

### Chains

`k=` drafts a single chain of tokens instead, the classic method. Sampling then uses the accept/reject rule of [Leviathan et al. (2023)](https://arxiv.org/abs/2211.17192), which preserves the target's distribution but not the text for a given seed.

### Prior work

The method is not new. [SpecInfer](https://arxiv.org/abs/2305.09781) introduced tree verification and describes this way of sampling, [EAGLE-2](https://arxiv.org/abs/2406.16858) grows and trims its trees by the same score, and [Sequoia](https://arxiv.org/abs/2402.12374) fits the tree to the measured pass times of the GPU. This project applies it to a case where the slots are already paid for.

## Benchmark

GTX 1050 (3 GB), Qwen2.5-1.5B-Instruct in 4-bit NF4, draft model in FP16, batch size 1, up to 128 new tokens per prompt, prompt processing included. Target passes are padded to 32 tokens, except where a row says otherwise.

**Greedy, against padded plain decoding**

| Mode | Prompts | Tokens/s | Speedup (95% CI) | Accepted per round | Same output |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Plain | 40 | 5.33 | 1.00x | — | — |
| Chain, k=2 | 40 | 6.90 | 1.30x (1.26–1.34) | 0.45 | 40/40 |
| **Tree** | 40 | 8.91 | **1.67x** (1.62–1.74) | 0.97 | 38/40 |
| Plain, no padding | 4 | 2.93 | 0.55x (0.55–0.56) | — | 3/4 |

**Greedy, against plain decoding with unpacked weights** ([why this is faster](#why-every-pass-has-32-tokens))

| Mode | Prompts | Tokens/s | Speedup (95% CI) | Accepted per round | Same output |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Plain, unpacked weights | 10 | 9.31 | 1.00x | — | — |
| **Tree** | 10 | 8.72 | 0.94x (0.90–0.98) | 0.94 | 10/10 |

**Sampling at temperature 0.7** (first 16 prompts, up to 96 tokens, same seed in every mode)

| Mode | Prompts | Tokens/s | Speedup (95% CI) | Accepted per round | Same output |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Plain | 16 | 5.38 | 1.00x | — | — |
| Chain, k=2 | 16 | 7.03 | 1.31x (1.24–1.38) | 0.47 | 0/16 |
| **Tree** | 16 | 8.99 | **1.67x** (1.59–1.77) | 0.96 | 11/16 |

- The 40 prompts cover coding, reasoning, knowledge and writing. The tree settings were chosen on 12 other prompts and frozen before the first benchmark run.
- Every prompt runs in every mode before the next one, in rotating order. The comparison with unpacked weights keeps the faster of two runs, because other programs disturbed it (details in the [report](docs/technical-report.md#5-results)).
- The intervals resample prompts. They do not cover other GPUs or models.
- Each of the 40 prompts ran faster with the tree than with padded plain decoding, from 1.41x to 2.37x. Plain decoding kept a steady speed throughout, and no other program used the GPU.
- The two different greedy outputs are ties: the target's top two tokens had equal or neighbouring FP16 scores (28.219 and 28.203, 26.406 and 26.406). Plain decoding without padding also differs once.
- With sampling, the tree should reproduce the plain text for the same seed, and did for 11 of 16 prompts. A chain matches only in distribution, so 0 of 16 is expected.
- All 7 differing tree outputs, greedy and sampled, are caused by FP16 rounding: with the target computing in 32-bit, all 7 match plain decoding token for token.

Per-prompt data is in [`benchmarks/results/`](benchmarks/results) (`gtx1050_qwen2.5-1.5b.csv` is an earlier version that padded to 16). To reproduce (this downloads the published draft weights):

```bash
python benchmarks/run_bench.py --k_values 2 --unpadded_prompts 4 --exclusive_gpu
python benchmarks/run_bench.py --k_values 2 --num_prompts 16 --max_tokens 96 --temperature 0.7 --exclusive_gpu
python benchmarks/run_bench.py --unpack --k_values --repeats 2 --cool_to 65 --exclusive_gpu
```

### Why every pass has 32 tokens

The time of a 4-bit target pass on this GPU is a staircase:

| Tokens in the pass | Time |
| :---: | :---: |
| 1 | 343 ms |
| 7 | 1798 ms |
| 8 to 16 | 228 to 230 ms |
| **17 to 32** | **175 to 188 ms** |
| 33 to 64 | 257 to 270 ms |

<sub>Qwen2.5-1.5B in 4-bit on a GTX 1050. Median of 21 passes in shuffled order with 100 tokens of context (`python benchmarks/measure_costs.py passes`).</sub>

Below 8 tokens, bitsandbytes uses its own slow kernel on this GPU. The steps above that come from PyTorch's ordinary FP16 multiply. Padding to 32 avoids both, and is masked and dropped from the results.

For a single token there is a faster way: unpack the weights and multiply normally, which takes 108 ms. `unpack_weights` in [`speculative/loading.py`](speculative/loading.py) does this. It helps plain decoding only, because drafting always needs longer passes.

Other GPUs have other steps, or none. Set `target_pad_to=0` to turn padding off; trees then have 15 nodes, or as many as you pass in `TreeConfig(budget=N)`.

### What was tried and dropped

Estimated on the 12 development prompts from recorded target output and measured pass times. The benchmark then came out about 5% lower for the chain and 6% lower for the tree:

| Variant | Estimated tokens/s |
| :--- | :---: |
| Plain decoding | 5.33 |
| Chain, k=2 | 7.28 |
| Tree, 1 level | 8.84 |
| **Tree, 2 levels** | **9.51** |
| Tree, 4 levels | 9.08 |
| Tree, 64-token passes | 6.87 |

- **Correcting the draft's overconfidence** (it is right 59% of the time when it says 85%) made no difference to speed.
- **Copying from earlier text** when the last words repeat would catch only 1 to 3% of the tokens the draft misses.

### Limits

- On this GPU, the tree does not beat the fastest plain decoding. It would need more than 2.05 tokens per round, and returns 1.95.
- The numbers are for one target model on one GPU. Other pairs have not been benchmarked.
- Batch size is 1.
- The draft model is still the bottleneck: about one drafted token is accepted per round.

## Quickstart

```bash
git clone https://github.com/tahaenasraoui-debug/Hybrid-0.1-85M.git
cd Hybrid-0.1-85M
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt

python chat_speculative.py                                  # chat
python chat_speculative.py --prompt "Why is the sky blue?"  # one answer
```

GTX 10-series cards need a PyTorch build that still includes Pascal support, such as `torch==2.5.1` from the `cu121` index.

From Python:

```python
from transformers import AutoTokenizer

from speculative.engine import SpeculativeEngine, TreeConfig
from speculative.loading import DEFAULT_PAD, DEFAULT_TARGET, load_draft, load_target

tokenizer = AutoTokenizer.from_pretrained(DEFAULT_TARGET)
engine = SpeculativeEngine(
    target_model=load_target(DEFAULT_TARGET, "cuda"),
    draft_model=load_draft(None, "cuda"),  # None downloads the published weights
    tokenizer=tokenizer,
    device="cuda",
    target_pad_to=DEFAULT_PAD,
)
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "How does a refrigerator work?"}], add_generation_prompt=True
)
print(engine.generate(prompt, tree=TreeConfig())["text"])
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

It matches the PyTorch logits (checked in [`tests/test_cpp_engine.py`](tests/test_cpp_engine.py)). On an i5-9300H with turbo off it took 26.4 ms per token, against 34.3 ms for PyTorch (`python benchmarks/benchmark_systems.py`).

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

The tests check that greedy output matches plain decoding, that sampling follows the target's distribution, that a seeded tree reproduces plain sampling token for token, and that each round uses exactly one target pass. They were checked in turn by adding 48 deliberate bugs to the code, one at a time: each one makes a test fail.

Tests that need Qwen or the trained weights are skipped when those files are missing.

## Contributing

Issues and pull requests are welcome. For larger changes, open an issue first. Keep pull requests to one change, run the checks above, and do not commit model weights.

## License

Code is under the [MIT License](LICENSE). The model weights on Hugging Face are under Apache-2.0.

The weights were trained on [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) (CC BY-NC 4.0, non-commercial) and [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0). Check those terms before commercial use.
