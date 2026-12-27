---
language:
- en
license: apache-2.0
tags:
- speculative-decoding
- draft-model
- qwen
- small-llm
- hybrid-0.1-85m
pipeline_tag: text-generation
---

# Hybrid-0.1-85M

An 85M-parameter draft model for speculative decoding with **Qwen2.5-1.5B-Instruct**. It proposes tokens that the larger model then checks, without changing what the larger model writes.

It is not useful as a chat model on its own.

Code, engine and benchmark: [github.com/tahaenasraoui-debug/Hybrid-0.1-85M](https://github.com/tahaenasraoui-debug/Hybrid-0.1-85M)

## Results

GTX 1050 (3 GB), Qwen2.5-1.5B-Instruct in 4-bit NF4, draft model in FP16, batch size 1, up to 128 new tokens per prompt, prompt processing included. Target passes are padded to 32 tokens, except where a row says otherwise.

**Greedy, against padded plain decoding**

| Mode | Prompts | Tokens/s | Speedup (95% CI) | Accepted per round | Same output |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Plain | 40 | 5.33 | 1.00x | — | — |
| Chain, k=2 | 40 | 6.90 | 1.30x (1.26–1.34) | 0.45 | 40/40 |
| **Tree** | 40 | 8.91 | **1.67x** (1.62–1.74) | 0.97 | 38/40 |
| Plain, no padding | 4 | 2.93 | 0.55x (0.55–0.56) | — | 3/4 |

**Greedy, against plain decoding with unpacked weights**, which is faster because it avoids a slow bitsandbytes kernel

| Mode | Prompts | Tokens/s | Speedup (95% CI) | Accepted per round | Same output |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Plain, unpacked weights | 10 | 9.31 | 1.00x | — | — |
| **Tree** | 10 | 8.72 | 0.94x (0.90–0.98) | 0.94 | 10/10 |

So on this GPU the draft model does not beat the fastest plain decoding. The [technical report](https://github.com/tahaenasraoui-debug/Hybrid-0.1-85M/blob/main/docs/technical-report.md) explains why.

**Sampling at temperature 0.7** (first 16 prompts, up to 96 tokens, same seed in every mode)

| Mode | Prompts | Tokens/s | Speedup (95% CI) | Accepted per round | Same output |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Plain | 16 | 5.38 | 1.00x | — | — |
| Chain, k=2 | 16 | 7.03 | 1.31x (1.24–1.38) | 0.47 | 0/16 |
| **Tree** | 16 | 8.99 | **1.67x** (1.59–1.77) | 0.96 | 11/16 |

Chains preserve the sampling distribution, not the text for a given seed. Trees should reproduce the text; the differences are FP16 rounding, and disappear when the target computes in 32-bit.

This draft model works best with tree drafting, the engine's default in the chat and benchmark scripts: its first guess is right 34% of the time, but the right token is among its top 31 guesses 74% of the time (16 benchmark prompts).

Per-prompt data and the benchmark script are in the GitHub repository. Other target models have not been benchmarked.

## Usage

The model uses a custom architecture, so it loads through the GitHub repository rather than `AutoModel`:

```bash
git clone https://github.com/tahaenasraoui-debug/Hybrid-0.1-85M.git
cd Hybrid-0.1-85M
pip install -r requirements.txt
python chat_speculative.py --prompt "Explain how a refrigerator works."
```

## Model

- **Size:** 85.0M parameters, of which 72.9M are the shared input/output embedding
- **Architecture:** 5 layers, width 480, 8 query heads and 2 key-value heads, SwiGLU, RoPE
- **Tokenizer:** Qwen2.5 (vocabulary 151,936)
- **Training:** __TRAINING_SUMMARY__

## License

Weights: Apache-2.0. Code: MIT.

Training data: [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) (CC BY-NC 4.0, non-commercial) and [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0). Check those terms before commercial use.
