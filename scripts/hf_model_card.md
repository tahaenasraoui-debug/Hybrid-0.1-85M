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

An 85M-parameter draft model for speculative decoding with **Qwen2.5-1.5B-Instruct**. It proposes tokens that the larger model then checks, which speeds up generation without changing the larger model's greedy output.

It is not useful as a chat model on its own.

Code, engine and benchmark: [github.com/tahaenasraoui-debug/Hybrid-0.1-85M](https://github.com/tahaenasraoui-debug/Hybrid-0.1-85M)

## Results

GTX 1050 (3 GB), Qwen2.5-1.5B-Instruct in 4-bit NF4, draft model in FP16, greedy decoding, batch size 1, up to 128 new tokens per prompt, prompt processing included. All rows except the last pad target passes to 16 tokens.

| Mode | Prompts | Tokens/s | Speedup (95% CI) | Drafts accepted | Accepted per round | Same output as plain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Plain decoding | 40 | 3.94 | 1.00x | — | — | — |
| **Speculative, k=2** | 40 | **4.86** | **1.23x** (1.19–1.27) | 22.6% | 0.45 | 40/40 |
| Speculative, k=4 | 40 | 4.48 | 1.14x (1.08–1.20) | 13.0% | 0.50 | 40/40 |
| Plain decoding, no padding | 4 | 2.93 | 0.68x | — | — | 3/4 |

Per-prompt data and the benchmark script are in the GitHub repository.

Other target models have not been benchmarked.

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
