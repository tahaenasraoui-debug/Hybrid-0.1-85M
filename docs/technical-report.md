# Token trees on a 3 GB GPU: a 1.67x speedup that a better baseline takes back

Technical report for [Hybrid-0.1-85M](../README.md). Mohamed Taha Enasraoui, December 2026.

## Summary

Hybrid-0.1-85M is an 85M-parameter draft model with a speculative decoding engine for Qwen2.5-1.5B-Instruct. This report measures what the engine gains on a GTX 1050 with 3 GB of memory, with the target model in 4-bit.

1. **The time of a 4-bit target pass does not grow steadily with its length.** A pass over 17 to 32 tokens is faster than one over 8 to 16, and up to 10 times faster than one over 7. Two separate effects cause this (section 2).
2. **A token tree uses that well.** The draft model's first guess is right only 34% of the time, but the right token is among its top 31 guesses 74% of the time. Checking a tree of 31 guesses in one 32-token pass gives 1.95 tokens per pass, and **1.67x** the speed of plain decoding that pads its passes to the same 32 tokens (95% interval 1.62 to 1.74, 40 prompts).
3. **Plain decoding can be made just as fast without a draft model.** Single-token passes are slow only because bitsandbytes picks a slow kernel for them on this GPU. Avoiding that kernel makes plain decoding run at 9.3 tokens/s. Against this baseline the tree is slightly slower: **0.94x** (95% interval 0.90 to 0.98, 10 prompts).

So the tree works as designed, but on this GPU it does not beat the best plain decoding. Section 6 works out how good the draft model would have to be.

## 1. Setting

| | |
| :--- | :--- |
| GPU | GeForce GTX 1050, 3 GB (Pascal), driver 580.178.04 |
| CPU | Core i5-9300H, turbo off |
| Target | Qwen2.5-1.5B-Instruct, 4-bit NF4 [[1]](#references), FP16 compute |
| Draft | Hybrid-0.1-85M, FP16 |
| Software | PyTorch 2.5.1 (CUDA 12.1), transformers 4.57.6, bitsandbytes 0.50.2, Python 3.12 |
| Batch size | 1 |

In speculative decoding [[2]](#references) [[3]](#references), a small draft model guesses the next tokens and the target checks all guesses in one pass. It pays off when a pass over several tokens costs about as much as a pass over one, and when enough guesses are right.

The draft model is a 5-layer transformer of width 480 with Qwen's tokenizer. Of its 85.0M parameters, 72.9M are the shared embedding, so only 12.1M do the predicting. It was trained from scratch on about 67,000 Alpaca and Dolly instruction pairs, not distilled from Qwen.

## 2. What a target pass costs

![Time of a target pass by number of tokens](figures/pass-times.svg)

*Median of 21 passes per width in shuffled order, with 100 tokens of context. The two points with unpacked weights are medians of 15 passes from a separate run. Data: [`gtx1050_pass_times.csv`](../benchmarks/results/gtx1050_pass_times.csv).*

| Tokens in the pass | 1 | 7 | 8 to 16 | **17 to 32** | 33 to 64 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Time (ms) | 343 | 1798 | 228 to 230 | **175 to 188** | 257 to 270 |

Timing one layer on its own (`up_proj`, 1536 to 8960) shows two causes:

| Tokens | 4-bit layer (ms) | Unpack weights (ms) | FP16 multiply (ms) |
| :---: | :---: | :---: | :---: |
| 1 | 3.75 | 0.57 | 0.43 |
| 4 | 11.77 | 0.57 | 1.42 |
| 7 | 19.78 | 0.57 | 1.42 |
| 8 | 1.96 | 0.57 | 1.42 |
| 16 | 1.97 | 0.57 | 1.43 |
| 17 | 1.34 | 0.57 | 0.80 |
| 32 | 1.39 | 0.57 | 0.83 |
| 33 | 1.75 | 0.57 | 1.21 |
| 64 | 1.79 | 0.57 | 1.25 |

**Below 8 tokens, bitsandbytes uses its own kernel**, which multiplies by the packed 4-bit weights directly. On Pascal GPUs its source selects this kernel for every pass shorter than 8 tokens. Here its cost grows by about 2.7 ms per token. From 8 tokens on, it unpacks the weights to FP16 and calls PyTorch's ordinary multiply, and the two parts add up to the measured layer time.

**From 8 tokens on, the steps come from the ordinary FP16 multiply**, not from quantization. It takes about 1.4 ms for 2 to 16 tokens, 0.8 ms for 17 to 32, and 1.2 ms above that. I did not trace this further into the CUDA libraries. An unquantized FP16 model on this GPU should show the same steps, but I did not test one.

This has two consequences:

- **Padding helps.** Filling every pass up to 32 tokens with masked padding avoids the slow kernel. This makes plain decoding 1.8 times as fast as it is without padding, and leaves 31 slots that cost nothing to use.
- **Padding is not the best fix for a single token.** Unpacking the weights takes 0.57 ms and multiplying one token takes 0.43 ms. Together that is 0.99 ms, less than the 1.39 ms of the padded layer. For the whole model, a 1-token pass with unpacked weights takes **108 ms**, against 188 ms for a padded one.

I found the second consequence only while writing this report, after the tree had been built and benchmarked against the padded baseline. `unpack_weights` in [`speculative/loading.py`](../speculative/loading.py) applies it.

## 3. What the draft model knows

![How often the right token is among the draft's first guesses](figures/draft-ranks.svg)

*2,012 positions from greedy answers to 16 benchmark prompts. Data: [`gtx1050_draft_ranks.csv`](../benchmarks/results/gtx1050_draft_ranks.csv).*

The draft's first guess is right 34% of the time. A chain of guesses stops at the first wrong one, so it rarely gets far: with two guesses per round, 0.45 are accepted on average. But the right token is in the top 8 guesses 62% of the time and in the top 31 74% of the time, which is what makes a tree attractive.

The draft is also overconfident. When its top choice has a probability of 0.8 or more (0.93 on average), it is right 74% of the time.

## 4. Method

Each round:

1. **Draft a tree.** One draft pass scores the next token. A second pass scores what follows the 8 most promising candidates. A node's score is the product of the draft probabilities on its path, and the 31 nodes with the highest scores are kept.
2. **Check it in one pass.** The pending token and the 31 nodes go through the target together. An attention mask lets each node see only the text before it and its own ancestors.
3. **Walk down.** The target chooses the next token from its own prediction, greedily or by sampling. If that token is a child of the current node, its prediction has already been computed and the walk goes on. Otherwise the round ends.
4. **Clean up.** Both caches keep the accepted path and drop the rest.

**None of these parts is new.** SpecInfer [[4]](#references) introduced tree verification with such a mask, and describes the walk in step 3 as "naive sampling". EAGLE-2 [[5]](#references) selects nodes by the product of draft confidences, in the same way as step 1. Sequoia [[6]](#references) chooses the tree's size and depth from the measured pass times of the GPU. What this project adds is a case where the pass time falls with length, so the tree fills slots that padding has already paid for, and a test of whether that is enough.

**The output is the target's.** Every token is chosen from the target's own prediction, and the tree only decides whether the next prediction is already available. With the same random numbers, sampled text is therefore identical to plain decoding, not just equal in distribution. SpecInfer shows that its multi-step sampling is rejected no more often than this walk, so it could accept more tokens when sampling, but it would lose this property, which makes the engine easy to test.

**Settings.** Two levels, 8 expanded nodes and 31 checked nodes were chosen on 12 development prompts that are not in the benchmark, and frozen before the first benchmark run.

## 5. Results

**Protocol.** 40 prompts, ten each on coding, reasoning, knowledge and writing, with up to 128 new tokens and prompt processing included. Each prompt runs in every mode before the next prompt, in rotating order, once per mode unless stated otherwise. Intervals are 95% bootstrap intervals over prompts, paired by prompt. The script checks that no other program uses the GPU and that the baseline's speed does not drift. In the runs against the padded baseline it stayed within 1% of its best.

### Against padded plain decoding

| Mode | Prompts | Tokens/s | Speedup (95% CI) | Accepted per round | Same output |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Plain, padded to 32 | 40 | 5.33 | 1.00x | — | — |
| Chain, k=2 | 40 | 6.90 | 1.30x (1.26–1.34) | 0.45 | 40/40 |
| **Tree** | 40 | 8.91 | **1.67x** (1.62–1.74) | 0.97 | 38/40 |
| Plain, no padding | 4 | 2.93 | 0.55x (0.55–0.56) | — | 3/4 |

The tree beat the chain and the baseline on all 40 prompts. It gained most on knowledge and writing (1.79x and 1.80x) and least on coding and reasoning (1.60x and 1.54x).

With sampling at temperature 0.7 (16 prompts, 96 tokens, same seed in every mode), the results are nearly the same:

| Mode | Prompts | Tokens/s | Speedup (95% CI) | Accepted per round | Same output |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Plain, padded to 32 | 16 | 5.38 | 1.00x | — | — |
| Chain, k=2 | 16 | 7.03 | 1.31x (1.24–1.38) | 0.47 | 0/16 |
| **Tree** | 16 | 8.99 | **1.67x** (1.59–1.77) | 0.96 | 11/16 |

A chain accepts tokens by comparing probabilities [[2]](#references), which keeps the target's distribution but not the text for a given seed, so 0/16 is expected.

### Against plain decoding with unpacked weights

This comparison was harder to measure. Decoding one token at a time needs the CPU more often, so anything that slows the CPU hurts this baseline more than the tree. In the first run, the GPU reached 91 °C after ten prompts and the laptop then held the CPU at 800 MHz instead of 2,400. During the second, another program was rendering video. Both disturbances flattered the tree: in the second run alone, it came out level with plain decoding (1.00x).

The table therefore uses the ten prompts that both runs completed before the CPU slowed down, and keeps the faster of the two runs for each prompt and mode. The text is the same in both, and disturbances only add time, so the faster run is the less disturbed one. As a check, the tree reaches 8.72 tokens/s this way, against 8.73 on the same prompts in the undisturbed session above.

| Mode | Prompts | Tokens/s | Speedup (95% CI) | Accepted per round | Same output |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Plain, unpacked weights | 10 | 9.31 | 1.00x | — | — |
| **Tree** | 10 | 8.72 | 0.94x (0.90–0.98) | 0.94 | 10/10 |

The tree was slower on 7 of the 10 prompts, and per prompt it ranged from 0.85x to 1.04x. These ten include more coding and reasoning prompts (six) than knowledge and writing (four), which suits the tree slightly less. Over all 40 prompts it reached 8.91 tokens/s, still below the 9.31 of plain decoding, whose speed hardly depends on the prompt.

![Speedup of the tree for each prompt over both baselines](figures/speedup-per-prompt.svg)

*Each dot is one prompt: 40 for the padded baseline, 10 for the other. Each speedup compares runs from the same sessions.*

## 6. Where the time goes

A mode's speed is its tokens per pass divided by the time per pass:

| Mode | Tokens per target pass | Time per target pass, everything included (ms) | Tokens/s |
| :--- | :---: | :---: | :---: |
| Plain, padded to 32 | 1.00 | 188 | 5.33 |
| Chain, k=2 | 1.44 | 209 | 6.90 |
| Tree | 1.95 | 218 | 8.91 |
| Plain, unpacked weights (first 10 prompts) | 1.00 | 107 | 9.31 |
| Tree (same 10 prompts and sessions) | 1.92 | 220 | 8.72 |

A tree round takes 1.16 times as long as a padded plain pass and returns 1.95 times as many tokens, which gives the 1.67x. It takes 2.05 times as long as a plain pass with unpacked weights, so against that baseline **a tree has to return more than 2.05 tokens per round to win at all.** It returns 1.95.

At the same time per round, a 1.5x speedup over the faster baseline would take 3.1 tokens per round, or 2.1 accepted guesses instead of 0.97. That is a goal for a better draft model.

A second route is to choose for each token: use the tree only when the draft expects it to pay, and a single-token pass otherwise. This was not tested.

## 7. When the output differs

The method is exact in exact arithmetic. In FP16, passes of different shapes round differently, which can tip a near-tie. This happened in 2 of 40 greedy and 5 of 16 sampled outputs of the tree against the padded baseline.

- In both greedy cases the target's top two tokens had equal or neighbouring FP16 scores: 28.219 and 28.203 in one, 26.406 for both in the other.
- With the target computing in 32-bit, all 7 of these prompts gave exactly the same tokens with the tree as with plain decoding.

So the differences come from rounding. Changing the padding of plain decoding from 32 to 24 did not change any of the 16 sampled outputs, so ordinary changes of shape cause fewer differences than the tree does.

## 8. What did not help

These were estimated on the 12 development prompts, by running the real draft model against recorded target output and measured pass times. The benchmark later came out about 5% lower than the estimate for the chain and 6% lower for the tree.

| Variant | Estimated tokens/s |
| :--- | :---: |
| Tree, 1 level | 8.84 |
| **Tree, 2 levels** | **9.51** |
| Tree, 4 levels | 9.08 |
| Tree, 2 levels in 64-token passes | 6.87 |

- **Correcting the draft's overconfidence** with a temperature did not change the speed.
- **Copying from earlier text** when its last words repeat would catch only 1 to 3% of the tokens that the draft misses.

## 9. Limits

- **One GPU, one target model, one software version.** The staircase is a property of this combination. On newer GPUs, bitsandbytes uses other kernels and other limits.
- **The better baseline came last.** The tree's settings were chosen with the padded baseline in mind. They were not tuned again for this report.
- **Only ten prompts for the faster baseline.** The gap is small, so it could change with more prompts or a different day. That the tree is nowhere near 1.67x against this baseline is not in doubt.
- **Short answers.** 128 tokens at most, with short prompts. Longer contexts were not measured.
- **The intervals cover the choice of prompts**, not other machines, models or days.
- **The estimates in section 8** come from an offline simulation, and the traces are not in the repository.

## 10. Conclusion

Padding, chains and trees each looked like clear progress, because each was compared with a plain decoder that had the same handicap. The token tree is correct, well tested, and 1.67x as fast as that decoder. But most of the available speed was in one kernel choice, and with that fixed the draft model makes generation about 6% slower on this GPU.

For anyone running a 4-bit model on a Pascal GPU, the practical advice is simple: unpack the weights for single tokens, and only then consider a draft model.

## Reproduce

```bash
python benchmarks/measure_costs.py passes    # section 2
python benchmarks/measure_costs.py draft     # section 3
python benchmarks/run_bench.py --k_values 2 --unpadded_prompts 4 --exclusive_gpu
python benchmarks/run_bench.py --k_values 2 --num_prompts 16 --max_tokens 96 --temperature 0.7 --exclusive_gpu
python benchmarks/run_bench.py --unpack --k_values --repeats 2 --cool_to 65 --exclusive_gpu
python benchmarks/plot_report.py             # figures, from the files in benchmarks/results
```

Close other programs first. `--exclusive_gpu` notices programs that compute on the GPU, but not ones that only draw on it, such as a browser.

## References

1. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314). 2023.
2. Y. Leviathan, M. Kalman, Y. Matias. [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192). ICML 2023.
3. C. Chen et al. [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318). 2023.
4. X. Miao et al. [SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification](https://arxiv.org/abs/2305.09781). ASPLOS 2024.
5. Y. Li et al. [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://arxiv.org/abs/2406.16858). 2024.
6. Z. Chen et al. [Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding](https://arxiv.org/abs/2402.12374). 2024.
