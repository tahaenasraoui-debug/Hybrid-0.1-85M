#!/usr/bin/env python3
"""
Chat with Qwen, sped up by the 85M draft model.

  python chat_speculative.py
  python chat_speculative.py --prompt "Why is the sky blue?"
  python chat_speculative.py --target Qwen/Qwen2.5-0.5B-Instruct --temp 0.7
"""

import argparse
from typing import Any, Dict, List

from speculative.engine import SpeculativeEngine, TreeConfig
from speculative.loading import DEFAULT_PAD, DEFAULT_TARGET, get_compatible_device, load_draft, load_target


class StreamPrinter:
    """Prints text as tokens arrive, holding back characters that are still incomplete."""

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.ids: List[int] = []
        self.printed = 0

    def __call__(self, tokens: List[int]) -> None:
        self.ids.extend(tokens)
        # A character whose bytes have not all arrived decodes to U+FFFD.
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True).rstrip("\ufffd")
        print(text[self.printed :], end="", flush=True)
        self.printed = max(self.printed, len(text))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", default=DEFAULT_TARGET, help="Target model")
    parser.add_argument("--checkpoint", default=None, help="Draft weights (default: download published)")
    parser.add_argument("--k", type=int, default=None, help="Draft a chain of K tokens instead of a tree (0 = no drafting)")
    parser.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    parser.add_argument("--top_p", type=float, default=1.0, help="Nucleus sampling threshold")
    parser.add_argument("--seed", type=int, default=None, help="Seed for reproducible sampling")
    parser.add_argument("--max_tokens", type=int, default=256, help="Max new tokens per reply")
    parser.add_argument("--target_pad_to", type=int, default=DEFAULT_PAD, help="Pad target passes (0 = off)")
    parser.add_argument("--prompt", default="", help="Answer one prompt and exit")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    device = str(get_compatible_device())
    print(f"Loading {args.target} and the draft model on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    engine = SpeculativeEngine(
        load_target(args.target, device),
        load_draft(args.checkpoint, device),
        tokenizer,
        device=device,
        target_pad_to=args.target_pad_to,
    )
    drafting: Dict[str, Any] = {"tree": TreeConfig()} if args.k is None else {"k": args.k}

    def reply(messages: List[Dict[str, str]]) -> str:
        prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        result = engine.generate(
            prompt_ids,
            max_new_tokens=args.max_tokens,
            temperature=args.temp,
            top_p=args.top_p,
            seed=args.seed,
            on_tokens=StreamPrinter(tokenizer),
            **drafting,
        )
        print(
            f"\n\n[{result['num_generated']} tokens, {result['tokens_per_sec']:.1f} tok/s, "
            f"{result['num_generated'] / result['target_forward_passes']:.2f} tokens per target pass]"
        )
        return result["text"]

    if args.prompt:
        reply([{"role": "user", "content": args.prompt}])
        return

    print("Type a message. /reset starts a new conversation, /quit exits.")
    messages: List[Dict[str, str]] = []
    while True:
        try:
            text = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return
        if text in ("/quit", "quit", "exit"):
            return
        if text == "/reset":
            messages = []
        elif text:
            messages.append({"role": "user", "content": text})
            try:
                messages.append({"role": "assistant", "content": reply(messages)})
            except ValueError as error:  # the conversation no longer fits in the context
                print(f"{error} Use /reset to start again.")
                messages.pop()
            except KeyboardInterrupt:
                print("\n[stopped]")
                messages.pop()


if __name__ == "__main__":
    main()
