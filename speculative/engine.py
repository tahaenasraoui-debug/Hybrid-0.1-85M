"""
Lossless speculative decoding.

A round drafts tokens with a small model, checks them all in one pass of the target model,
keeps the ones the target agrees with, and rolls both KV caches back to match.

Two ways to draft:
- chain (k): the draft model's own continuation, up to k tokens. With sampling, tokens are
  accepted with the rule of Leviathan et al. (2023), https://arxiv.org/abs/2211.17192.
- tree: many alternative continuations at once, see speculative/tree.py. Each token is drawn
  from the target, and the tree only decides whether the next one is already computed.

Either way the output follows the target model's own distribution.
"""

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import torch

from speculative.cache_manager import KVCacheManager
from speculative.sampling import draw, logits_to_probs, select_token
from speculative.tree import TokenTree, attention_mask, grow_tree


UNPADDED_BUDGET = 15


@dataclass(frozen=True)
class TreeConfig:
    """
    budget: nodes to check per round. 0 fills the target's padding, which costs nothing extra,
        or means UNPADDED_BUDGET nodes when the engine does not pad.
    max_depth: most draft passes per round, and so the most tokens accepted per round.
    width: most nodes expanded per draft pass.
    branch: children considered per expanded node.
    min_gain: stop growing when another level is expected to add fewer tokens than this.
        A good value is the time of a draft pass divided by the time of a target pass.

    The defaults were chosen for the 85M draft and Qwen2.5-1.5B on a GTX 1050, using prompts
    that are not in the benchmark. A faster draft pass or a better draft model favours more depth.
    """

    budget: int = 0
    max_depth: int = 2
    width: int = 8
    branch: int = 32
    min_gain: float = 0.1

    def __post_init__(self) -> None:
        if self.budget < 0:
            raise ValueError("budget must be >= 0.")
        if min(self.max_depth, self.width, self.branch) < 1:
            raise ValueError("max_depth, width and branch must be >= 1.")


@dataclass
class _Round:
    """What one round produced: emitted tokens (accepted drafts, then one target token) and new caches."""

    tokens: List[int]
    drafted: int
    accepted: int
    target_cache: Any
    draft_cache: Any


def _is_quantized_or_dispatched(model: Any) -> bool:
    """True if .to() must not be called on the model."""
    return any(
        getattr(model, flag, None) for flag in ("is_loaded_in_4bit", "is_loaded_in_8bit", "is_quantized", "hf_device_map")
    )


def _model_device(model: Any, fallback: torch.device) -> torch.device:
    param = next(model.parameters(), None)
    return param.device if param is not None else fallback


def _is_native(model: Any) -> bool:
    """SmallLLM, as opposed to a Hugging Face causal LM."""
    return hasattr(model, "tok_embeddings")


def _as_id_set(value: Union[None, int, Sequence[int]]) -> Set[int]:
    if value is None:
        return set()
    return {value} if isinstance(value, int) else set(value)


class SpeculativeEngine:
    """Pairs a target model with a fast draft model that shares its vocabulary. Batch size is 1."""

    def __init__(
        self,
        target_model: Any,
        draft_model: Any,
        tokenizer: Any,
        device: Optional[Union[str, torch.device]] = None,
        max_seq_len: int = 2048,
        target_pad_to: int = 0,
    ):
        """
        target_pad_to: right-pad every target pass to at least this many tokens (0 disables).
        Padding is masked and dropped, so it does not change the result mathematically, though
        low-precision kernels may round differently. It exists because bitsandbytes 4-bit
        layers use a slow kernel for short inputs on some GPUs: see docs/technical-report.md.
        """
        if target_pad_to < 0:
            raise ValueError("target_pad_to must be >= 0.")
        self.target_pad_to = target_pad_to
        self.tokenizer = tokenizer

        cpu = torch.device("cpu")
        if device is not None:
            if not _is_quantized_or_dispatched(target_model):
                target_model = target_model.to(device)
            if not _is_quantized_or_dispatched(draft_model):
                draft_model = draft_model.to(device)
        self.target_model = target_model.eval()
        self.draft_model = draft_model.eval()
        self.target_device = _model_device(target_model, cpu)
        self.draft_device = _model_device(draft_model, cpu)

        limits = [max_seq_len]
        for model in (target_model, draft_model):
            for attr in ("max_seq_len", "max_position_embeddings"):
                limit = getattr(getattr(model, "config", None), attr, None)
                if isinstance(limit, int) and limit > 0:
                    limits.append(limit)
        self.max_seq_len = min(limits)

        # Models of one family can pad the same vocabulary to different sizes (Qwen2.5-7B: 152,064,
        # the 85M draft: 151,936). The draft may only propose tokens that both of them have.
        sizes = [getattr(getattr(model, "config", None), "vocab_size", None) for model in (target_model, draft_model)]
        self.draft_vocab: Optional[int] = min((s for s in sizes if isinstance(s, int)), default=None)

        # Some models stop on several tokens (Qwen: <|im_end|> and <|endoftext|>).
        self.eos_token_id: Union[None, int, Sequence[int]] = sorted(
            _as_id_set(getattr(tokenizer, "eos_token_id", None))
            | _as_id_set(getattr(getattr(target_model, "config", None), "eos_token_id", None))
            | _as_id_set(getattr(getattr(target_model, "generation_config", None), "eos_token_id", None))
        )

    # ------------------------------------------------------------------ model passes

    def _forward(
        self,
        model: Any,
        token_ids: List[int],
        cache: Any,
        positions: Optional[List[int]] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Any]:
        """One pass of either model. Returns logits shaped (len(token_ids), vocab) and the new cache."""
        device = self.target_device if model is self.target_model else self.draft_device
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        if _is_native(model):
            logits, _, cache = model(
                input_ids,
                kv_caches=cache,
                use_cache=True,
                start_pos=KVCacheManager.get_seq_len(cache),
                positions=None if positions is None else torch.tensor(positions),
                attn_mask=None if mask is None else mask.to(device),
            )
            return logits[0], cache

        kwargs: Dict[str, Any] = {}
        if positions is not None:
            kwargs["position_ids"] = torch.tensor([positions], device=device)
        if mask is not None:
            # Hugging Face takes a ready-made 4-D mask as 0 (attend) or a large negative number.
            dtype = model.dtype
            bias = torch.zeros(mask.shape, dtype=dtype, device=device)
            kwargs["attention_mask"] = bias.masked_fill_(~mask.to(device), torch.finfo(dtype).min)[None, None]
        out = model(input_ids=input_ids, past_key_values=cache, use_cache=True, **kwargs)
        return out.logits[0], out.past_key_values

    def _padded_len(self, n: int, cache_len: int) -> int:
        return max(n, min(self.target_pad_to, self.max_seq_len - cache_len))

    def _target_forward(self, token_ids: List[int], cache: Any) -> Tuple[torch.Tensor, Any]:
        """One padded target pass over consecutive tokens. The padding is dropped from both results."""
        n = len(token_ids)
        cache_len = KVCacheManager.get_seq_len(cache)
        padding = [0] * (self._padded_len(n, cache_len) - n)
        logits, cache = self._forward(self.target_model, token_ids + padding, cache)
        return logits[:n], KVCacheManager.truncate_cache(cache, cache_len + n)

    # ------------------------------------------------------------------ chain rounds

    def _chain_round(
        self,
        sequence: List[int],
        target_cache: Any,
        draft_cache: Any,
        k: int,
        temperature: float,
        top_p: float,
        confidence_threshold: Optional[float],
        generator: Optional[torch.Generator],
        eos: Set[int],
    ) -> _Round:
        base_len = len(sequence) - 1
        drafts: List[int] = []
        draft_probs: List[torch.Tensor] = []
        for step in range(k):
            # Feed whatever the draft has not seen: the pending token, the last draft of a
            # fully accepted round, or the previous candidate.
            unseen = (sequence + drafts)[KVCacheManager.get_seq_len(draft_cache) :]
            logits, draft_cache = self._forward(self.draft_model, unseen, draft_cache)
            logits = logits[:, : self.draft_vocab]
            probs = logits_to_probs(logits[-1], temperature or 1.0, top_p if temperature else 1.0)
            # The decision to stop looks at the distribution, never at the drawn token, so it
            # cannot bias the output.
            if confidence_threshold is not None and step > 0 and probs.max().item() < confidence_threshold:
                break
            token = draw(probs, generator) if temperature else int(logits[-1].argmax().item())
            drafts.append(token)
            draft_probs.append(probs)
            if token in eos:
                break

        # Row i predicts the token after drafts[:i]; the last row gives the bonus token.
        logits, target_cache = self._target_forward([sequence[-1]] + drafts, target_cache)
        accepted = 0
        next_token: Optional[int] = None
        if temperature == 0.0:
            choices = logits.argmax(dim=-1).tolist()
            while accepted < len(drafts) and drafts[accepted] == choices[accepted]:
                accepted += 1
            next_token = choices[accepted]
        else:
            target_probs = logits_to_probs(logits, temperature, top_p).to(self.draft_device)
            for token, q in zip(drafts, draft_probs, strict=True):
                p = target_probs[accepted]
                if torch.rand(1, generator=generator).item() * q[token].item() < p[token].item():
                    accepted += 1
                    continue
                # Rejected: draw the replacement from the part of p that q does not cover.
                residual = p.clone()
                residual[: q.numel()] -= q
                residual.clamp_min_(0.0)
                next_token = draw(residual if residual.sum().item() > 1e-12 else p, generator)
                break
            if next_token is None:
                next_token = draw(target_probs[accepted], generator)

        keep = base_len + 1 + accepted
        return _Round(
            tokens=drafts[:accepted] + [next_token],
            drafted=len(drafts),
            accepted=accepted,
            target_cache=KVCacheManager.truncate_cache(target_cache, keep),
            draft_cache=KVCacheManager.truncate_cache(draft_cache, keep),
        )

    # ------------------------------------------------------------------ tree rounds

    def _tree_round(
        self,
        sequence: List[int],
        target_cache: Any,
        draft_cache: Any,
        config: TreeConfig,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        generator: Optional[torch.Generator],
        eos: Set[int],
    ) -> _Round:
        n_seq = len(sequence)  # the pending token sits at position n_seq - 1
        fed: List[int] = []  # pool ids in the order the draft model saw them
        fed_parents: List[int] = []  # their parents, as indices into `fed`

        def expand(pool: TokenTree, nodes: List[int]) -> Tuple[List[List[int]], List[List[float]]]:
            nonlocal draft_cache
            if nodes == [-1]:
                unseen = sequence[KVCacheManager.get_seq_len(draft_cache) :]
                logits, draft_cache = self._forward(self.draft_model, unseen, draft_cache)
                logits = logits[-1:]
            else:
                slot = {node: i for i, node in enumerate(fed)}
                fed.extend(nodes)
                fed_parents.extend(slot.get(pool.parents[node], -1) for node in nodes)
                depth = len(pool.path(nodes[0]))
                rows = range(len(fed) - len(nodes), len(fed))
                logits, draft_cache = self._forward(
                    self.draft_model,
                    [pool.tokens[node] for node in nodes],
                    draft_cache,
                    positions=[n_seq - 1 + depth] * len(nodes),
                    mask=attention_mask(fed_parents, n_seq, rows),
                )
            logits = logits[:, : self.draft_vocab]
            top = torch.softmax(logits.float(), dim=-1).topk(min(config.branch, logits.shape[-1]), dim=-1)
            return top.indices.tolist(), top.values.tolist()

        cache_len = n_seq - 1
        room = self.max_seq_len - n_seq  # slots left after the pending token
        budget = min(config.budget or self._padded_len(1, cache_len) - 1 or UNPADDED_BUDGET, room)
        max_depth = min(config.max_depth, max_new_tokens - 1, room)
        tree = TokenTree()
        chosen: List[int] = []
        if budget > 0 and max_depth > 0:
            pool, chosen = grow_tree(expand, budget, max_depth, config.width, config.min_gain)
            tree = pool.subset(chosen)

        # Slot 0 is the pending token, slot i + 1 is node i, the rest is padding.
        n = len(tree) + 1
        padding = self._padded_len(n, cache_len) - n
        parents = [-1] + [p + 1 for p in tree.parents] + [-1] * padding
        depths = [0] * n
        for i in range(1, n):
            depths[i] = depths[parents[i]] + 1
        logits, target_cache = self._forward(
            self.target_model,
            [sequence[-1]] + tree.tokens + [0] * padding,
            target_cache,
            positions=[cache_len + d for d in depths] + [cache_len] * padding,
            mask=attention_mask(parents, cache_len),
        )

        # Walk the tree with the target's own choices. Whether a node exists only decides if
        # the next prediction is already available, so it cannot change what gets emitted.
        greedy = logits[:n].argmax(dim=-1).tolist() if temperature == 0.0 else None
        children = tree.children()
        tokens: List[int] = []
        path: List[int] = []
        node: Optional[int] = -1
        while node is not None:
            row = node + 1
            token = greedy[row] if greedy else select_token(logits[row], temperature, top_p, generator)
            tokens.append(token)
            node = None if token in eos else children[row].get(token)
            if node is not None:
                path.append(node)

        # Each level of the path that was expanded is also in the draft cache.
        slot = {pool_id: i for i, pool_id in enumerate(fed)}
        fed_path = [slot[chosen[i]] for i in path if chosen[i] in slot]
        return _Round(
            tokens=tokens,
            drafted=len(tree),
            accepted=len(path),
            target_cache=KVCacheManager.select(target_cache, cache_len, [0] + [i + 1 for i in path]),
            draft_cache=KVCacheManager.select(draft_cache, n_seq, fed_path) if budget > 0 and max_depth > 0 else draft_cache,
        )

    # ------------------------------------------------------------------ public API

    def _encode(self, prompt: Union[str, Sequence[int]]) -> List[int]:
        ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
        if not ids:
            raise ValueError("Prompt must contain at least one token.")
        if len(ids) > self.max_seq_len:
            raise ValueError(f"Prompt has {len(ids)} tokens, but the context holds {self.max_seq_len}.")
        return ids

    @torch.no_grad()
    def generate(
        self,
        prompt: Union[str, Sequence[int]],
        max_new_tokens: int = 128,
        k: int = 4,
        temperature: float = 0.0,
        top_p: float = 1.0,
        confidence_threshold: Optional[float] = None,
        tree: Optional[TreeConfig] = None,
        seed: Optional[int] = None,
        on_tokens: Optional[Callable[[List[int]], None]] = None,
    ) -> Dict[str, Any]:
        """
        Generate up to max_new_tokens tokens. The prompt is text or token ids.

        k: draft length for chain drafting; 0 is plain decoding, without the draft model.
        temperature: 0 is greedy decoding.
        confidence_threshold: chain only. Stop drafting when the draft's top probability is lower.
        tree: draft token trees instead of chains; k and confidence_threshold are then ignored.
        seed: makes sampling reproducible. Without it, PyTorch's global random state is used.
        on_tokens: called with each round's new tokens as soon as they are final.
        """
        if max_new_tokens < 0 or k < 0:
            raise ValueError("max_new_tokens and k must be >= 0.")
        if not (math.isfinite(temperature) and temperature >= 0.0):
            raise ValueError("temperature must be a finite number >= 0.")
        if not 0.0 <= top_p <= 1.0:
            raise ValueError("top_p must be between 0 and 1.")
        prompt_ids = self._encode(prompt)
        generator = None if seed is None else torch.Generator().manual_seed(seed)
        eos = _as_id_set(self.eos_token_id)

        t_start = time.perf_counter()
        logits, target_cache = self._target_forward(prompt_ids, None)
        draft_cache = None
        if tree is not None or k > 0:
            if self.draft_model is self.target_model:
                draft_cache = copy.deepcopy(target_cache)
            else:
                _, draft_cache = self._forward(self.draft_model, prompt_ids, None)

        # `sequence` is the prompt plus the output. Its last token is always "pending": emitted,
        # but not yet fed to the target. Feeding it together with the next round's drafts is
        # what keeps every round to one target pass.
        sequence = list(prompt_ids)
        drafted = accepted = drafting_rounds = 0
        target_passes = 1
        new_tokens = [select_token(logits[-1], temperature, top_p, generator)] if max_new_tokens else []

        while new_tokens:
            sequence.extend(new_tokens)
            if on_tokens is not None:
                on_tokens(new_tokens)
            remaining = max_new_tokens - (len(sequence) - len(prompt_ids))
            room = self.max_seq_len - len(sequence)  # slots left after the pending token
            if new_tokens[-1] in eos or remaining == 0 or room < 0:
                break

            if tree is not None:
                result = self._tree_round(
                    sequence, target_cache, draft_cache, tree, remaining, temperature, top_p, generator, eos
                )
            else:
                # A round always adds one target token, so drafts can use at most remaining - 1.
                result = self._chain_round(
                    sequence, target_cache, draft_cache, min(k, remaining - 1, room),
                    temperature, top_p, confidence_threshold, generator, eos,
                )  # fmt: skip
            new_tokens, target_cache, draft_cache = result.tokens, result.target_cache, result.draft_cache
            for i, token in enumerate(new_tokens):
                if token in eos:
                    new_tokens = new_tokens[: i + 1]
                    break
            target_passes += 1
            drafting_rounds += result.drafted > 0
            drafted += result.drafted
            accepted += result.accepted

        wall_time_s = time.perf_counter() - t_start
        generated_ids = sequence[len(prompt_ids) :]
        return {
            "generated_ids": generated_ids,
            "text": self.tokenizer.decode(generated_ids, skip_special_tokens=True),
            "num_generated": len(generated_ids),
            "num_drafted": drafted,
            "num_accepted": accepted,
            "acceptance_rate": accepted / drafted if drafted else 0.0,
            "mean_accepted_per_step": accepted / drafting_rounds if drafting_rounds else 0.0,
            "target_forward_passes": target_passes,
            "num_speculative_rounds": drafting_rounds,
            "wall_time_s": wall_time_s,
            "tokens_per_sec": len(generated_ids) / wall_time_s,
        }


def speculative_generate(
    target_model: Any,
    draft_model: Any,
    tokenizer: Any,
    prompt: Union[str, Sequence[int]],
    device: Optional[Union[str, torch.device]] = None,
    max_seq_len: int = 2048,
    target_pad_to: int = 0,
    **generate_kwargs: Any,
) -> Dict[str, Any]:
    """Build a SpeculativeEngine and generate once. Keyword arguments go to SpeculativeEngine.generate."""
    engine = SpeculativeEngine(
        target_model, draft_model, tokenizer, device=device, max_seq_len=max_seq_len, target_pad_to=target_pad_to
    )
    return engine.generate(prompt, **generate_kwargs)
