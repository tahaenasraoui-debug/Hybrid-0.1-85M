"""KV-cache length, rollback and selection for native SmallLLM caches and Hugging Face caches."""

from typing import Any, Callable, List, Sequence

import torch


class KVCacheManager:
    """
    Works on a list or tuple of (keys, values) pairs, or on a Hugging Face DynamicCache.
    Every tensor is shaped (batch, heads, seq_len, head_dim).
    """

    @staticmethod
    def get_seq_len(cache: Any) -> int:
        """Number of cached tokens."""
        if cache is None:
            return 0
        if hasattr(cache, "get_seq_length"):
            return int(cache.get_seq_length())
        if isinstance(cache, (list, tuple)):
            return int(cache[0][0].shape[-2]) if cache else 0
        raise TypeError(f"Unsupported KV cache type: {type(cache).__name__}")

    @staticmethod
    def _apply(cache: Any, new_len: int, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
        """Replace every key and value tensor with fn(tensor)."""
        if isinstance(cache, (list, tuple)):
            return type(cache)((fn(k), fn(v)) for k, v in cache)
        if hasattr(cache, "layers"):  # transformers >= 4.54
            for layer in cache.layers:
                layer.keys, layer.values = fn(layer.keys), fn(layer.values)
            return cache
        if hasattr(cache, "key_cache"):  # older transformers
            cache.key_cache = [fn(k) for k in cache.key_cache]
            cache.value_cache = [fn(v) for v in cache.value_cache]
            if hasattr(cache, "_seen_tokens"):
                cache._seen_tokens = new_len
            return cache
        raise TypeError(f"Unsupported KV cache type: {type(cache).__name__}")

    @staticmethod
    def truncate_cache(cache: Any, target_len: int) -> Any:
        """Drop everything after the first target_len tokens. HF caches are changed in place."""
        if target_len < 0:
            raise ValueError("target_len must be >= 0.")
        if KVCacheManager.get_seq_len(cache) <= target_len:
            return cache
        return KVCacheManager._apply(cache, target_len, lambda t: t[..., :target_len, :].contiguous())

    @staticmethod
    def select(cache: Any, prefix_len: int, offsets: Sequence[int]) -> Any:
        """
        Keep the first prefix_len tokens, then the tokens at prefix_len + offset, in order.
        This is how the accepted path of a token tree is pulled out of the cache.
        """
        kept: List[int] = list(offsets)
        new_len = prefix_len + len(kept)
        if new_len > KVCacheManager.get_seq_len(cache):
            raise ValueError("Cannot select more tokens than the cache holds.")
        if kept == list(range(len(kept))):
            return KVCacheManager.truncate_cache(cache, new_len)

        def pick(t: torch.Tensor) -> torch.Tensor:
            index = torch.tensor(kept, device=t.device) + prefix_len
            return torch.cat([t[..., :prefix_len, :], t.index_select(-2, index)], dim=-2)

        return KVCacheManager._apply(cache, new_len, pick)
