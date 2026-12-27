"""Turning logits into probabilities and tokens."""

from typing import Optional

import torch
import torch.nn.functional as F


def apply_top_p_filtering(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """
    Nucleus (top-p) filtering over the last dimension, renormalized to sum to 1.
    Keeps the smallest set of most likely tokens whose total reaches top_p.
    """
    if top_p >= 1.0:
        return probs
    if top_p <= 0.0:
        return torch.zeros_like(probs).scatter_(-1, probs.argmax(dim=-1, keepdim=True), 1.0)

    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
    mass_before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
    sorted_probs = sorted_probs.masked_fill(mass_before > top_p, 0.0)
    filtered = torch.zeros_like(probs).scatter_(-1, sorted_indices, sorted_probs)
    return filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def logits_to_probs(logits: torch.Tensor, temperature: float, top_p: float = 1.0) -> torch.Tensor:
    """Temperature-scaled, top-p filtered probabilities in float32."""
    return apply_top_p_filtering(F.softmax(logits.float() / temperature, dim=-1), top_p)


def draw(probs: torch.Tensor, generator: Optional[torch.Generator] = None) -> int:
    """
    Draw one token from a 1-D probability (or unnormalized weight) vector.

    Inverts the CDF with a single CPU random number, so a seed gives the same draws on
    every device, and each draw uses exactly one number.
    """
    cdf = torch.cumsum(probs.double(), dim=-1)
    u = torch.rand(1, dtype=torch.float64, generator=generator).to(cdf.device) * cdf[-1]
    # right=True skips zero-probability tokens, including at u = 0.
    return min(int(torch.searchsorted(cdf, u, right=True).item()), probs.numel() - 1)


def select_token(logits: torch.Tensor, temperature: float, top_p: float, generator: Optional[torch.Generator]) -> int:
    """Pick one token from a 1-D logits vector (argmax when temperature is 0)."""
    if temperature == 0.0:
        return int(torch.argmax(logits).item())
    return draw(logits_to_probs(logits, temperature, top_p), generator)
