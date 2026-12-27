"""
Token trees: draft several alternative continuations and check them in one target pass.

A chain of k drafts is wasted from the first wrong token on. A tree also carries the
draft model's second, third, ... choices, so a miss on the top choice can still be a hit.
The target scores every node at once, using a mask that lets a node see only its ancestors.

The tree is grown best-first. A node's score is the product of the draft probabilities on
its path, which estimates the chance that the target reaches it, so the `budget` highest
scores are the nodes that maximise the expected number of accepted tokens.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch



# expand(pool, node_ids) -> (tokens, probs), each shaped (len(node_ids), branch)
ExpandFn = Callable[["TokenTree", List[int]], Tuple[List[List[int]], List[List[float]]]]


@dataclass
class TokenTree:
    """Nodes in topological order: a parent always comes before its children. -1 is the root."""

    tokens: List[int] = field(default_factory=list)
    parents: List[int] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.tokens)

    def add(self, token: int, parent: int, score: float) -> int:
        self.tokens.append(token)
        self.parents.append(parent)
        self.scores.append(score)
        return len(self.tokens) - 1

    def path(self, node: int) -> List[int]:
        """Node ids from the first level down to `node`."""
        out: List[int] = []
        while node >= 0:
            out.append(node)
            node = self.parents[node]
        return out[::-1]

    def children(self) -> List[Dict[int, int]]:
        """Map token -> node id for each parent. Entry 0 is the root, entry i + 1 is node i."""
        out: List[Dict[int, int]] = [{} for _ in range(len(self) + 1)]
        for i, (token, parent) in enumerate(zip(self.tokens, self.parents, strict=True)):
            out[parent + 1][token] = i
        return out

    def top(self, n: int) -> List[int]:
        """The n best nodes, in id order. Scores never rise along a path, so ancestors are included."""
        return sorted(sorted(range(len(self)), key=lambda i: (-self.scores[i], i))[:n])

    def subset(self, nodes: Sequence[int]) -> "TokenTree":
        """Copy of the given nodes. They must be sorted and include their own ancestors."""
        new_id = {-1: -1}
        out = TokenTree()
        for i in nodes:
            new_id[i] = out.add(self.tokens[i], new_id[self.parents[i]], self.scores[i])
        return out


def grow_tree(
    expand: ExpandFn, budget: int, max_depth: int, width: int, min_gain: float
) -> Tuple[TokenTree, List[int]]:
    """
    Grow a pool of candidate nodes, one draft pass per level, and choose the best `budget`.

    Growth stops at `max_depth`, or when the nodes that would be expanded have a summed
    score below `min_gain`: that sum bounds the tokens one more level can add, so it
    should be compared with the cost of a draft pass relative to a target pass.

    Returns (pool, chosen ids). `pool.subset(chosen)` is the tree to verify.
    """
    pool = TokenTree()
    frontier = [-1]
    for depth in range(max_depth):
        tokens, probs = expand(pool, frontier)
        first_new = len(pool)
        for parent, row_tokens, row_probs in zip(frontier, tokens, probs, strict=True):
            base = pool.scores[parent] if parent >= 0 else 1.0
            for token, prob in zip(row_tokens, row_probs, strict=True):
                pool.add(token, parent, base * min(prob, 1.0))
        if depth + 1 == max_depth:
            break
        best = [i for i in pool.top(budget) if i >= first_new]
        frontier = sorted(sorted(best, key=lambda i: (-pool.scores[i], i))[:width])
        if not frontier or sum(pool.scores[i] for i in frontier) < min_gain:
            break
    return pool, pool.top(budget)


def attention_mask(
    parents: Sequence[int], past_len: int, rows: Optional[Sequence[int]] = None, device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Boolean mask, True = may attend, shaped (len(rows), past_len + len(parents)).
    Every node sees the whole past, itself and its ancestors; siblings are invisible.
    """
    n = len(parents)
    rows = range(n) if rows is None else rows
    mask = torch.zeros(len(rows), past_len + n, dtype=torch.bool)
    mask[:, :past_len] = True
    for r, node in enumerate(rows):
        while node >= 0:
            mask[r, past_len + node] = True
            node = parents[node]
    return mask.to(device)
