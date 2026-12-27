"""Tree speculation: same output as plain decoding, for greedy and for seeded sampling."""

import pytest
import torch

from speculative.cache_manager import KVCacheManager
from speculative.engine import SpeculativeEngine, TreeConfig
from speculative.tree import TokenTree, attention_mask, grow_tree
from tests.test_target_passes import DRAFTS, _draft, _engine, _greedy, _model, _record_target_calls


def _reference(model, prompt, n, temperature, top_p, seed):
    """Plain decoding written without the engine's round logic or a KV cache."""
    from speculative.sampling import select_token

    gen, seq = torch.Generator().manual_seed(seed), list(prompt)
    with torch.no_grad():
        for _ in range(n):
            seq.append(select_token(model(torch.tensor([seq]))[0][0, -1], temperature, top_p, gen))
    return seq[len(prompt):]


@pytest.mark.parametrize("config", [TreeConfig(budget=1), TreeConfig(budget=7, max_depth=3), TreeConfig(budget=15, min_gain=0.0)])
@pytest.mark.parametrize("draft", DRAFTS)
@pytest.mark.parametrize("max_new_tokens", [0, 1, 2, 23])
def test_greedy_tree_matches_plain_decoding(config, draft, max_new_tokens):
    target = _model(0)
    engine = _engine(target, _draft(draft), target_pad_to=16)
    out = engine.generate([5, 9, 11], max_new_tokens=max_new_tokens, tree=config)
    assert out["generated_ids"] == _greedy(target, [5, 9, 11], max_new_tokens)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("top_p", [1.0, 0.8])
def test_sampled_tree_gives_the_same_text_as_plain_sampling_with_the_same_seed(seed, top_p):
    """Each emitted token uses one random number, whether or not the tree predicted it."""
    target = _model(0)
    engine = _engine(target, _draft("close"), target_pad_to=16)
    expected = _reference(target, [5, 9, 11], 24, 0.7, top_p, seed)
    config = TreeConfig(budget=15, min_gain=0.0)
    tree = engine.generate([5, 9, 11], max_new_tokens=24, temperature=0.7, top_p=top_p, seed=seed, tree=config)
    plain = engine.generate([5, 9, 11], max_new_tokens=24, temperature=0.7, top_p=top_p, seed=seed, k=0)
    assert tree["generated_ids"] == plain["generated_ids"] == expected
    assert tree["num_accepted"] > 0


def test_perfect_draft_accepts_a_full_path_every_round():
    target, draft = _model(0), _model(0)
    calls = _record_target_calls(target)
    config = TreeConfig(budget=40, max_depth=4, branch=2, width=8, min_gain=0.0)
    out = _engine(target, draft).generate([1, 2, 3], max_new_tokens=41, tree=config)
    assert out["generated_ids"] == _greedy(_model(0), [1, 2, 3], 41)
    # The tree holds every combination of the two best tokens, so the target's choice is always
    # there: 1 token from the prompt, then 8 rounds of 4 accepted + 1. Any slip in the draft's
    # positions, mask or cache makes it disagree with itself and costs extra passes.
    assert out["target_forward_passes"] == len(calls) == 9
    assert out["num_accepted"] == 32


def test_tree_respects_the_context_limit():
    target = _model(0, max_seq_len=24)
    engine = _engine(target, _model(1, max_seq_len=24), target_pad_to=16)
    out = engine.generate([5, 9, 11], max_new_tokens=50, tree=TreeConfig(min_gain=0.0))["generated_ids"]
    assert len(out) == 22
    assert out[:21] == _greedy(target, [5, 9, 11], 21)


def test_mask_shows_only_ancestors():
    #   0 -> 1 -> 3
    #   0 -> 2
    mask = attention_mask([-1, 0, 0, 1], past_len=2)
    assert mask.int().tolist() == [
        [1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 0, 1, 0],
        [1, 1, 1, 1, 0, 1],
    ]


def test_every_node_scores_like_its_own_sequence():
    model = _model(0)
    prompt = [3, 1, 4, 1, 5]
    tree = TokenTree()
    for token, parent in [(7, -1), (8, -1), (9, 0), (10, 0), (11, 2), (12, 1)]:
        tree.add(token, parent, 1.0)
    with torch.no_grad():
        _, _, cache = model(torch.tensor([prompt]), use_cache=True)
        logits, _, cache = model(
            torch.tensor([tree.tokens]),
            kv_caches=cache,
            use_cache=True,
            positions=torch.tensor([len(prompt) + len(tree.path(i)) - 1 for i in range(len(tree))]),
            attn_mask=attention_mask(tree.parents, len(prompt)),
        )
        for i in range(len(tree)):
            alone = model(torch.tensor([prompt + [tree.tokens[j] for j in tree.path(i)]]))[0][0, -1]
            assert torch.allclose(logits[0, i], alone, atol=1e-5)

        # Pull one branch out of the cache and continue from it.
        cache = KVCacheManager.select(cache, len(prompt), tree.path(4))
        after = model(torch.tensor([[13]]), kv_caches=cache, use_cache=True, start_pos=len(prompt) + 3)[0][0, -1]
        assert torch.allclose(after, model(torch.tensor([prompt + [7, 9, 11, 13]]))[0][0, -1], atol=1e-5)


def test_growth_keeps_the_most_likely_nodes_and_their_ancestors():
    def expand(pool, nodes):
        return [[1, 2]] * len(nodes), [[0.7, 0.2]] * len(nodes)

    pool, chosen = grow_tree(expand, budget=4, max_depth=4, width=4, min_gain=0.0)
    tree = pool.subset(chosen)
    # 0.7, 0.49, 0.343, 0.2401 beat the 0.2 alternative at the root.
    assert tree.tokens == [1, 1, 1, 1]
    assert tree.parents == [-1, 0, 1, 2]


def test_growth_stops_when_another_level_is_not_worth_a_draft_pass():
    calls = []

    def expand(pool, nodes):
        calls.append(nodes)
        return [[1, 2]] * len(nodes), [[0.2, 0.1]] * len(nodes)

    grow_tree(expand, budget=10, max_depth=5, width=4, min_gain=0.1)
    assert len(calls) == 2  # 0.3 is worth expanding, 0.3 * 0.3 = 0.09 is not


@pytest.mark.parametrize("kwargs", [{"budget": -1}, {"max_depth": 0}, {"width": 0}, {"branch": 0}])
def test_invalid_tree_config(kwargs):
    with pytest.raises(ValueError):
        TreeConfig(**kwargs)


def test_engine_is_exported():
    from src.speculative import SpeculativeEngine as legacy

    assert legacy is SpeculativeEngine


def test_growth_never_expands_an_empty_level():
    calls = []

    def expand(pool, nodes):
        calls.append(nodes)
        return [[1, 2]] * len(nodes), [[0.6, 0.4]] * len(nodes)

    # With room for one node, no node of the second level is ever kept, so there is no third.
    grow_tree(expand, budget=1, max_depth=5, width=4, min_gain=0.0)
    assert calls == [[-1], [0]]


def test_accepted_count_ends_at_the_stop_token():
    target = _model(0)
    plain = _greedy(target, [1, 2, 3], 20)
    engine = _engine(target, _model(0))
    config = TreeConfig(budget=40, max_depth=4, branch=2, width=8, min_gain=0.0)
    for stop in range(2, 9):
        engine.eos_token_id = plain[stop]
        out = engine.generate([1, 2, 3], max_new_tokens=20, tree=config)
        assert out["num_generated"] == plain.index(plain[stop]) + 1
        # Each target pass emits one token of its own on top of the accepted ones.
        assert out["num_generated"] == out["target_forward_passes"] + out["num_accepted"]


def test_default_tree_still_drafts_without_padding():
    out = _engine(_model(0), _model(0), target_pad_to=0).generate([1, 2, 3], max_new_tokens=30, tree=TreeConfig())
    assert out["num_accepted"] > 10
    assert out["generated_ids"] == _greedy(_model(0), [1, 2, 3], 30)
