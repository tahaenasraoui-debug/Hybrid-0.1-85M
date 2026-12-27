"""
Tests for the single-target-pass loop and for target_pad_to.
"""

import pytest
import torch

from config import ModelConfig
from model import SmallLLM
from speculative.engine import SpeculativeEngine
from tokenizer import ByteTokenizer


def randomize(model: SmallLLM, seed: int, std: float = 0.5) -> SmallLLM:
    """
    Weights large enough for varied text. With the default initialisation and tied embeddings
    a random model repeats one token forever, and then almost any decoding bug goes unnoticed.
    """
    torch.manual_seed(seed)
    for p in model.parameters():
        if p.dim() == 2:
            torch.nn.init.normal_(p, std=std)
    return model.eval()


def _model(seed: int, max_seq_len: int = 256, noise: float = 0.0) -> SmallLLM:
    """noise > 0 perturbs the weights, giving a draft that agrees with the target only sometimes."""
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=64,
        max_seq_len=max_seq_len,
        tie_embeddings=False,
    )
    model = randomize(SmallLLM(cfg), seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(noise * torch.randn_like(p))
    return model


# A perfect draft, one that is sometimes right, and one that is unrelated.
DRAFTS = {"perfect": (0, 0.0), "close": (0, 0.03), "unrelated": (1, 0.0)}


def _draft(kind: str, max_seq_len: int = 256) -> SmallLLM:
    seed, noise = DRAFTS[kind]
    return _model(seed, max_seq_len, noise)


def _greedy(model: SmallLLM, prompt: list, max_new_tokens: int) -> list:
    seq = list(prompt)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            seq.append(int(model(torch.tensor([seq]))[0][0, -1].argmax()))
    return seq[len(prompt):]


def _engine(target, draft, **kwargs) -> SpeculativeEngine:
    tokenizer = ByteTokenizer(vocab_size=64)
    tokenizer.eos_token_id = None
    engine = SpeculativeEngine(target, draft, tokenizer, device="cpu", **kwargs)
    engine.eos_token_id = None
    return engine


def _record_target_calls(target: SmallLLM) -> list:
    lengths: list = []
    target.register_forward_pre_hook(lambda _m, args: lengths.append(args[0].shape[1]))
    return lengths


def test_the_test_models_are_worth_testing_with():
    text = _greedy(_model(0), [1, 2, 3], 40)
    assert len(set(text)) > 15
    res = _engine(_model(0), _draft("close")).generate([1, 2, 3], max_new_tokens=60, k=4)
    assert 0.2 < res["acceptance_rate"] < 0.9


def test_one_target_pass_per_round_when_every_draft_is_accepted():
    # Same weights, separate modules: every draft is accepted.
    target, draft = _model(0), _model(0)
    calls = _record_target_calls(target)
    res = _engine(target, draft).generate([1, 2, 3], max_new_tokens=41, k=4)

    # 1 token from prefill, then 8 rounds of 4 drafts + 1 bonus token.
    assert res["num_generated"] == 41
    assert res["acceptance_rate"] == 1.0
    assert calls == [3] + [5] * 8
    assert res["target_forward_passes"] == len(calls)


def test_bad_draft_never_costs_more_target_passes_than_plain_decoding():
    target, draft = _model(0), _model(1)
    # A draft that always proposes a token the target never picks.
    never_picked = (set(range(64)) - set(_greedy(target, [1, 2, 3], 30))).pop()

    def force_bad_token(_module, _args, output):
        logits = torch.zeros_like(output[0])
        logits[..., never_picked] = 100.0
        return (logits, *output[1:])

    draft.register_forward_hook(force_bad_token)
    calls = _record_target_calls(target)
    res = _engine(target, draft).generate([1, 2, 3], max_new_tokens=30, k=4)

    assert res["num_accepted"] == 0
    assert len(calls) == res["target_forward_passes"] == 30


@pytest.mark.parametrize("k", [0, 1, 2, 5])
@pytest.mark.parametrize("max_new_tokens", [0, 1, 2, 30])
@pytest.mark.parametrize("draft", DRAFTS)
@pytest.mark.parametrize("pad_to", [0, 16])
def test_greedy_output_matches_plain_decoding(k, max_new_tokens, draft, pad_to):
    target = _model(0)
    prompt = [5, 9, 11]
    expected = _greedy(target, prompt, max_new_tokens)
    engine = _engine(target, _draft(draft), target_pad_to=pad_to)
    assert engine.generate(prompt, max_new_tokens=max_new_tokens, k=k)["generated_ids"] == expected


def test_padding_reaches_target_and_respects_context_limit():
    target = _model(0, max_seq_len=24)
    prompt = [5, 9, 11]
    expected = _greedy(target, prompt, 21)
    calls = _record_target_calls(target)
    res = _engine(target, _model(1, max_seq_len=24), target_pad_to=16).generate(prompt, max_new_tokens=50, k=4)

    assert calls[:2] == [16, 16]
    assert calls[-1] < 16  # shrinks near the end instead of overflowing the context
    # Cache fills to 24 tokens, plus one last token that never needs caching.
    assert len(res["generated_ids"]) == 22
    assert res["generated_ids"][:21] == expected


def test_eos_inside_accepted_draft_stops_generation():
    target = _model(0)
    plain = _greedy(target, [1, 2, 3], 20)
    engine = _engine(target, _model(0))
    eos = plain[7]
    engine.eos_token_id = eos
    out = engine.generate([1, 2, 3], max_new_tokens=20, k=4)["generated_ids"]
    assert out == plain[: plain.index(eos) + 1]


def test_negative_padding_is_rejected():
    with pytest.raises(ValueError):
        _engine(_model(0), _model(1), target_pad_to=-1)
