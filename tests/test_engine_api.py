"""Input checks, stop tokens, streaming, seeds and a real Hugging Face target, without downloads."""

import math
import pickle

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from config import ModelConfig
from model import SmallLLM
from speculative.cache_manager import KVCacheManager
from speculative.engine import SpeculativeEngine, TreeConfig
from speculative.loading import load_checkpoint
from speculative.sampling import draw, logits_to_probs
from tests.test_target_passes import _draft, _engine, _greedy, _model, randomize
from tokenizer import ByteTokenizer

DRAFTING = [{"k": 0}, {"k": 3}, {"tree": TreeConfig(budget=12, max_depth=3)}]


@pytest.fixture(scope="module", params=["sdpa", "eager"])
def qwen(request):
    """A randomly initialised Qwen2, the same code path as the real target."""
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        eos_token_id=None,
        bos_token_id=None,
        attn_implementation=request.param,
    )
    return Qwen2ForCausalLM(config).eval()


def _hf_engine(qwen, draft, pad=0):
    return SpeculativeEngine(qwen, draft, ByteTokenizer(64), target_pad_to=pad)


@pytest.mark.parametrize("options", DRAFTING)
@pytest.mark.parametrize("pad", [0, 16])
@pytest.mark.parametrize("prompt", [[5], [5, 9, 11, 2, 7]])
def test_hugging_face_target_matches_generate(qwen, options, pad, prompt):
    expected = qwen.generate(torch.tensor([prompt]), max_new_tokens=30, do_sample=False, pad_token_id=0)
    out = _hf_engine(qwen, _model(1), pad).generate(prompt, max_new_tokens=30, **options)
    assert out["generated_ids"] == expected[0, len(prompt) :].tolist()


def test_hugging_face_draft_accepts_its_own_tree(qwen):
    """Draft and target are the same model, so the target's choice is always the top node."""
    config = TreeConfig(budget=30, max_depth=3, branch=2, width=8, min_gain=0.0)
    out = _hf_engine(qwen, qwen).generate([5, 9], max_new_tokens=21, tree=config)
    expected = qwen.generate(torch.tensor([[5, 9]]), max_new_tokens=21, do_sample=False, pad_token_id=0)
    assert out["generated_ids"] == expected[0, 2:].tolist()
    assert out["target_forward_passes"] == 6  # 1 + 5 rounds of 3 accepted + 1


@pytest.mark.parametrize("options", [*DRAFTING, {"k": 1}])
def test_sampling_follows_the_target_distribution(options):
    """
    Chi-square test of the first three tokens against the target's exact probabilities.
    Four tokens are requested so that tokens two and three come from drafting rounds. With k=3
    both can be accepted drafts or replacements; with k=1 the third is the target's bonus token.
    """
    cfg = ModelConfig(
        vocab_size=4, d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, hidden_dim=16, max_seq_len=16, tie_embeddings=False
    )
    target, draft = (randomize(SmallLLM(cfg), seed, std=0.4) for seed in (0, 1))
    engine = SpeculativeEngine(target, draft, ByteTokenizer(4))
    engine.eos_token_id = None
    prefixes = torch.cartesian_prod(torch.tensor([1]), *[torch.arange(4)] * 3)
    with torch.no_grad():
        probs = target(prefixes)[0].double().softmax(-1)
    joint = torch.stack([probs[range(64), i, prefixes[:, i + 1]] for i in range(3)]).prod(0)

    n = 2500
    counts = torch.zeros(64, dtype=torch.double)
    for seed in range(n):
        a, b, c, _ = engine.generate([1], max_new_tokens=4, temperature=1.0, seed=seed, **options)["generated_ids"]
        counts[16 * a + 4 * b + c] += 1
    common = joint * n >= 5  # the usual validity rule; pool the rest into one cell
    observed = torch.cat([counts[common], counts[~common].sum()[None]])
    expected = torch.cat([joint[common], joint[~common].sum()[None]]) * n
    dof = len(observed) - 1
    chi2 = ((observed - expected) ** 2 / expected.clamp_min(1e-9)).sum().item()
    # Wilson-Hilferty: 4.5 standard deviations, so a correct sampler fails about once in 300,000 runs.
    limit = dof * (1 - 2 / (9 * dof) + 4.5 * math.sqrt(2 / (9 * dof))) ** 3
    assert chi2 < limit


def test_draw_never_returns_a_zero_probability_token():
    probs = torch.tensor([0.0, 0.0, 0.3, 0.0, 0.7, 0.0])
    generator = torch.Generator().manual_seed(0)
    assert {draw(probs, generator) for _ in range(500)} == {2, 4}


@pytest.mark.parametrize("options", DRAFTING)
def test_any_of_several_stop_tokens_ends_generation(options):
    target = _model(0)
    plain = _greedy(target, [1, 2, 3], 20)
    engine = _engine(target, _draft("close"))
    engine.eos_token_id = [plain[9], plain[6]]
    stop = min(plain.index(plain[9]), plain.index(plain[6]))
    assert engine.generate([1, 2, 3], max_new_tokens=20, **options)["generated_ids"] == plain[: stop + 1]


def test_stop_tokens_come_from_the_tokenizer_and_the_generation_config(qwen):
    tokenizer = ByteTokenizer(64)
    tokenizer.eos_token_id = 2
    qwen.generation_config.eos_token_id = [2, 7]
    try:
        assert SpeculativeEngine(qwen, _model(1), tokenizer).eos_token_id == [2, 7]
    finally:
        qwen.generation_config.eos_token_id = None


@pytest.mark.parametrize("options", DRAFTING)
def test_streaming_delivers_every_token_once_and_in_order(options):
    chunks = []
    out = _engine(_model(0), _draft("close")).generate([1, 2], max_new_tokens=20, on_tokens=chunks.append, **options)
    assert [t for chunk in chunks for t in chunk] == out["generated_ids"]
    assert all(chunks)


@pytest.mark.parametrize("options", DRAFTING)
def test_same_seed_same_text_and_global_random_state_is_untouched(options):
    engine = _engine(_model(0), _model(1))
    state = torch.get_rng_state()
    runs = [engine.generate([1, 2], max_new_tokens=20, temperature=1.0, seed=s, **options) for s in (3, 3, 4)]
    assert runs[0]["generated_ids"] == runs[1]["generated_ids"] != runs[2]["generated_ids"]
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize(
    ("prompt", "options", "message"),
    [
        ([], {}, "at least one token"),
        ([1] * 40, {}, "context holds 32"),
        ([1], {"k": -1}, "k must be"),
        ([1], {"max_new_tokens": -1}, "max_new_tokens"),
        ([1], {"temperature": -0.5}, "temperature"),
        ([1], {"temperature": math.nan}, "temperature"),
        ([1], {"temperature": 1.0, "top_p": 1.5}, "top_p"),
    ],
)
def test_bad_input_is_rejected_with_a_clear_message(prompt, options, message):
    with pytest.raises(ValueError, match=message):
        _engine(_model(0, 32), _model(1, 32)).generate(prompt, **options)


def test_model_rejects_positions_outside_its_context():
    with pytest.raises(ValueError, match="context"):
        _model(0, 32)(torch.tensor([[1] * 33]))


def test_cache_helpers_reject_misuse():
    cache = ((torch.zeros(1, 1, 4, 2), torch.zeros(1, 1, 4, 2)),)
    with pytest.raises(ValueError):
        KVCacheManager.truncate_cache(cache, -1)
    with pytest.raises(ValueError):
        KVCacheManager.select(cache, 3, [0, 1])
    with pytest.raises(TypeError):
        KVCacheManager.get_seq_len(object())


def test_checkpoint_loading_never_runs_code(tmp_path):
    marker = tmp_path / "ran"

    class Payload:
        def __reduce__(self):
            return (open, (str(marker), "w"))

    path = tmp_path / "evil.pt"
    torch.save({"model_state_dict": Payload()}, path)
    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(str(path))
    assert not marker.exists()


def test_checkpoint_loading_accepts_every_format_the_scripts_write(tmp_path):
    model = _model(0)
    for name, content in {
        "bare": model.state_dict(),
        "with config": {"model_state_dict": model.state_dict(), "config": model.config, "step": 3},
    }.items():
        path = tmp_path / f"{name}.pt"
        torch.save(content, path)
        assert set(load_checkpoint(str(path))["model_state_dict"]) == set(model.state_dict())


def test_confidence_threshold_stops_drafting_after_the_first_token():
    engine = _engine(_model(0), _draft("close"))
    expected = engine.generate([1, 2], max_new_tokens=20, k=0)["generated_ids"]
    out = engine.generate([1, 2], max_new_tokens=20, k=4, confidence_threshold=1.01)  # never confident enough
    assert out["generated_ids"] == expected
    assert out["num_drafted"] == out["num_speculative_rounds"] > 0


def test_a_random_number_of_zero_still_draws_a_possible_token(monkeypatch):
    monkeypatch.setattr(torch, "rand", lambda *shape, **_kwargs: torch.zeros(*shape))
    assert draw(torch.tensor([0.0, 0.0, 0.3, 0.7])) == 2


def test_low_temperature_approaches_greedy_and_high_temperature_flattens():
    logits = torch.tensor([1.0, 2.0, 4.0])
    assert logits_to_probs(logits, 0.01, 1.0).argmax() == 2 and logits_to_probs(logits, 0.01, 1.0).max() > 0.999
    assert torch.allclose(logits_to_probs(logits, 2.0, 1.0), (logits / 2).softmax(-1))


@pytest.mark.parametrize("options", DRAFTING)
@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("sizes", [(72, 64), (64, 72)])
def test_vocabularies_padded_to_different_sizes(options, temperature, sizes):
    """Qwen2.5-7B pads its vocabulary to 152,064 entries, the draft model to 151,936."""

    def build(vocab_size, seed):
        cfg = ModelConfig(vocab_size, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, hidden_dim=64, max_seq_len=64)
        model = randomize(SmallLLM(cfg), seed)
        # Entries beyond the shared 64 are padding: a trained target never picks them.
        if seed == 0:
            model.register_forward_hook(lambda _m, _a, out: (out[0].index_fill(-1, torch.arange(64, vocab_size), -1e4), *out[1:]))
        return model

    engine = _engine(build(sizes[0], 0), build(sizes[1], 1))
    out = engine.generate([1, 2], max_new_tokens=30, temperature=temperature, seed=0, **options)
    assert out["num_generated"] == 30
    if temperature == 0.0:
        assert out["generated_ids"] == engine.generate([1, 2], max_new_tokens=30, k=0)["generated_ids"]
