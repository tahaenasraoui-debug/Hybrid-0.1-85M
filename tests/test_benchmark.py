"""Tests for the benchmark summary, prompt set and draft loading."""

import pytest
import torch

from benchmarks.prompts import BENCHMARK_PROMPTS
from benchmarks.run_bench import BASELINE, UNPACKED, baseline_drift, summarize
from speculative.loading import resolve_draft_checkpoint, unpack_weights


def _row(mode, prompt, tokens, seconds, drafted=0, accepted=0, rounds=0, identical=1):
    return {
        "mode": mode,
        "prompt": prompt,
        "tokens": tokens,
        "seconds": seconds,
        "drafted": drafted,
        "accepted": accepted,
        "rounds": rounds,
        "target_passes": 1,
        "identical": identical,
    }


def test_prompt_set_is_large_and_unique():
    assert len(BENCHMARK_PROMPTS) == len(set(BENCHMARK_PROMPTS)) == 40


def test_summary_compares_each_mode_on_the_prompts_it_ran():
    rows = [
        _row(BASELINE, 0, 10, 10.0),
        _row("speculative, k=4", 0, 10, 5.0, drafted=20, accepted=5, rounds=5),
        # A slow second prompt that only the baseline ran must not affect the speedup.
        _row(BASELINE, 1, 10, 90.0),
    ]
    line = summarize(rows).splitlines()[-1]
    assert "2.00x (2.00–2.00)" in line
    assert "1.00 | 1/1" in line


def test_summary_reports_mismatched_output():
    rows = [_row(BASELINE, 0, 10, 10.0), _row("speculative, k=4", 0, 10, 5.0, 4, 1, 1, identical=0)]
    assert "0/1" in summarize(rows)


def test_missing_checkpoint_is_an_error_not_random_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_draft_checkpoint(str(tmp_path / "missing.pt"))


def test_baseline_drift_exposes_a_session_that_slowed_down():
    steady = [_row(BASELINE, i, 100, 20.0 + i % 2) for i in range(8)]
    slowed = [_row(BASELINE, i, 100, 20.0 if i < 4 else 30.0) for i in range(8)]
    assert baseline_drift(steady) > 0.95
    assert baseline_drift(slowed) == pytest.approx(20 / 30)


def test_the_first_mode_is_the_baseline():
    rows = [_row(UNPACKED, 0, 10, 2.0), _row("speculative, tree", 0, 10, 4.0, drafted=31, accepted=5, rounds=5)]
    assert "0.50x (0.50–0.50)" in summarize(rows)
    assert baseline_drift(rows) == 1.0


def test_unpacked_layers_compute_the_same_as_bitsandbytes():
    bnb = pytest.importorskip("bitsandbytes")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    layer = bnb.nn.Linear4bit(128, 64, quant_type="nf4", compute_dtype=torch.float32)
    model = torch.nn.Sequential(layer, torch.nn.ReLU()).to(device)
    for width in (1, 3, 20):
        x = torch.randn(1, width, 128, device=device)
        layer.__dict__.pop("forward", None)
        expected = model(x)
        assert unpack_weights(model) == 1
        torch.testing.assert_close(model(x), expected, rtol=1e-4, atol=1e-4)
