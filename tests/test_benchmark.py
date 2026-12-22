"""Tests for the benchmark summary, prompt set and draft loading."""

import pytest

from benchmarks.prompts import BENCHMARK_PROMPTS
from benchmarks.run_bench import BASELINE, summarize
from speculative.loading import resolve_draft_checkpoint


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
    assert "25.0%" in line
    assert "1.00 | 1/1" in line


def test_summary_reports_mismatched_output():
    rows = [_row(BASELINE, 0, 10, 10.0), _row("speculative, k=4", 0, 10, 5.0, 4, 1, 1, identical=0)]
    assert "0/1" in summarize(rows)


def test_missing_checkpoint_is_an_error_not_random_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_draft_checkpoint(str(tmp_path / "missing.pt"))
