"""The benchmark and chat programs, end to end, with tiny random models on CPU."""

import csv
import sys

import pytest

import benchmarks.run_bench as bench
import chat_speculative as chat
from tests.test_target_passes import _greedy, _model
from tokenizer import ByteTokenizer


class _ChatTokenizer(ByteTokenizer):
    eos_token_id = None

    def apply_chat_template(self, messages, **_kwargs):
        return [1 + len(m["content"]) % 50 for m in messages]


@pytest.fixture
def tiny(monkeypatch):
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_k: _ChatTokenizer(64))
    for module in (bench, chat):
        monkeypatch.setattr(module, "load_target", lambda *_a, **_k: _model(0))
        monkeypatch.setattr(module, "load_draft", lambda *_a, **_k: _model(1))
        monkeypatch.setattr(module, "get_compatible_device", lambda: "cpu")


def test_benchmark_writes_every_run_and_checks_outputs(tiny, monkeypatch, tmp_path, capsys):
    argv = ["run_bench.py", "--num_prompts", "3", "--max_tokens", "12", "--k_values", "2", "--unpadded_prompts", "1"]
    monkeypatch.setattr(sys, "argv", [*argv, "--out_dir", str(tmp_path)])
    bench.main()

    with open(tmp_path / "benchmark_runs.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["mode"] for r in rows if r["prompt"] == "0"] == [
        "plain", "speculative, k=2", "speculative, tree", "plain, no padding",
    ]  # fmt: skip
    assert len(rows) == 3 * 3 + 1
    assert all(r["identical"] == "1" and r["tokens"] == "12" for r in rows)
    assert all(int(r["target_passes"]) <= 12 for r in rows)
    table = (tmp_path / "benchmark_table.md").read_text()
    assert "padding 32" in table and "3/3" in table


def test_benchmark_counts_a_mismatch(tiny, monkeypatch, tmp_path):
    real = bench.SpeculativeEngine.generate

    def corrupt(self, prompt, **kwargs):
        out = real(self, prompt, **kwargs)
        if kwargs.get("tree"):
            out["generated_ids"] = [0, *out["generated_ids"][1:]]
        return out

    monkeypatch.setattr(bench.SpeculativeEngine, "generate", corrupt)
    monkeypatch.setattr(sys, "argv", ["x", "--num_prompts", "2", "--max_tokens", "6", "--k_values", "2", "--out_dir", str(tmp_path)])
    assert _greedy(_model(0), [1], 1) != [0]
    bench.main()
    table = (tmp_path / "benchmark_table.md").read_text().splitlines()
    assert "2/2" in next(line for line in table if "k=2" in line)
    assert "0/2" in next(line for line in table if "tree" in line)


def test_chat_keeps_history_until_reset(tiny, monkeypatch, capsys):
    seen = []
    real = _ChatTokenizer.apply_chat_template
    monkeypatch.setattr(
        _ChatTokenizer, "apply_chat_template", lambda self, m, **k: seen.append([x["role"] for x in m]) or real(self, m)
    )
    lines = iter(["hi", "more", "/reset", "again", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(lines))
    monkeypatch.setattr(sys, "argv", ["chat", "--max_tokens", "5"])
    chat.main()
    assert seen == [["user"], ["user", "assistant", "user"], ["user"]]
    assert "tokens per target pass" in capsys.readouterr().out


def test_stream_printer_never_prints_half_a_character(capsys):
    tokenizer = ByteTokenizer(300)
    ids = tokenizer.encode("aé🙂b", add_bos=False)
    printer = chat.StreamPrinter(tokenizer)
    shown = []
    for token in ids:
        printer([token])
        shown.append(capsys.readouterr().out)
    assert "".join(shown) == "aé🙂b"
    assert not any("\ufffd" in s for s in shown)


def test_stream_printer_shows_the_text_before_a_cut_off_character(capsys):
    tokenizer = ByteTokenizer(300)
    ids = tokenizer.encode("ok 🙂", add_bos=False)
    chat.StreamPrinter(tokenizer)(ids[:-1])
    assert capsys.readouterr().out == "ok "


def test_exclusive_gpu_repeats_a_prompt_that_shared_the_gpu(tiny, monkeypatch):
    engine = bench.SpeculativeEngine(_model(0), _model(1), _ChatTokenizer(64))
    jobs = [("plain", engine, {"k": 0}), ("speculative, k=2", engine, {"k": 2})]
    # Busy at first, then free, then another program appears during the first mode, then free for good.
    busy = iter([True, False, False, True] + [False] * 10)
    monkeypatch.setattr(bench, "gpu_is_shared", lambda: next(busy))
    waits = []
    monkeypatch.setattr(bench.time, "sleep", waits.append)
    results = bench.run_modes(jobs, [1, 2], True, max_new_tokens=4)
    assert list(results) == ["plain", "speculative, k=2"]
    assert not any(r["gpu_shared"] for r in results.values())
    assert waits.count(15) == 1  # subprocess also sleeps while it waits for nvidia-smi
    assert sum(1 for _ in busy) == 5  # 4 checks before the restart, then 1 + 2 per mode


def test_repeats_keep_the_fastest_run(tiny, monkeypatch, tmp_path):
    seconds = iter([3.0, 5.0, 4.0, 2.0])  # plain and tree, then tree and plain in the second round
    real = bench.run_modes

    def timed(jobs, *args, **kwargs):
        results = real(jobs, *args, **kwargs)
        for res in results.values():
            res["wall_time_s"] = next(seconds)
        return results

    monkeypatch.setattr(bench, "run_modes", timed)
    argv = ["run_bench.py", "--num_prompts", "1", "--max_tokens", "4", "--repeats", "2", "--k_values"]
    monkeypatch.setattr("sys.argv", argv + ["--device", "cpu", "--out_dir", str(tmp_path)])
    bench.main()
    with open(tmp_path / "benchmark_runs.csv", newline="") as f:
        assert [float(row["seconds"]) for row in csv.DictReader(f)] == [2.0, 4.0]
