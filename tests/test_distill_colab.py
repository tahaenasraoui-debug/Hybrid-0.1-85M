"""Tests for Google Colab distillation pipeline, full-vocab KL fixes, and notebook validity."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from config import ModelConfig
from model import SmallLLM
import scripts.distill as distill_module
import scripts.distill_colab as distill_colab


class _MockChatTokenizer:
    """Minimal deterministic tokenizer supporting Qwen-style chat formatting."""

    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=False):
        parts = []
        for msg in messages:
            parts.append(f"<{msg['role']}>{msg['content']}</{msg['role']}>")
        if add_generation_prompt:
            parts.append("<assistant>")
        text = "".join(parts)
        return text if not tokenize else self.encode(text)

    def encode(self, text, add_special_tokens=False):
        # Map characters into ids [3..31] so padding id=0 and eos=2 stay distinct.
        return [3 + (ord(ch) % 29) for ch in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(65 + (i % 26)) for i in ids)


def test_distill_forward_kl_penalizes_off_topk_logits_and_masks():
    torch.manual_seed(0)
    # 1 position, vocab_size=8, top_k=2 -> indices outside top-2 (e.g. 5..7) must get non-zero grad
    target_logits = torch.tensor([[[10.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])
    draft_logits = torch.zeros(1, 1, 8, requires_grad=True)

    loss = distill_module.compute_distillation_loss(
        draft_logits, target_logits, loss_type="forward_kl", temperature=1.0, top_k=2
    )
    loss.backward()

    grad = draft_logits.grad
    assert grad is not None
    # Off-top-k indices (2..7) must have positive gradient (pushing down erroneous mass)
    assert torch.all(grad[0, 0, 2:] > 0.0)

    # Spiking an off-top-k logit must increase loss
    draft_spiked = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 12.0, 0.0, 0.0]]])
    draft_clean = torch.zeros(1, 1, 8)
    loss_clean = distill_module.compute_distillation_loss(
        draft_clean, target_logits, loss_type="forward_kl", temperature=1.0, top_k=2
    )
    loss_spiked = distill_module.compute_distillation_loss(
        draft_spiked, target_logits, loss_type="forward_kl", temperature=1.0, top_k=2
    )
    assert loss_spiked > loss_clean

    # Loss mask excludes masked positions completely
    masked_draft = torch.randn(1, 3, 8, requires_grad=True)
    masked_target = torch.randn(1, 3, 8)
    loss_mask = torch.tensor([[0.0, 1.0, 0.0]])
    masked_loss = distill_module.compute_distillation_loss(
        masked_draft, masked_target, loss_type="forward_kl", top_k=3, loss_mask=loss_mask
    )
    masked_loss.backward()
    assert torch.allclose(masked_draft.grad[0, 0], torch.zeros(8))
    assert torch.allclose(masked_draft.grad[0, 2], torch.zeros(8))
    assert masked_draft.grad[0, 1].abs().sum() > 0.0


def test_full_vocab_kd_loss_grads_mask_and_temperatures():
    torch.manual_seed(7)
    vocab_size = 12
    draft_logits = torch.randn(2, 4, vocab_size, requires_grad=True)
    teacher_full = torch.tensor([10.0, 9.0, 8.0] + [-5.0] * (vocab_size - 3))
    top_target_logits = teacher_full[:3].view(1, 1, 3).expand(2, 4, 3).clone()
    top_target_indices = torch.tensor([0, 1, 2]).view(1, 1, 3).expand(2, 4, 3).clone()
    labels = torch.tensor([[0, 1, 2, -100], [1, 2, 0, -100]], dtype=torch.long)
    loss_mask = torch.tensor([[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0]])

    loss_t1, metrics_t1 = distill_colab.compute_full_vocab_kd_loss(
        draft_logits=draft_logits,
        top_target_logits=top_target_logits,
        top_target_indices=top_target_indices,
        labels=labels,
        loss_mask=loss_mask,
        temperature=1.0,
        ce_weight=0.2,
    )
    assert torch.isfinite(loss_t1)
    assert metrics_t1["active_tokens"] == 4
    loss_t1.backward()

    grad = draft_logits.grad
    assert grad is not None
    # Masked positions have zero gradient
    assert torch.allclose(grad[0, 0], torch.zeros(vocab_size))
    assert torch.allclose(grad[0, 3], torch.zeros(vocab_size))
    assert torch.allclose(grad[1, 1], torch.zeros(vocab_size))
    # Unmasked positions propagate gradient to off-top-k indices (3..11)
    assert grad[0, 1, 3:].abs().sum() > 0.0

    # Higher temperature path (general CE branch) + top1_agree check
    draft_exact = torch.full((1, 1, vocab_size), -10.0)
    draft_exact[0, 0, 0] = 10.0
    loss_t15, metrics_t15 = distill_colab.compute_full_vocab_kd_loss(
        draft_logits=draft_exact,
        top_target_logits=top_target_logits[:1, :1, :],
        top_target_indices=top_target_indices[:1, :1, :],
        labels=torch.tensor([[0]]),
        loss_mask=torch.tensor([[1.0]]),
        temperature=1.5,
        ce_weight=0.1,
    )
    assert torch.isfinite(loss_t15)
    assert metrics_t15["top1_agree"] == pytest.approx(1.0)

    # Spike off-top-k logit raises loss
    draft_bad = draft_exact.clone()
    draft_bad[0, 0, 9] = 20.0
    loss_bad, _ = distill_colab.compute_full_vocab_kd_loss(
        draft_logits=draft_bad,
        top_target_logits=top_target_logits[:1, :1, :],
        top_target_indices=top_target_indices[:1, :1, :],
        labels=torch.tensor([[0]]),
        loss_mask=torch.tensor([[1.0]]),
        temperature=1.0,
        ce_weight=0.1,
    )
    assert loss_bad > loss_t15


def test_format_and_mask_conversation_boundaries_and_fallback():
    tok = _MockChatTokenizer()
    messages = [
        {"role": "user", "content": "Hello world, explain gravity."},
        {"role": "assistant", "content": "Gravity attracts mass together."},
    ]
    item = distill_colab.format_and_mask_conversation(
        messages, tok, max_seq_len=256, assistant_only=True
    )
    assert item is not None
    input_ids, labels, loss_mask = item
    assert input_ids.shape == labels.shape == loss_mask.shape

    prefix_len = len(tok.encode(tok.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True)))
    # Prompt region before assistant turn must be masked out
    assert torch.all(loss_mask[: prefix_len - 1] == 0.0)
    # Assistant completion tokens must be active
    assert torch.all(loss_mask[prefix_len - 1 :] == 1.0)

    # When truncation cuts off the assistant message, fallback activates all tokens
    long_prompt = [{"role": "user", "content": "A" * 80}, {"role": "assistant", "content": "B" * 20}]
    truncated = distill_colab.format_and_mask_conversation(
        long_prompt, tok, max_seq_len=40, assistant_only=True
    )
    assert truncated is not None
    _, _, fallback_mask = truncated
    assert torch.all(fallback_mask == 1.0)


def test_detect_gpu_profile_matrix():
    t4_small = distill_colab.detect_gpu_profile(
        "Qwen/Qwen2.5-1.5B-Instruct", has_cuda=True, vram_gb=15.0, bf16_supported=False, device_name="Tesla T4"
    )
    assert t4_small["precision"] == "float16"
    assert t4_small["use_4bit"] is False
    assert (t4_small["batch_size"], t4_small["grad_accum"], t4_small["seq_len"]) == (2, 16, 512)

    t4_7b = distill_colab.detect_gpu_profile(
        "Qwen/Qwen2.5-7B-Instruct", has_cuda=True, vram_gb=15.0, bf16_supported=False, device_name="Tesla T4"
    )
    assert t4_7b["use_4bit"] is True

    l4_3b = distill_colab.detect_gpu_profile(
        "Qwen/Qwen2.5-3B-Instruct", has_cuda=True, vram_gb=22.5, bf16_supported=True, device_name="NVIDIA L4"
    )
    assert l4_3b["precision"] == "bfloat16"
    assert l4_3b["use_4bit"] is False
    assert (l4_3b["batch_size"], l4_3b["grad_accum"], l4_3b["seq_len"]) == (4, 8, 512)

    a100_7b = distill_colab.detect_gpu_profile(
        "Qwen/Qwen2.5-7B-Instruct", has_cuda=True, vram_gb=40.0, bf16_supported=True, device_name="A100"
    )
    assert a100_7b["precision"] == "bfloat16"
    assert a100_7b["use_4bit"] is False
    assert (a100_7b["batch_size"], a100_7b["grad_accum"], a100_7b["seq_len"]) == (8, 4, 512)

    cpu_prof = distill_colab.detect_gpu_profile("Qwen/Qwen2.5-0.5B-Instruct", has_cuda=False)
    assert cpu_prof["device"] == "cpu"
    assert cpu_prof["precision"] == "float32"
    assert cpu_prof["use_4bit"] is False


def test_distill_colab_end_to_end_and_resume(monkeypatch, tmp_path):
    tiny_cfg = ModelConfig(
        vocab_size=32,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        hidden_dim=32,
        max_seq_len=128,
        tie_embeddings=True,
    )

    class _DummyTeacher(nn.Module):
        def __init__(self, vocab_size: int):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, 8)
            self.proj = nn.Linear(8, vocab_size)
            self.config = SimpleNamespace(max_position_embeddings=128, eos_token_id=2)

        def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False):
            logits = self.proj(self.emb(input_ids))
            new_cache = None
            if use_cache:
                prev_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0
                total_len = prev_len + input_ids.shape[1]
                k = torch.zeros(input_ids.shape[0], 1, total_len, 4)
                v = torch.zeros(input_ids.shape[0], 1, total_len, 4)
                new_cache = ((k, v),)
            return SimpleNamespace(logits=logits, past_key_values=new_cache)

    data_file = tmp_path / "train.jsonl"
    samples = [
        {"instruction": f"Explain topic {i} clearly.", "response": f"Topic {i} works via clear simple steps."}
        for i in range(6)
    ]
    data_file.write_text("\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8")

    out_dir = tmp_path / "ckpt_run"
    monkeypatch.setattr(distill_colab, "get_qwen_85m_config", lambda: tiny_cfg)
    monkeypatch.setattr(distill_colab, "SmallLLM", SmallLLM)
    monkeypatch.setattr(distill_colab, "get_compatible_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        distill_colab,
        "_load_teacher_and_tokenizer",
        lambda _name, _profile: (_DummyTeacher(tiny_cfg.vocab_size), _MockChatTokenizer()),
    )

    # First run: 2 steps with periodic save and speculative eval
    final_ckpt = distill_colab.distill_colab(
        target_name="dummy-1.5b",
        output_dir=str(out_dir),
        init_from_hf="",
        resume=False,
        dataset_name="local",
        data_path=str(data_file),
        max_steps=2,
        batch_size=2,
        grad_accum=1,
        seq_len=64,
        top_k=8,
        save_every=2,
        eval_every=2,
        log_every=1,
    )

    assert os.path.exists(final_ckpt)
    assert os.path.exists(out_dir / "latest_draft.pt")
    assert os.path.exists(out_dir / "best_draft_85m.pt")
    assert os.path.exists(out_dir / "training_state.pt")

    # Verify weights_only=True compatibility
    loaded = torch.load(final_ckpt, map_location="cpu", weights_only=True)
    assert loaded["step"] == 2
    assert "model_state_dict" in loaded
    assert loaded["config_dict"]["vocab_size"] == tiny_cfg.vocab_size

    # Pretend the first session found a much better model: the resumed one must not replace it.
    state = torch.load(out_dir / "training_state.pt", weights_only=True)
    state["best_spec_alpha"] = 2.0
    torch.save(state, out_dir / "training_state.pt")
    best_before = (out_dir / "best_draft_85m.pt").read_bytes()
    seeds = []
    real_stream = distill_colab.ColabKDStreamDataset
    monkeypatch.setattr(
        distill_colab, "ColabKDStreamDataset", lambda *a, **k: seeds.append(k["seed"]) or real_stream(*a, **k)
    )

    # Resume for 2 more steps (to step 4)
    resumed_ckpt = distill_colab.distill_colab(
        target_name="dummy-1.5b",
        output_dir=str(out_dir),
        init_from_hf="",
        resume=True,
        dataset_name="local",
        data_path=str(data_file),
        max_steps=4,
        batch_size=2,
        grad_accum=1,
        seq_len=64,
        top_k=8,
        save_every=2,
        eval_every=2,
        log_every=1,
    )
    loaded_resumed = torch.load(resumed_ckpt, map_location="cpu", weights_only=True)
    assert loaded_resumed["step"] == 4
    assert (out_dir / "best_draft_85m.pt").read_bytes() == best_before
    assert seeds == [42 + 2]  # the default seed plus the steps already done: new rows, not the same again

    metrics_lines = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_steps = [m["step"] for m in metrics_lines if m["type"] == "train"]
    eval_steps = [m["step"] for m in metrics_lines if m["type"] == "eval"]
    assert train_steps == [1, 2, 3, 4]
    assert eval_steps == [2, 4]


def test_colab_notebook_structure():
    nb_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "notebooks",
        "train_hybrid_85m_colab.ipynb",
    )
    assert os.path.exists(nb_path)
    nb = json.loads(open(nb_path, "r", encoding="utf-8").read())
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8

    cell_types = [c["cell_type"] for c in nb["cells"]]
    assert "markdown" in cell_types
    assert "code" in cell_types

    all_source = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "scripts/distill_colab.py" in all_source
    assert "Tahary/Hybrid-0.1-85M" in all_source
    assert "benchmarks/run_bench.py" in all_source
    assert "scripts/upload_to_hf.py" in all_source
