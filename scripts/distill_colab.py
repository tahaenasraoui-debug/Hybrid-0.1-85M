#!/usr/bin/env python3
"""
Google Colab Knowledge Distillation Pipeline for Hybrid-0.1-85M.

Key improvements over local scripts/distill.py:
1. Full-vocabulary log_softmax normalization so off-top-k draft logits are penalized.
2. Combined Forward KL (teacher top-k) + ground-truth Cross-Entropy (weighted).
3. Assistant-only token loss masking with automatic fallback when truncated.
4. Auto-detected Colab GPU profile (T4 16GB / L4 24GB / A100 40-80GB / CPU).
5. Online streaming from Hugging Face datasets (ultrachat_200k, alpaca-cleaned, dolly-15k).
6. Atomic Google Drive checkpointing with seamless resume and weights_only=True safety.
7. Periodic in-loop speculative acceptance evaluation using SpeculativeEngine.
"""

import argparse
from dataclasses import asdict
import importlib.util
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import ModelConfig, TrainingConfig, get_qwen_85m_config
from model import SmallLLM
from speculative.engine import SpeculativeEngine
from speculative.loading import get_compatible_device, load_checkpoint
from train import configure_optimizers, get_lr

EVAL_PROMPTS = [
    "Write a Python function to check if a number is prime.",
    "Explain how photosynthesis works in two short sentences.",
    "Find the derivative of f(x) = 4*x^3 - 2*x + 7.",
    "Write an SQL query to count users grouped by country.",
]


def _parse_params_billions(model_name: str) -> float:
    match = re.search(r"(\d+(?:\.\d+)?)b", model_name, re.IGNORECASE)
    return float(match.group(1)) if match else 0.0


def detect_gpu_profile(
    target_name: str,
    load_in_4bit: str = "auto",
    batch_size: int = 0,
    grad_accum: int = 0,
    seq_len: int = 0,
    has_cuda: Optional[bool] = None,
    vram_gb: Optional[float] = None,
    bf16_supported: Optional[bool] = None,
    device_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Select precision, 4-bit quantization, and batch defaults for the active GPU/CPU."""
    if has_cuda is None:
        has_cuda = torch.cuda.is_available()

    if has_cuda:
        if vram_gb is None:
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
        if bf16_supported is None:
            bf16_supported = bool(torch.cuda.is_bf16_supported())
        if device_name is None:
            device_name = torch.cuda.get_device_name(0)
        device = "cuda"
        precision = "bfloat16" if bf16_supported else "float16"
    else:
        vram_gb = 0.0 if vram_gb is None else float(vram_gb)
        bf16_supported = False if bf16_supported is None else bool(bf16_supported)
        device_name = "CPU" if device_name is None else device_name
        device = "cpu"
        precision = "float32"

    params_b = _parse_params_billions(target_name)
    quant_mode = str(load_in_4bit).strip().lower()
    if device != "cuda":
        use_4bit = False
    elif quant_mode == "true":
        use_4bit = True
    elif quant_mode == "false":
        use_4bit = False
    else:
        use_4bit = (params_b >= 6.0 and vram_gb < 32.0) or (params_b >= 2.5 and vram_gb < 18.0)

    if vram_gb >= 36.0:
        auto_bs, auto_ga, auto_seq = 8, 4, 512
    elif vram_gb >= 20.0:
        auto_bs, auto_ga, auto_seq = 4, 8, 512
    elif vram_gb >= 12.0:
        auto_bs, auto_ga, auto_seq = 2, 16, 512
    else:
        auto_bs, auto_ga, auto_seq = 1, 16, 256

    has_bnb = importlib.util.find_spec("bitsandbytes") is not None
    use_8bit_adam = bool(device == "cuda" and vram_gb < 20.0 and has_bnb)

    return {
        "device": device,
        "device_name": device_name,
        "vram_gb": float(vram_gb),
        "precision": precision,
        "use_4bit": use_4bit,
        "batch_size": batch_size if batch_size > 0 else auto_bs,
        "grad_accum": grad_accum if grad_accum > 0 else auto_ga,
        "seq_len": seq_len if seq_len > 0 else auto_seq,
        "use_8bit_adam": use_8bit_adam,
    }


def _apply_chat_template(
    tokenizer: Any,
    messages: List[Dict[str, str]],
    add_generation_prompt: bool,
    enable_thinking: bool = False,
) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def format_and_mask_conversation(
    messages: List[Dict[str, str]],
    tokenizer: Any,
    max_seq_len: int = 512,
    assistant_only: bool = True,
    enable_thinking: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Format a chat turn list and produce (input_ids, labels, loss_mask)."""
    if not messages:
        return None

    full_text = _apply_chat_template(
        tokenizer, messages, add_generation_prompt=False, enable_thinking=enable_thinking
    )
    tokens = tokenizer.encode(full_text, add_special_tokens=False)[:max_seq_len]
    if len(tokens) < 8:
        return None

    input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
    labels = torch.tensor(tokens[1:], dtype=torch.long)
    seq_len = input_ids.numel()

    if not assistant_only:
        loss_mask = torch.ones(seq_len, dtype=torch.float32)
        return input_ids, labels, loss_mask

    loss_mask = torch.zeros(seq_len, dtype=torch.float32)
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        prefix_text = _apply_chat_template(
            tokenizer, messages[:i], add_generation_prompt=True, enable_thinking=enable_thinking
        )
        end_text = _apply_chat_template(
            tokenizer, messages[: i + 1], add_generation_prompt=False, enable_thinking=enable_thinking
        )
        prefix_len = len(tokenizer.encode(prefix_text, add_special_tokens=False))
        end_len = len(tokenizer.encode(end_text, add_special_tokens=False))
        start_pos = max(0, prefix_len - 1)
        stop_pos = min(seq_len, end_len - 1)
        if stop_pos > start_pos:
            loss_mask[start_pos:stop_pos] = 1.0

    if loss_mask.sum() < 4:
        loss_mask = torch.ones(seq_len, dtype=torch.float32)

    return input_ids, labels, loss_mask


def collate_kd_batch(
    batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    pad_id: int = 151643,
) -> Dict[str, torch.Tensor]:
    """Right-pad (input_ids, labels, loss_mask) tuples into a batch dict."""
    max_len = max(item[0].numel() for item in batch)
    bs = len(batch)
    input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    loss_mask = torch.zeros((bs, max_len), dtype=torch.float32)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)

    for i, (inp, lbl, mask) in enumerate(batch):
        n = inp.numel()
        input_ids[i, :n] = inp
        labels[i, :n] = lbl
        loss_mask[i, :n] = mask
        attention_mask[i, :n] = 1

    return {
        "input_ids": input_ids,
        "labels": labels,
        "loss_mask": loss_mask,
        "attention_mask": attention_mask,
    }


def compute_full_vocab_kd_loss(
    draft_logits: torch.Tensor,
    top_target_logits: torch.Tensor,
    top_target_indices: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor,
    temperature: float = 1.0,
    ce_weight: float = 0.1,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute full-vocab Forward KL (against teacher top-k) + optional CE loss.

    Full-vocab log_softmax on the draft ensures logits outside teacher top-k
    still receive negative probability-mass penalties.
    """
    vocab_size = draft_logits.size(-1)
    k = top_target_logits.size(-1)

    flat_draft = draft_logits.reshape(-1, vocab_size)
    flat_top_target = top_target_logits.reshape(-1, k)
    flat_top_idx = top_target_indices.reshape(-1, k)
    flat_labels = labels.reshape(-1)
    active = loss_mask.reshape(-1) > 0.5

    if active.sum() == 0:
        zero = draft_logits.sum() * 0.0
        return zero, {
            "loss": 0.0,
            "kl_loss": 0.0,
            "ce_loss": 0.0,
            "top1_agree": 0.0,
            "active_tokens": 0,
        }

    active_draft = flat_draft[active]
    active_top_target = flat_top_target[active]
    active_top_idx = flat_top_idx[active]
    active_labels = flat_labels[active]

    log_q_full = F.log_softmax(active_draft.float() / temperature, dim=-1)
    log_q_topk = torch.gather(log_q_full, -1, active_top_idx)

    top_target_f = active_top_target.float()
    p_target = F.softmax(top_target_f / temperature, dim=-1)
    log_p_target = F.log_softmax(top_target_f / temperature, dim=-1)
    kl_loss = (temperature**2) * (p_target * (log_p_target - log_q_topk)).sum(dim=-1).mean()

    if ce_weight > 0.0:
        lbl_mask = active_labels >= 0
        if lbl_mask.any():
            if abs(temperature - 1.0) < 1e-6:
                ce_loss = -log_q_full[lbl_mask].gather(
                    -1, active_labels[lbl_mask].unsqueeze(-1)
                ).squeeze(-1).mean()
            else:
                ce_loss = F.cross_entropy(active_draft.float()[lbl_mask], active_labels[lbl_mask])
        else:
            ce_loss = torch.zeros((), device=draft_logits.device, dtype=torch.float32)
    else:
        ce_loss = torch.zeros((), device=draft_logits.device, dtype=torch.float32)

    total_loss = (1.0 - ce_weight) * kl_loss + ce_weight * ce_loss

    with torch.no_grad():
        top1_agree = (active_draft.argmax(dim=-1) == active_top_idx[:, 0]).float().mean().item()

    metrics = {
        "loss": float(total_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "ce_loss": float(ce_loss.detach().item()),
        "top1_agree": float(top1_agree),
        "active_tokens": int(active_draft.size(0)),
    }
    return total_loss, metrics


def _row_to_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """Normalize a dataset record into a list of role/content message dicts."""
    if isinstance(row.get("messages"), list):
        msgs = []
        for m in row["messages"]:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            content = m.get("content")
            if role in ("system", "user", "assistant") and isinstance(content, str) and content.strip():
                msgs.append({"role": role, "content": content})
        has_user = any(m["role"] == "user" for m in msgs)
        has_assistant = any(m["role"] == "assistant" for m in msgs)
        return msgs if (has_user and has_assistant) else None

    inst = (row.get("instruction") or row.get("prompt") or "").strip()
    extra = (row.get("input") or row.get("context") or "").strip()
    resp = (row.get("output") or row.get("response") or row.get("completion") or "").strip()
    user_content = f"{inst}\n{extra}".strip() if extra else inst
    if user_content and resp:
        return [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": resp},
        ]
    return None


def _load_local_rows(data_path: Optional[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    paths: List[str] = []
    if data_path:
        paths.append(data_path)
    else:
        for default_name in ("dolly_15k.jsonl", "alpaca_52k.json"):
            candidate = os.path.join(PROJECT_ROOT, default_name)
            if os.path.exists(candidate):
                paths.append(candidate)

    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Local dataset file not found: {path}")
        if path.endswith(".jsonl"):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        elif path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    rows.extend(item for item in data if isinstance(item, dict))
    return rows


class ColabKDStreamDataset(IterableDataset):
    """Streaming/local conversational dataset emitting masked token sequences."""

    def __init__(
        self,
        tokenizer: Any,
        dataset_name: str = "ultrachat",
        data_path: Optional[str] = None,
        max_seq_len: int = 512,
        assistant_only: bool = True,
        enable_thinking: bool = False,
        seed: int = 42,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.dataset_name = dataset_name
        self.data_path = data_path
        self.max_seq_len = max_seq_len
        self.assistant_only = assistant_only
        self.enable_thinking = enable_thinking
        self.seed = seed

    def _iter_local(self) -> Iterable[Dict[str, Any]]:
        rows = _load_local_rows(self.data_path)
        if not rows:
            raise ValueError("No valid training samples found in local dataset.")
        epoch = 0
        while True:
            indices = list(range(len(rows)))
            random.Random(self.seed + epoch).shuffle(indices)
            for idx in indices:
                yield rows[idx]
            epoch += 1

    def _open_hf_stream(self, repo_id: str, split: str, epoch: int):
        from datasets import load_dataset

        ds = load_dataset(repo_id, split=split, streaming=True)
        return iter(ds.shuffle(seed=self.seed + epoch, buffer_size=2000))

    def _iter_hf_source(self, sources: List[Tuple[str, str, float]]) -> Iterable[Dict[str, Any]]:
        rng = random.Random(self.seed)
        epochs = [0 for _ in sources]
        weights = [w for _, _, w in sources]
        iters = [self._open_hf_stream(repo, split, 0) for repo, split, _ in sources]

        while True:
            idx = rng.choices(range(len(sources)), weights=weights, k=1)[0]
            try:
                yield next(iters[idx])
            except StopIteration:
                epochs[idx] += 1
                repo, split, _ = sources[idx]
                iters[idx] = self._open_hf_stream(repo, split, epochs[idx])
                yield next(iters[idx])

    def _iter_alpaca_dolly(self) -> Iterable[Dict[str, Any]]:
        try:
            yield from self._iter_hf_source([
                ("yahma/alpaca-cleaned", "train", 0.77),
                ("databricks/databricks-dolly-15k", "train", 0.23),
            ])
        except Exception:
            yield from self._iter_local()

    def _raw_row_stream(self) -> Iterable[Dict[str, Any]]:
        if self.dataset_name == "local":
            return self._iter_local()
        if self.dataset_name == "ultrachat":
            return self._iter_hf_source([("HuggingFaceH4/ultrachat_200k", "train_sft", 1.0)])
        if self.dataset_name == "alpaca_dolly":
            return self._iter_alpaca_dolly()
        if self.dataset_name == "mixed":
            return self._iter_hf_source([
                ("HuggingFaceH4/ultrachat_200k", "train_sft", 0.70),
                ("yahma/alpaca-cleaned", "train", 0.20),
                ("databricks/databricks-dolly-15k", "train", 0.10),
            ])
        raise ValueError(f"Unsupported dataset: {self.dataset_name}")

    def __iter__(self):
        for row in self._raw_row_stream():
            msgs = _row_to_messages(row)
            if msgs is None:
                continue
            item = format_and_mask_conversation(
                msgs,
                self.tokenizer,
                max_seq_len=self.max_seq_len,
                assistant_only=self.assistant_only,
                enable_thinking=self.enable_thinking,
            )
            if item is not None:
                yield item


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def strip_orig_mod_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    prefix = "_orig_mod."
    return {
        (k[len(prefix) :] if k.startswith(prefix) else k): v
        for k, v in state_dict.items()
    }


def save_checkpoint_atomic(payload: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _extract_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict):
        sd = ckpt
    else:
        raise ValueError("Unsupported checkpoint structure.")
    return strip_orig_mod_prefix(sd)


def _build_model_checkpoint_payload(
    draft_model: torch.nn.Module,
    draft_cfg: ModelConfig,
    step: int,
    metrics: Dict[str, float],
    target_name: str,
) -> Dict[str, Any]:
    raw_sd = unwrap_model(draft_model).state_dict()
    cpu_sd = {k: v.detach().cpu() for k, v in raw_sd.items()}
    return {
        "step": int(step),
        "model_state_dict": cpu_sd,
        "loss": float(metrics.get("loss", 0.0)),
        "kl_loss": float(metrics.get("kl_loss", 0.0)),
        "ce_loss": float(metrics.get("ce_loss", 0.0)),
        "top1_agree": float(metrics.get("top1_agree", 0.0)),
        "target_model": str(target_name),
        "config_dict": asdict(draft_cfg),
    }


def evaluate_speculative_acceptance(
    teacher: Any,
    draft_model: torch.nn.Module,
    tokenizer: Any,
    device: str,
    enable_thinking: bool = False,
    k: int = 4,
    max_new_tokens: int = 32,
) -> Dict[str, float]:
    """Run real greedy SpeculativeEngine evaluation over short calibration prompts."""
    raw_draft = unwrap_model(draft_model)
    was_training = raw_draft.training
    raw_draft.eval()
    try:
        engine = SpeculativeEngine(
            target_model=teacher,
            draft_model=raw_draft,
            tokenizer=tokenizer,
            device=device,
        )
        total_drafted = 0
        total_accepted = 0
        total_rounds = 0
        total_tokens = 0
        total_time = 0.0

        for prompt in EVAL_PROMPTS:
            formatted = _apply_chat_template(
                tokenizer,
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            res = engine.generate(
                prompt=formatted,
                max_new_tokens=max_new_tokens,
                k=k,
                temperature=0.0,
            )
            total_drafted += int(res["num_drafted"])
            total_accepted += int(res["num_accepted"])
            total_rounds += int(res["num_speculative_rounds"])
            total_tokens += int(res["num_generated"])
            total_time += float(res["wall_time_s"])

        return {
            "spec_alpha": float(total_accepted / max(1, total_drafted)),
            "spec_tau": float(total_accepted / max(1, total_rounds)),
            "spec_tok_s": float(total_tokens / max(1e-4, total_time)),
        }
    finally:
        if was_training:
            raw_draft.train()
            draft_model.train()


def _append_metric(metrics_path: str, record: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(metrics_path)), exist_ok=True)
    with open(metrics_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _load_teacher_and_tokenizer(target_name: str, profile: Dict[str, Any]):
    device = profile["device"]
    precision = profile["precision"]
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(precision, torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(target_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id or 151643

    if device == "cuda" and profile["use_4bit"]:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        teacher = AutoModelForCausalLM.from_pretrained(
            target_name,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
    else:
        teacher = AutoModelForCausalLM.from_pretrained(
            target_name,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device)

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher, tokenizer


def _init_draft_weights(
    draft_model: torch.nn.Module,
    output_dir: str,
    resume: bool,
    init_checkpoint: Optional[str],
    init_from_hf: str,
    init_filename: str,
) -> Tuple[int, Optional[Dict[str, Any]], float, int]:
    """Load resume, local, or Hugging Face starting weights."""
    latest_path = os.path.join(output_dir, "latest_draft.pt")
    state_path = os.path.join(output_dir, "training_state.pt")

    if resume and os.path.exists(latest_path):
        print(f"Resuming weights from: {latest_path}")
        ckpt = load_checkpoint(latest_path)
        unwrap_model(draft_model).load_state_dict(_extract_state_dict(ckpt))
        start_step = int(ckpt.get("step", 0))
        train_state = None
        best_agree = float(ckpt.get("top1_agree", 0.0))
        samples_seen = 0
        if os.path.exists(state_path):
            train_state = torch.load(state_path, map_location="cpu", weights_only=True)
            start_step = int(train_state.get("step", start_step))
            best_agree = float(train_state.get("best_agree", best_agree))
            samples_seen = int(train_state.get("samples_seen", 0))
        print(f"Resumed at step {start_step} (best_agree={best_agree:.4f})")
        return start_step, train_state, best_agree, samples_seen

    if init_checkpoint and os.path.exists(init_checkpoint):
        print(f"Initializing draft weights from local checkpoint: {init_checkpoint}")
        ckpt = load_checkpoint(init_checkpoint)
        unwrap_model(draft_model).load_state_dict(_extract_state_dict(ckpt))
        return 0, None, 0.0, 0

    if init_from_hf:
        from huggingface_hub import hf_hub_download

        print(f"Downloading initial draft weights from HF: {init_from_hf}/{init_filename}")
        hf_path = hf_hub_download(repo_id=init_from_hf, filename=init_filename)
        ckpt = load_checkpoint(hf_path)
        unwrap_model(draft_model).load_state_dict(_extract_state_dict(ckpt))
        return 0, None, 0.0, 0

    print("Initializing 85M draft model from random weights.")
    return 0, None, 0.0, 0


def distill_colab(
    target_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    output_dir: str = "./checkpoints_colab",
    init_from_hf: str = "Tahary/Hybrid-0.1-85M",
    init_filename: str = "final_trained_draft_85m.pt",
    init_checkpoint: Optional[str] = None,
    resume: bool = True,
    dataset_name: str = "ultrachat",
    data_path: Optional[str] = None,
    max_steps: int = 3000,
    batch_size: int = 0,
    grad_accum: int = 0,
    seq_len: int = 0,
    learning_rate: float = 2e-4,
    warmup_steps: int = 100,
    temperature: float = 1.0,
    ce_weight: float = 0.1,
    top_k: int = 64,
    load_in_4bit: str = "auto",
    assistant_only: bool = True,
    enable_thinking: bool = False,
    compile_draft: bool = False,
    save_every: int = 250,
    eval_every: int = 500,
    log_every: int = 25,
    max_minutes: float = 0.0,
    seed: int = 42,
) -> str:
    """Execute Colab-optimized Knowledge Distillation and return final checkpoint path."""
    os.makedirs(output_dir, exist_ok=True)
    torch.manual_seed(seed)

    has_cuda = get_compatible_device().type == "cuda"
    profile = detect_gpu_profile(
        target_name=target_name,
        load_in_4bit=load_in_4bit,
        batch_size=batch_size,
        grad_accum=grad_accum,
        seq_len=seq_len,
        has_cuda=has_cuda,
    )
    device = profile["device"]
    precision = profile["precision"]
    eff_bs = profile["batch_size"]
    eff_ga = profile["grad_accum"]
    eff_seq = profile["seq_len"]

    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(
        f"=== Hybrid-0.1-85M Colab KD ===\n"
        f"Device: {profile['device_name']} ({profile['vram_gb']:.1f} GB) | "
        f"Precision: {precision} | 4-bit Teacher: {profile['use_4bit']}\n"
        f"Target: {target_name} | Dataset: {dataset_name} | SeqLen: {eff_seq}\n"
        f"Batch: {eff_bs} x GradAccum {eff_ga} (eff={eff_bs * eff_ga}) | "
        f"Steps: {max_steps} | T={temperature} | CE={ce_weight}"
    )

    teacher, tokenizer = _load_teacher_and_tokenizer(target_name, profile)
    draft_cfg = get_qwen_85m_config()
    draft_model = SmallLLM(draft_cfg).to(device)

    start_step, train_state, best_agree, samples_seen = _init_draft_weights(
        draft_model=draft_model,
        output_dir=output_dir,
        resume=resume,
        init_checkpoint=init_checkpoint,
        init_from_hf=init_from_hf,
        init_filename=init_filename,
    )

    if compile_draft and hasattr(torch, "compile") and device == "cuda":
        draft_model = torch.compile(draft_model)

    draft_model.train()

    if profile["use_8bit_adam"]:
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(draft_model.parameters(), lr=learning_rate, weight_decay=0.01)
    else:
        optimizer = configure_optimizers(
            unwrap_model(draft_model), weight_decay=0.01, learning_rate=learning_rate
        )

    use_amp = device == "cuda" and precision in ("bfloat16", "float16")
    amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(precision, torch.float32)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    if train_state is not None:
        if train_state.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(train_state["optimizer_state_dict"])
        if train_state.get("scaler_state_dict") is not None and scaler.is_enabled():
            scaler.load_state_dict(train_state["scaler_state_dict"])

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None) or 151643

    dataset = ColabKDStreamDataset(
        tokenizer=tokenizer,
        dataset_name=dataset_name,
        data_path=data_path,
        max_seq_len=eff_seq,
        assistant_only=assistant_only,
        enable_thinking=enable_thinking,
        seed=seed + start_step,  # a resumed run continues with a new shuffle, not the same rows again
    )
    loader = DataLoader(
        dataset,
        batch_size=eff_bs,
        collate_fn=lambda b: collate_kd_batch(b, pad_id=pad_id),
    )
    data_iter = iter(loader)

    train_cfg = TrainingConfig(
        learning_rate=learning_rate,
        min_learning_rate=learning_rate * 0.1,
        warmup_steps=min(warmup_steps, max(1, max_steps // 10)),
        max_steps=max_steps,
    )

    metrics_path = os.path.join(output_dir, "metrics.jsonl")
    latest_path = os.path.join(output_dir, "latest_draft.pt")
    best_path = os.path.join(output_dir, "best_draft_85m.pt")
    final_path = os.path.join(output_dir, "final_trained_draft_85m.pt")
    state_path = os.path.join(output_dir, "training_state.pt")

    step = start_step
    # Restored so that the first evaluation after a resume cannot replace a better checkpoint.
    best_spec_alpha = -1.0 if train_state is None else float(train_state.get("best_spec_alpha", -1.0))
    last_metrics: Dict[str, float] = {"loss": 0.0, "kl_loss": 0.0, "ce_loss": 0.0, "top1_agree": 0.0}
    smooth_loss = 0.0
    smooth_kl = 0.0
    smooth_ce = 0.0
    smooth_agree = 0.0
    smooth_tokens = 0
    log_count = 0
    t_start = time.time()
    t_last = t_start
    max_seconds = max_minutes * 60.0 if max_minutes > 0 else 0.0

    def _save_all(target_ckpt: str, metrics_snapshot: Dict[str, float]) -> None:
        payload = _build_model_checkpoint_payload(draft_model, draft_cfg, step, metrics_snapshot, target_name)
        save_checkpoint_atomic(payload, target_ckpt)
        save_checkpoint_atomic(
            {
                "step": int(step),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
                "best_agree": float(best_agree),
                "best_spec_alpha": float(best_spec_alpha),
                "samples_seen": int(samples_seen),
            },
            state_path,
        )

    try:
        while step < max_steps:
            if max_seconds > 0 and (time.time() - t_start) >= max_seconds:
                print(f"Reached max_minutes ({max_minutes:.1f}m). Stopping cleanly at step {step}.")
                break

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_kl = 0.0
            step_ce = 0.0
            step_agree = 0.0
            step_tokens = 0

            for _ in range(eff_ga):
                batch = next(data_iter)
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                loss_mask = batch["loss_mask"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                samples_seen += input_ids.size(0)

                with torch.no_grad():
                    with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                        try:
                            t_out = teacher(input_ids, attention_mask=attention_mask)
                        except TypeError:
                            t_out = teacher(input_ids)
                        t_logits = t_out.logits if hasattr(t_out, "logits") else t_out
                        if t_logits.size(-1) > draft_cfg.vocab_size:
                            t_logits = t_logits[..., : draft_cfg.vocab_size]
                        k = min(top_k, t_logits.size(-1))
                        top_target, top_idx = torch.topk(t_logits, k=k, dim=-1)
                        del t_out, t_logits

                with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                    draft_logits, _, _ = draft_model(input_ids)
                    micro_loss, micro_metrics = compute_full_vocab_kd_loss(
                        draft_logits=draft_logits,
                        top_target_logits=top_target,
                        top_target_indices=top_idx,
                        labels=labels,
                        loss_mask=loss_mask,
                        temperature=temperature,
                        ce_weight=ce_weight,
                    )
                    del draft_logits, top_target, top_idx

                scaled_loss = micro_loss / eff_ga
                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                step_loss += micro_metrics["loss"] / eff_ga
                step_kl += micro_metrics["kl_loss"] / eff_ga
                step_ce += micro_metrics["ce_loss"] / eff_ga
                step_agree += micro_metrics["top1_agree"] / eff_ga
                step_tokens += micro_metrics["active_tokens"]

            lr = get_lr(step, train_cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(draft_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(draft_model.parameters(), 1.0)
                optimizer.step()

            step += 1
            last_metrics = {
                "loss": step_loss,
                "kl_loss": step_kl,
                "ce_loss": step_ce,
                "top1_agree": step_agree,
            }
            smooth_loss += step_loss
            smooth_kl += step_kl
            smooth_ce += step_ce
            smooth_agree += step_agree
            smooth_tokens += step_tokens
            log_count += 1

            if step % log_every == 0 or step == 1 or step == max_steps:
                now = time.time()
                dt = max(1e-4, now - t_last)
                t_last = now
                n_avg = max(1, log_count)
                avg_loss = smooth_loss / n_avg
                avg_kl = smooth_kl / n_avg
                avg_ce = smooth_ce / n_avg
                avg_agree = smooth_agree / n_avg
                tok_s = smooth_tokens / dt
                steps_done = max(1, step - start_step)
                steps_per_s = steps_done / max(1e-4, now - t_start)
                eta_min = ((max_steps - step) / max(1e-4, steps_per_s)) / 60.0
                vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0

                print(
                    f"Step {step:05d}/{max_steps} | Loss: {avg_loss:.4f} (KL:{avg_kl:.4f} CE:{avg_ce:.4f}) | "
                    f"Top1: {avg_agree * 100:.1f}% | LR: {lr:.2e} | {tok_s:,.0f} tok/s | "
                    f"VRAM: {vram_mb:.0f}MB | ETA: {eta_min:.1f}m",
                    flush=True,
                )
                _append_metric(
                    metrics_path,
                    {
                        "type": "train",
                        "step": step,
                        "loss": avg_loss,
                        "kl_loss": avg_kl,
                        "ce_loss": avg_ce,
                        "top1_agree": avg_agree,
                        "lr": lr,
                        "tok_per_s": tok_s,
                        "vram_mb": vram_mb,
                    },
                )
                smooth_loss = 0.0
                smooth_kl = 0.0
                smooth_ce = 0.0
                smooth_agree = 0.0
                smooth_tokens = 0
                log_count = 0

            if eval_every > 0 and step % eval_every == 0:
                eval_res = evaluate_speculative_acceptance(
                    teacher=teacher,
                    draft_model=draft_model,
                    tokenizer=tokenizer,
                    device=device,
                    enable_thinking=enable_thinking,
                )
                print(
                    f" -> [Speculative Eval @ Step {step}] "
                    f"alpha={eval_res['spec_alpha'] * 100:.1f}% | "
                    f"tau={eval_res['spec_tau']:.2f} tok/step | "
                    f"speed={eval_res['spec_tok_s']:.1f} tok/s",
                    flush=True,
                )
                _append_metric(metrics_path, {"type": "eval", "step": step, **eval_res})
                if eval_res["spec_alpha"] >= best_spec_alpha:
                    best_spec_alpha = eval_res["spec_alpha"]
                    _save_all(best_path, {**last_metrics, "top1_agree": best_spec_alpha})

            if save_every > 0 and step % save_every == 0:
                _save_all(latest_path, last_metrics)
                if best_spec_alpha < 0 and (last_metrics["top1_agree"] >= best_agree or not os.path.exists(best_path)):
                    best_agree = max(best_agree, last_metrics["top1_agree"])
                    _save_all(best_path, last_metrics)
                print(f" -> [Checkpoint Saved] Step {step} -> {latest_path}", flush=True)

    except KeyboardInterrupt:
        print(f"\nTraining interrupted at step {step}; saving emergency checkpoint...")
    finally:
        _save_all(latest_path, last_metrics)
        _save_all(final_path, last_metrics)
        if not os.path.exists(best_path):
            _save_all(best_path, last_metrics)
        print(f"Saved final checkpoint: {final_path}")

    return final_path


def main():
    parser = argparse.ArgumentParser(description="Google Colab KD Trainer for Hybrid-0.1-85M")
    parser.add_argument("--target", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output_dir", type=str, default="./checkpoints_colab")
    parser.add_argument("--init_from_hf", type=str, default="Tahary/Hybrid-0.1-85M")
    parser.add_argument("--init_filename", type=str, default="final_trained_draft_85m.pt")
    parser.add_argument("--init_checkpoint", type=str, default=None)
    parser.add_argument("--no_resume", action="store_true", help="Ignore existing latest_draft.pt in output_dir")
    parser.add_argument(
        "--dataset",
        type=str,
        default="ultrachat",
        choices=["ultrachat", "alpaca_dolly", "mixed", "local"],
    )
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=0, help="0 = auto by GPU VRAM")
    parser.add_argument("--grad_accum", type=int, default=0, help="0 = auto by GPU VRAM")
    parser.add_argument("--seq_len", type=int, default=0, help="0 = auto by GPU VRAM")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--ce_weight", type=float, default=0.1)
    parser.add_argument("--top_k", type=int, default=64)
    parser.add_argument("--load_in_4bit", type=str, default="auto", choices=["auto", "true", "false"])
    parser.add_argument("--no_assistant_only", action="store_true")
    parser.add_argument("--enable_thinking", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--save_every", type=int, default=250)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--max_minutes", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    distill_colab(
        target_name=args.target,
        output_dir=args.output_dir,
        init_from_hf=args.init_from_hf,
        init_filename=args.init_filename,
        init_checkpoint=args.init_checkpoint,
        resume=not args.no_resume,
        dataset_name=args.dataset,
        data_path=args.data_path,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        temperature=args.temperature,
        ce_weight=args.ce_weight,
        top_k=args.top_k,
        load_in_4bit=args.load_in_4bit,
        assistant_only=not args.no_assistant_only,
        enable_thinking=args.enable_thinking,
        compile_draft=args.compile,
        save_every=args.save_every,
        eval_every=args.eval_every,
        log_every=args.log_every,
        max_minutes=args.max_minutes,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
