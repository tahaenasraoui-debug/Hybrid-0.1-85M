"""Shared model loading for the chat CLI and the benchmark."""

import os
from typing import Any, Optional

import torch

from config import get_qwen_85m_config
from model import SmallLLM

DEFAULT_TARGET = "Qwen/Qwen2.5-1.5B-Instruct"
DRAFT_REPO = "Tahary/Hybrid-0.1-85M"
DRAFT_FILENAME = "final_trained_draft_85m.pt"


def load_target(name: str, device: str, local_only: bool = False) -> Any:
    """Load the target model: 4-bit NF4 on CUDA, FP32 on CPU."""
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if device.startswith("cuda"):
        model = AutoModelForCausalLM.from_pretrained(
            name,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            ),
            device_map={"": device},
            local_files_only=local_only,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32, local_files_only=local_only)
        model = model.to(device)
    return model.eval()


def resolve_draft_checkpoint(checkpoint: Optional[str] = None, local_only: bool = False) -> str:
    """Return a local checkpoint path, downloading the published weights when none is given."""
    if checkpoint:
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Draft checkpoint not found: {checkpoint}")
        return checkpoint

    from huggingface_hub import hf_hub_download

    return hf_hub_download(DRAFT_REPO, DRAFT_FILENAME, local_files_only=local_only)


def load_draft(checkpoint: Optional[str], device: str, local_only: bool = False) -> SmallLLM:
    """Load the 85M draft model: FP16 on CUDA, FP32 on CPU."""
    path = resolve_draft_checkpoint(checkpoint, local_only=local_only)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = SmallLLM(get_qwen_85m_config())
    model.load_state_dict(state["model_state_dict"])
    if device.startswith("cuda"):
        model = model.half()
    return model.to(device).eval()
