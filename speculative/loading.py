"""Shared model loading for the chat CLI and the benchmark."""

import os
from types import MethodType
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from config import ModelConfig, get_qwen_85m_config
from model import SmallLLM

DEFAULT_TARGET = "Qwen/Qwen2.5-1.5B-Instruct"
# The cost of a 4-bit pass on a GTX 1050 is a staircase in the number of input tokens: 17 to 32
# take about the same time, less than 8 to 16 and much less than 2 to 7. See docs/technical-report.md.
DEFAULT_PAD = 32
DRAFT_REPO = "Tahary/Hybrid-0.1-85M"
DRAFT_FILENAME = "final_trained_draft_85m.pt"


def get_compatible_device() -> torch.device:
    """CUDA if it is available and supported by the installed PyTorch build, else CPU."""
    if torch.cuda.is_available():
        try:
            _ = torch.zeros(1, device="cuda") + 1  # fails when the build has no kernels for this GPU
            return torch.device("cuda")
        except RuntimeError as e:
            print(f"CUDA device detected but unsupported by current PyTorch binary ({e}). Falling back to CPU.")
    return torch.device("cpu")


def load_checkpoint(path: str) -> Dict[str, Any]:
    """
    Load a checkpoint without running code from it: tensors, plain values and ModelConfig only.
    A bare state dict is returned as {"model_state_dict": ...}.
    """
    with torch.serialization.safe_globals([ModelConfig]):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return ckpt if "model_state_dict" in ckpt else {"model_state_dict": ckpt}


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


def _unpacked_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
    from bitsandbytes.functional import dequantize_4bit

    weight = dequantize_4bit(self.weight, self.weight.quant_state).to(x.dtype)
    return F.linear(x, weight, None if self.bias is None else self.bias.to(x.dtype))


def unpack_weights(model: Any) -> int:
    """
    Make every bitsandbytes 4-bit layer unpack its weights and use PyTorch's own multiply.
    bitsandbytes already does this for 8 tokens or more on older GPUs, but uses its own kernel
    for fewer. On a GTX 1050 that kernel makes a 1-token pass take 3 times as long, see
    docs/technical-report.md. Returns the number of layers changed.
    """
    from bitsandbytes.nn import Linear4bit

    layers = [module for module in model.modules() if isinstance(module, Linear4bit)]
    for layer in layers:
        layer.forward = MethodType(_unpacked_forward, layer)  # type: ignore[method-assign]
    return len(layers)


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
    model = SmallLLM(get_qwen_85m_config())
    model.load_state_dict(load_checkpoint(path)["model_state_dict"])
    if device.startswith("cuda"):
        model = model.half()
    return model.to(device).eval()
