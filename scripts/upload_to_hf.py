#!/usr/bin/env python3
"""
Upload 85M Speculative Draft Model weights to Hugging Face Hub.

Usage:
  # 1. Login to Hugging Face (requires a token with WRITE access from https://huggingface.co/settings/tokens)
  huggingface-cli login

  # 2. Upload model weights and config
  python scripts/upload_to_hf.py --repo-id <your-hf-username>/qwen2.5-85m-speculative-draft
"""

import argparse
import json
import os
import sys
from typing import Optional
from huggingface_hub import HfApi

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import get_qwen_85m_config

MODEL_CARD_TEMPLATE = os.path.join(PROJECT_ROOT, "scripts", "hf_model_card.md")
# Describes the currently published checkpoint. Pass --training-summary for a new one,
# and update the benchmark table in hf_model_card.md.
PUBLISHED_TRAINING = (
    "Supervised fine-tuning (cross-entropy) from scratch on about 67,000 Alpaca and Dolly "
    "instruction pairs, 15,000 steps, final loss 1.01"
)


def upload(
    repo_id: str,
    checkpoint_path: str,
    token: Optional[str] = None,
    target_model: str = "Qwen/Qwen2.5",
    training_summary: str = PUBLISHED_TRAINING,
):
    resolved_token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=resolved_token)

    print(f"Creating / verifying Hugging Face repository: {repo_id}...")
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    # 1. Generate config.json for the model
    cfg = get_qwen_85m_config()
    config_dict = {
        "model_name": "Hybrid-0.1-85M",
        "architectures": ["SmallLLM"],
        "model_type": "small_llm",
        "vocab_size": cfg.vocab_size,
        "d_model": cfg.d_model,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "n_kv_heads": cfg.n_kv_heads,
        "hidden_dim": cfg.hidden_dim,
        "max_seq_len": cfg.max_seq_len,
        "rope_theta": cfg.rope_theta,
        "tie_embeddings": cfg.tie_embeddings,
        "target_model_family": target_model,
    }
    config_file = os.path.join(PROJECT_ROOT, "config.json")
    with open(config_file, "w") as f:
        json.dump(config_dict, f, indent=2)

    # 2. Fill in the model card
    with open(MODEL_CARD_TEMPLATE, encoding="utf-8") as f:
        hf_readme = f.read()
    hf_readme_file = os.path.join(PROJECT_ROOT, "HF_MODEL_CARD.md")
    with open(hf_readme_file, "w", encoding="utf-8") as f:
        f.write(hf_readme.replace("__TRAINING_SUMMARY__", training_summary))

    print(f"\n[1/3] Uploading model checkpoint: {checkpoint_path}...")
    api.upload_file(
        path_or_fileobj=checkpoint_path,
        path_in_repo="final_trained_draft_85m.pt",
        repo_id=repo_id,
        repo_type="model",
    )
    print(" -> Checkpoint uploaded successfully!")

    print("[2/3] Uploading model config.json...")
    api.upload_file(
        path_or_fileobj=config_file,
        path_in_repo="config.json",
        repo_id=repo_id,
        repo_type="model",
    )
    print(" -> config.json uploaded successfully!")

    print("[3/3] Uploading Hugging Face Model Card...")
    api.upload_file(
        path_or_fileobj=hf_readme_file,
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )
    print(" -> Model Card uploaded successfully!")

    # Clean temporary files
    if os.path.exists(config_file):
        os.remove(config_file)
    if os.path.exists(hf_readme_file):
        os.remove(hf_readme_file)

    print(f"\n[DONE] Deployment Complete! Your model is live at: https://huggingface.co/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Upload 85M Draft Model to Hugging Face")
    parser.add_argument(
        "--repo-id",
        type=str,
        default="Tahary/Hybrid-0.1-85M",
        help="HF repo name (default: Tahary/Hybrid-0.1-85M)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints_qwen7b_draft/final_trained_draft_85m.pt",
        help="Path to trained .pt file",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Optional Hugging Face write token (falls back to HF_TOKEN env var or cached login)",
    )
    parser.add_argument(
        "--target-model",
        type=str,
        default="Qwen/Qwen2.5",
        help="Target teacher model identifier recorded in config.json",
    )
    parser.add_argument(
        "--training-summary",
        type=str,
        default=PUBLISHED_TRAINING,
        help="Short training description written to the Hugging Face model card",
    )
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found at '{args.checkpoint}'")
        sys.exit(1)

    upload(
        args.repo_id,
        args.checkpoint,
        token=args.token,
        target_model=args.target_model,
        training_summary=args.training_summary,
    )


if __name__ == "__main__":
    main()
