"""
Optional BEIR retrieval evaluation.
Requires: pip install beir faiss-cpu
This script is intentionally separate because BEIR is not needed for every run.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from train_contrastive import Config, CurvEncoder


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset_name", default="scifact")
    parser.add_argument("--model_name", default="roberta-base")
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--use_projection", action="store_true")
    parser.add_argument("--proj_dim", type=int, default=768)
    parser.add_argument("--learn_kappa", action="store_true")
    parser.add_argument("--kappa_init", type=float, default=0.05)
    return parser.parse_args()


def main():
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = Config(model_name=args.model_name, max_len=args.max_len, use_projection=args.use_projection,
                 proj_dim=args.proj_dim, learn_kappa=args.learn_kappa, kappa_init=args.kappa_init)
    model = CurvEncoder(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    state = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    model.load_state_dict(state, strict=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    # Placeholder implementation note.
    payload = {
        "status": "placeholder",
        "message": "Plug this model into the BEIR evaluation stack for the dataset named in --dataset_name.",
        "dataset_name": args.dataset_name,
    }
    with open(outdir / "beir_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
