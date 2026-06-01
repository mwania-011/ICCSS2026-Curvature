import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from train_contrastive import Config, CurvEncoder, expmap0, poincare_dist_matrix, token_dropout


@torch.no_grad()
def collect_embeddings(model, tokenizer, max_len, device, num_samples=1000, token_noise=0.3):
    ds = load_dataset("glue", "stsb")["validation"]
    sents = ["" if x is None else str(x) for x in ds["sentence1"][:num_samples]]
    labels = np.array(ds["label"][:num_samples], dtype=np.float32)
    toks = tokenizer(sents, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
    ids = toks["input_ids"].to(device)
    mask = toks["attention_mask"].to(device)

    v_clean = model(ids, mask)
    kappa = model.kappa()
    z_clean = expmap0(v_clean, kappa).detach().cpu().numpy()

    ids_noisy = token_dropout(ids, mask, token_noise, tokenizer.pad_token_id)
    v_noisy = model(ids_noisy, mask)
    z_noisy = expmap0(v_noisy, kappa).detach().cpu().numpy()
    return z_clean, z_noisy, labels, float(kappa.detach().cpu())


def plot_hist(values_a, values_b, title, label_a, label_b, outpath):
    plt.figure(figsize=(6, 4))
    plt.hist(values_a, bins=50, alpha=0.6, label=label_a)
    plt.hist(values_b, bins=50, alpha=0.6, label=label_b)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--geometry", choices=["euclid", "hyp_proj", "poincare"], default="poincare")
    parser.add_argument("--model_name", default="roberta-base")
    parser.add_argument("--max_len", type=int, default=64)
    parser.add_argument("--proj_dim", type=int, default=768)
    parser.add_argument("--use_projection", action="store_true")
    parser.add_argument("--learn_kappa", action="store_true")
    parser.add_argument("--kappa_init", type=float, default=0.05)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--token_noise", type=float, default=0.3)
    return parser.parse_args()


def main():
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = Config(
        model_name=args.model_name,
        geometry=args.geometry,
        max_len=args.max_len,
        use_projection=args.use_projection,
        proj_dim=args.proj_dim,
        learn_kappa=args.learn_kappa,
        kappa_init=args.kappa_init,
        output_dir=str(outdir),
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = CurvEncoder(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    model.eval()

    z_clean, z_noisy, labels, kappa = collect_embeddings(model, tokenizer, args.max_len, device, args.num_samples, args.token_noise)
    radial_clean = np.linalg.norm(z_clean, axis=1)
    radial_noisy = np.linalg.norm(z_noisy, axis=1)

    plot_hist(radial_clean, radial_noisy, "Radial Norm Distribution", "clean", "noisy", outdir / "radial_distribution.png")

    zc = torch.tensor(z_clean)
    zn = torch.tensor(z_noisy)
    d_clean = poincare_dist_matrix(zc, zc, torch.tensor(kappa)).numpy()
    d_noisy = poincare_dist_matrix(zn, zn, torch.tensor(kappa)).numpy()
    tri = np.triu_indices_from(d_clean, k=1)
    plot_hist(d_clean[tri], d_noisy[tri], "Pairwise Distance Distribution", "clean-clean", "noisy-noisy", outdir / "distance_distribution.png")

    payload = {
        "kappa": kappa,
        "radial_clean_mean": float(radial_clean.mean()),
        "radial_noisy_mean": float(radial_noisy.mean()),
        "distance_clean_mean": float(d_clean[tri].mean()),
        "distance_noisy_mean": float(d_noisy[tri].mean()),
    }
    with open(outdir / "geometry_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
