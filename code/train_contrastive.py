import argparse
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from scipy.stats import spearmanr
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer


EPS = 1e-6


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class Config:
    model_name: str = "roberta-base"
    geometry: str = "poincare"  # euclid | hyp_proj | poincare
    seed: int = 0
    batch_size: int = 64
    lr: float = 2e-5
    epochs: int = 10
    patience: int = 4
    min_delta: float = 1e-4
    max_len: int = 64
    tau: float = 0.1
    use_projection: bool = True
    proj_dim: int = 768
    aug_token_dropout: float = 0.0
    lambda_hyp: float = 0.1
    lambda_cons: float = 0.2
    train_noise_prob: float = 0.15
    learn_kappa: bool = True
    kappa_init: float = 0.05
    kappa_min: float = 1e-4
    kappa_max: float = 1.0
    output_dir: str = "outputs/run"
    export_embeddings: bool = False
    eval_noise_levels: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4)


class STSBDatasetBuilder:
    def __init__(self, tokenizer, max_len: int):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.dataset = load_dataset("glue", "stsb")

    def build_train_loader(self, batch_size: int) -> DataLoader:
        def preprocess_train(examples):
            sentences: List[str] = []
            for a, b in zip(examples["sentence1"], examples["sentence2"]):
                sentences.append("" if a is None else str(a))
                sentences.append("" if b is None else str(b))
            return self.tokenizer(
                sentences,
                truncation=True,
                padding="max_length",
                max_length=self.max_len,
            )

        train_tok = self.dataset["train"].map(
            preprocess_train,
            batched=True,
            remove_columns=self.dataset["train"].column_names,
        )
        train_tok.set_format(type="torch", columns=["input_ids", "attention_mask"])
        return DataLoader(train_tok, batch_size=batch_size, shuffle=True, drop_last=True)

    @property
    def validation(self):
        return self.dataset["validation"]


class CurvEncoder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.encoder = AutoModel.from_pretrained(cfg.model_name, add_pooling_layer=False)
        hidden_size = self.encoder.config.hidden_size
        self.use_projection = cfg.use_projection
        if self.use_projection:
            self.proj = nn.Linear(hidden_size, cfg.proj_dim, bias=False)
            self.output_dim = cfg.proj_dim
        else:
            self.proj = None
            self.output_dim = hidden_size

        if cfg.learn_kappa:
            inv_softplus = math.log(math.exp(cfg.kappa_init) - 1.0) if cfg.kappa_init > 0 else -5.0
            self.kappa_param = nn.Parameter(torch.tensor(inv_softplus, dtype=torch.float32))
        else:
            self.register_buffer("kappa_fixed", torch.tensor(cfg.kappa_init, dtype=torch.float32))

    def kappa(self) -> torch.Tensor:
        if self.cfg.learn_kappa:
            k = F.softplus(self.kappa_param) + 1e-6
            return torch.clamp(k, self.cfg.kappa_min, self.cfg.kappa_max)
        return self.kappa_fixed

    @staticmethod
    def mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
        summed = (last_hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return summed / denom

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        v = self.mean_pool(out.last_hidden_state, attention_mask)
        if self.proj is not None:
            v = self.proj(v)
        return v


# ---------------- Geometry ---------------- #
def acosh(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x, min=1.0 + 1e-6)
    return torch.log(x + torch.sqrt(x * x - 1.0))


def expmap0(v: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    sqrt_k = torch.sqrt(kappa).clamp_min(EPS)
    v_norm = torch.norm(v, dim=-1, keepdim=True).clamp_min(EPS)
    factor = torch.tanh(sqrt_k * v_norm) / (sqrt_k * v_norm)
    z = factor * v

    max_norm = (1.0 / sqrt_k) - 1e-4
    z_norm = torch.norm(z, dim=-1, keepdim=True).clamp_min(EPS)
    z = z * torch.clamp(max_norm / z_norm, max=1.0)
    return z


def poincare_dist_matrix(z1: torch.Tensor, z2: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    sqrt_k = torch.sqrt(kappa).clamp_min(EPS)
    z1_sq = (z1 * z1).sum(dim=-1, keepdim=True)
    z2_sq = (z2 * z2).sum(dim=-1, keepdim=True).t()
    dot = z1 @ z2.t()
    sqdist = torch.clamp(z1_sq + z2_sq - 2.0 * dot, min=0.0)
    denom = (1.0 - kappa * z1_sq).clamp_min(EPS) * (1.0 - kappa * z2_sq).clamp_min(EPS)
    arg = 1.0 + (2.0 * kappa * sqdist) / denom
    return (1.0 / sqrt_k) * acosh(arg)


# ---------------- Utils ---------------- #
def token_dropout(input_ids, attention_mask, drop_prob, pad_id, bos_id=0, eos_id=2):
    if drop_prob <= 0.0:
        return input_ids
    ids = input_ids.clone()
    special = (ids == bos_id) | (ids == eos_id) | (ids == pad_id) | (attention_mask == 0)
    keep = torch.rand_like(ids.float()) > drop_prob
    keep = keep | special
    ids[~keep] = pad_id
    return ids


def corrupt_sentence(text: str, noise_prob: float = 0.0) -> str:
    if noise_prob <= 0.0:
        return text
    words = text.split()
    if not words:
        return text
    kept = [w for w in words if random.random() > noise_prob]
    if not kept:
        kept = words[:1]
    return " ".join(kept)


def supervised_contrastive_logits(a: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
    """Cosine-similarity logits used by the strong Euclidean contrastive anchor."""
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    return (a @ b.t()) / tau


def contrastive_ce_from_logits(logits: torch.Tensor) -> torch.Tensor:
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_a = F.cross_entropy(logits, labels)
    loss_b = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_a + loss_b)


def baseline_contrastive_loss(z1, z2, kappa, tau, geometry):
    """Baselines: Euclidean SimCSE-style and hyperbolic-projection-only."""
    if geometry in {"euclid", "hyp_proj"}:
        logits = supervised_contrastive_logits(z1, z2, tau)
    else:
        dmat = poincare_dist_matrix(z1, z2, kappa)
        logits = -torch.log1p(dmat) / tau
    return contrastive_ce_from_logits(logits)


def final_curvature_regularized_loss(
    v_clean: torch.Tensor,
    v_pos: torch.Tensor,
    v_noisy: torch.Tensor,
    kappa: torch.Tensor,
    tau: float,
    lambda_hyp: float = 0.1,
    lambda_cons: float = 0.2,
):
    """
    Final proposed method:
        L = L_euclidean + lambda_hyp * L_hyperbolic + lambda_cons * L_noise_consistency

    Important:
    - Euclidean contrastive loss is the anchor, preserving clean STS performance.
    - Hyperbolic loss is used as a curvature-aware regularizer, not a replacement.
    - Noise consistency explicitly improves robustness under corrupted inputs.
    """
    # 1) Euclidean contrastive anchor
    logits_euc = supervised_contrastive_logits(v_clean, v_pos, tau)
    loss_euc = contrastive_ce_from_logits(logits_euc)

    # 2) Stable curvature-aware contrastive regularizer
    v_clean_n = F.normalize(v_clean, dim=-1)
    v_pos_n = F.normalize(v_pos, dim=-1)

    z_clean = expmap0(v_clean_n, kappa)
    z_pos = expmap0(v_pos_n, kappa)

    dmat = poincare_dist_matrix(z_clean, z_pos, kappa)
    logits_hyp = -torch.log1p(dmat) / tau
    loss_hyp = contrastive_ce_from_logits(logits_hyp)

    # 3) Noise-consistency regularization
    loss_cons = 1.0 - F.cosine_similarity(
        F.normalize(v_clean, dim=-1),
        F.normalize(v_noisy, dim=-1),
        dim=-1,
    ).mean()

    loss = loss_euc + lambda_hyp * loss_hyp + lambda_cons * loss_cons

    parts = {
        "loss_euc": float(loss_euc.detach().cpu()),
        "loss_hyp": float(loss_hyp.detach().cpu()),
        "loss_cons": float(loss_cons.detach().cpu()),
    }
    return loss, parts


@torch.no_grad()
def evaluate_stsb(model, tokenizer, val_raw, device, max_len, geometry, noise_prob=0.0, batch_size=256):
    model.eval()
    kappa = model.kappa()
    s1 = [corrupt_sentence("" if x is None else str(x), noise_prob) for x in val_raw["sentence1"]]
    s2 = [corrupt_sentence("" if x is None else str(x), noise_prob) for x in val_raw["sentence2"]]
    gold = np.array(val_raw["label"], dtype=np.float32)

    preds = []
    for i in range(0, len(s1), batch_size):
        b1 = s1[i:i + batch_size]
        b2 = s2[i:i + batch_size]
        t1 = tokenizer(b1, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
        t2 = tokenizer(b2, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")

        v1 = model(t1["input_ids"].to(device), t1["attention_mask"].to(device))
        v2 = model(t2["input_ids"].to(device), t2["attention_mask"].to(device))

        if geometry == "hyp_proj":
            # Projection-only baseline evaluates in projected hyperbolic coordinates.
            z1 = expmap0(F.normalize(v1, dim=-1), kappa)
            z2 = expmap0(F.normalize(v2, dim=-1), kappa)
            sim = F.cosine_similarity(z1, z2)
            preds.extend(sim.detach().cpu().tolist())
        else:
            # Euclid and final curvature-regularized method evaluate the learned sentence
            # representation with cosine similarity. Curvature is used during training
            # as a regularizer, not as a mandatory inference metric.
            sim = F.cosine_similarity(v1, v2)
            preds.extend(sim.detach().cpu().tolist())

    corr = spearmanr(np.array(preds), gold).correlation
    return 0.0 if corr is None else float(corr)


@torch.no_grad()
def evaluate_stsb_with_token_noise(model, tokenizer, val_raw, device, max_len, geometry, noise_prob, batch_size=256):
    model.eval()
    kappa = model.kappa()
    s1 = ["" if x is None else str(x) for x in val_raw["sentence1"]]
    s2 = ["" if x is None else str(x) for x in val_raw["sentence2"]]
    gold = np.array(val_raw["label"], dtype=np.float32)
    preds = []
    pad_id = tokenizer.pad_token_id

    for i in range(0, len(s1), batch_size):
        b1 = s1[i:i + batch_size]
        b2 = s2[i:i + batch_size]
        t1 = tokenizer(b1, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
        t2 = tokenizer(b2, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
        ids1 = t1["input_ids"].to(device)
        m1 = t1["attention_mask"].to(device)
        ids2 = t2["input_ids"].to(device)
        m2 = t2["attention_mask"].to(device)

        ids1_n = token_dropout(ids1, m1, noise_prob, pad_id=pad_id)
        ids2_n = token_dropout(ids2, m2, noise_prob, pad_id=pad_id)

        v1 = model(ids1_n, m1)
        v2 = model(ids2_n, m2)

        if geometry == "hyp_proj":
            # Projection-only baseline evaluates in projected hyperbolic coordinates.
            z1 = expmap0(F.normalize(v1, dim=-1), kappa)
            z2 = expmap0(F.normalize(v2, dim=-1), kappa)
            sim = F.cosine_similarity(z1, z2)
            preds.extend(sim.detach().cpu().tolist())
        else:
            # Euclid and final curvature-regularized method evaluate the learned sentence
            # representation with cosine similarity. Curvature is used during training
            # as a regularizer, not as a mandatory inference metric.
            sim = F.cosine_similarity(v1, v2)
            preds.extend(sim.detach().cpu().tolist())

    corr = spearmanr(np.array(preds), gold).correlation
    return 0.0 if corr is None else float(corr)


@torch.no_grad()
def export_validation_embeddings(model, tokenizer, val_raw, device, max_len, output_path: Path):
    model.eval()
    kappa = model.kappa().detach().cpu().item()
    s1 = ["" if x is None else str(x) for x in val_raw["sentence1"]]
    s2 = ["" if x is None else str(x) for x in val_raw["sentence2"]]
    labels = np.array(val_raw["label"], dtype=np.float32)

    emb1, emb2 = [], []
    for i in range(0, len(s1), 256):
        t1 = tokenizer(s1[i:i+256], truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
        t2 = tokenizer(s2[i:i+256], truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
        v1 = model(t1["input_ids"].to(device), t1["attention_mask"].to(device)).detach().cpu().numpy()
        v2 = model(t2["input_ids"].to(device), t2["attention_mask"].to(device)).detach().cpu().numpy()
        emb1.append(v1)
        emb2.append(v2)

    np.savez_compressed(output_path, emb1=np.vstack(emb1), emb2=np.vstack(emb2), labels=labels, kappa=kappa)


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="roberta-base")
    parser.add_argument("--geometry", choices=["euclid", "hyp_proj", "poincare"], default="poincare")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min_delta", type=float, default=1e-4)
    parser.add_argument("--max_len", type=int, default=64)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--use_projection", action="store_true")
    parser.add_argument("--no_projection", action="store_true")
    parser.add_argument("--proj_dim", type=int, default=768)
    parser.add_argument("--aug_token_dropout", type=float, default=0.0)
    parser.add_argument("--learn_kappa", action="store_true")
    parser.add_argument("--fixed_kappa", action="store_true")
    parser.add_argument("--kappa_init", type=float, default=0.05)
    parser.add_argument("--kappa_min", type=float, default=1e-4)
    parser.add_argument("--kappa_max", type=float, default=1.0)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--export_embeddings", action="store_true")
    parser.add_argument("--lambda_hyp", type=float, default=0.1)
    parser.add_argument("--lambda_cons", type=float, default=0.2)
    parser.add_argument("--train_noise_prob", type=float, default=0.15)
    args = parser.parse_args()

    use_projection = True
    if args.no_projection:
        use_projection = False
    elif args.use_projection:
        use_projection = True

    learn_kappa = True
    if args.fixed_kappa:
        learn_kappa = False
    elif args.learn_kappa:
        learn_kappa = True

    return Config(
        model_name=args.model_name,
        geometry=args.geometry,
        seed=args.seed,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        patience=args.patience,
        min_delta=args.min_delta,
        max_len=args.max_len,
        tau=args.tau,
        use_projection=use_projection,
        proj_dim=args.proj_dim,
        aug_token_dropout=args.aug_token_dropout,
        lambda_hyp=args.lambda_hyp,
        lambda_cons=args.lambda_cons,
        train_noise_prob=args.train_noise_prob,
        learn_kappa=learn_kappa,
        kappa_init=args.kappa_init,
        kappa_min=args.kappa_min,
        kappa_max=args.kappa_max,
        output_dir=args.output_dir,
        export_embeddings=args.export_embeddings,
    )


def main():
    cfg = parse_args()
    outdir = Path(cfg.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print(f"Contrastive training | geometry={cfg.geometry}")
    print("=" * 60)
    print(json.dumps(asdict(cfg), indent=2))
    print("Device:", device)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    data_builder = STSBDatasetBuilder(tokenizer, cfg.max_len)
    train_loader = data_builder.build_train_loader(cfg.batch_size)
    val_raw = data_builder.validation

    model = CurvEncoder(cfg).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr)
    pad_id = tokenizer.pad_token_id

    best = -1.0
    bad_epochs = 0
    best_ckpt = outdir / "best.pt"

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total = 0.0
        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            ids_a = token_dropout(input_ids, attention_mask, cfg.aug_token_dropout, pad_id)
            ids_b = token_dropout(input_ids, attention_mask, cfg.aug_token_dropout, pad_id)

            # Explicit noisy view used only by the final curvature-regularized method.
            ids_noisy = token_dropout(input_ids, attention_mask, cfg.train_noise_prob, pad_id)

            v = model(ids_a, attention_mask)
            v_pos = model(ids_b, attention_mask)
            v_noisy = model(ids_noisy, attention_mask)
            kappa = model.kappa()
            loss_parts = None

            if cfg.geometry == "euclid":
                loss = baseline_contrastive_loss(v, v_pos, kappa, cfg.tau, "euclid")

            elif cfg.geometry == "hyp_proj":
                z = expmap0(F.normalize(v, dim=-1), kappa)
                z_pos = expmap0(F.normalize(v_pos, dim=-1), kappa)
                loss = baseline_contrastive_loss(z, z_pos, kappa, cfg.tau, "hyp_proj")

            elif cfg.geometry == "poincare":
                loss, loss_parts = final_curvature_regularized_loss(
                    v_clean=v,
                    v_pos=v_pos,
                    v_noisy=v_noisy,
                    kappa=kappa,
                    tau=cfg.tau,
                    lambda_hyp=cfg.lambda_hyp,
                    lambda_cons=cfg.lambda_cons,
                )
            else:
                raise ValueError(f"Unknown geometry: {cfg.geometry}")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item())

            if step % 50 == 0:
                if cfg.geometry == "poincare" and loss_parts is not None:
                    print(
                        f"Epoch {epoch} Step {step} | Loss {total / step:.4f} "
                        f"| kappa {float(kappa.detach().cpu()):.6f} "
                        f"| Euc {loss_parts['loss_euc']:.4f} "
                        f"| Hyp {loss_parts['loss_hyp']:.4f} "
                        f"| Cons {loss_parts['loss_cons']:.4f}"
                    )
                else:
                    print(
                        f"Epoch {epoch} Step {step} | Loss {total / step:.4f} "
                        f"| kappa {float(kappa.detach().cpu()):.6f}"
                    )

        sp = evaluate_stsb(model, tokenizer, val_raw, device, cfg.max_len, cfg.geometry, noise_prob=0.0)
        print(f"Epoch {epoch} DONE | AvgLoss {total / max(step,1):.4f} | STS Spearman {sp:.4f} | Best {best:.4f}")
        if sp > best + cfg.min_delta:
            best = sp
            bad_epochs = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "spearman": float(sp),
                "config": asdict(cfg),
            }, best_ckpt)
            print(f"  -> Saved best checkpoint to {best_ckpt}")
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                print(f"  -> Early stopping after {bad_epochs} bad epochs")
                break

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    metrics: Dict[str, float] = {"clean_spearman": evaluate_stsb(model, tokenizer, val_raw, device, cfg.max_len, cfg.geometry, 0.0)}
    for noise in cfg.eval_noise_levels:
        pct = int(noise * 100)
        metrics[f"word_noise_{pct}"] = evaluate_stsb(model, tokenizer, val_raw, device, cfg.max_len, cfg.geometry, noise)
        metrics[f"token_noise_{pct}"] = evaluate_stsb_with_token_noise(model, tokenizer, val_raw, device, cfg.max_len, cfg.geometry, noise)
    metrics["best_epoch"] = ckpt["epoch"]
    metrics["best_validation_spearman"] = ckpt["spearman"]
    metrics["final_kappa"] = float(model.kappa().detach().cpu())

    with open(outdir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"config": asdict(cfg), "metrics": metrics}, f, indent=2)

    if cfg.export_embeddings:
        export_validation_embeddings(model, tokenizer, val_raw, device, cfg.max_len, outdir / "val_embeddings.npz")

    print("\nFinal metrics")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
