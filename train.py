import os
import math
import random
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets import load_dataset
from transformers import RobertaTokenizer, RobertaModel
from torch.optim import AdamW
from torch.utils.data import DataLoader
from scipy.stats import spearmanr


# =========================================================
# Config
# =========================================================
SEED = int(os.getenv("SEED", 0))

# Model variants:
#   euclid          -> SimCSE-style Euclidean baseline
#   hyp_proj        -> Hyperbolic projection, Euclidean-style loss
#   poincare        -> Full curvature-aware model (hyperbolic loss)
GEOMETRY = os.getenv("GEOMETRY", "poincare").lower()

LEARN_KAPPA = int(os.getenv("LEARN_KAPPA", 1))
KAPPA_INIT = float(os.getenv("KAPPA", 0.05))
KAPPA_MIN = float(os.getenv("KAPPA_MIN", 1e-4))
KAPPA_MAX = float(os.getenv("KAPPA_MAX", 1.0))

TAU = float(os.getenv("TAU", 0.05))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 64))
LR = float(os.getenv("LR", 2e-5))
EPOCHS = int(os.getenv("EPOCHS", 10))
MAX_LEN = int(os.getenv("MAX_LEN", 64))

# Positive-pair augmentation
AUG_TOKEN_DROPOUT = float(os.getenv("AUG_TOKEN_DROPOUT", 0.0))

# Optional projection head
USE_PROJECTION = int(os.getenv("USE_PROJECTION", 0))
PROJ_DIM = int(os.getenv("PROJ_DIM", 768))

# Early stopping
PATIENCE = int(os.getenv("PATIENCE", 4))
MIN_DELTA = float(os.getenv("MIN_DELTA", 1e-4))
CKPT_PATH = os.getenv("CKPT_PATH", "best.pt")

# Evaluation noise
NOISE_LEVELS = os.getenv("EVAL_NOISE_LEVELS", "0,0.1,0.2,0.3,0.4")
NOISE_LEVELS = [float(x.strip()) for x in NOISE_LEVELS.split(",") if x.strip()]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32
EPS = 1e-6


# =========================================================
# Reproducibility
# =========================================================
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# =========================================================
# Logging
# =========================================================
print("=" * 60)
print(f"Curvature-Aware Contrastive Learning ({GEOMETRY}) | RoBERTa-base")
print("=" * 60)
print("Device:", DEVICE)
print("Seed:", SEED)
print("Learn kappa:", bool(LEARN_KAPPA))
print("Kappa init:", KAPPA_INIT, f"(clamp [{KAPPA_MIN}, {KAPPA_MAX}] if learnable)")
print("Temperature tau:", TAU)
print("Batch size:", BATCH_SIZE)
print("Token-dropout aug prob:", AUG_TOKEN_DROPOUT)
print("Use projection:", bool(USE_PROJECTION))
print("Projection dim:", PROJ_DIM)
print("Checkpoint:", CKPT_PATH)
print("Early-stop patience:", PATIENCE)
print("=" * 60)


# =========================================================
# Dataset
# =========================================================
dataset = load_dataset("glue", "stsb")
tokenizer = RobertaTokenizer.from_pretrained("roberta-base")


def preprocess_train(examples):
    sentences: List[str] = []
    for a, b in zip(examples["sentence1"], examples["sentence2"]):
        sentences.append("" if a is None else str(a))
        sentences.append("" if b is None else str(b))
    return tokenizer(
        sentences,
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
    )


train_tok = dataset["train"].map(
    preprocess_train,
    batched=True,
    remove_columns=dataset["train"].column_names,
)
train_tok.set_format(type="torch", columns=["input_ids", "attention_mask"])
train_loader = DataLoader(
    train_tok,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True,
)

val_raw = dataset["validation"]

# =========================================================
# SNLI Dataset (NEW)
# =========================================================
snli = load_dataset("snli")

# remove unlabeled + keep small subset (DO BOTH ONCE)
snli_train = snli["train"].filter(lambda x: x["label"] != -1).select(range(10000))
snli_val = snli["validation"].filter(lambda x: x["label"] != -1).select(range(2000))

def preprocess_snli(examples):
    enc = tokenizer(
        ["" if x is None else str(x) for x in examples["premise"]],
        ["" if x is None else str(x) for x in examples["hypothesis"]],
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
    )
    enc["labels"] = examples["label"]
    return enc

snli_train_tok = snli_train.map(
    preprocess_snli,
    batched=True,
    remove_columns=snli_train.column_names,
)

snli_val_tok = snli_val.map(
    preprocess_snli,
    batched=True,
    remove_columns=snli_val.column_names,
)

snli_train_tok.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
snli_val_tok.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

snli_train_loader = DataLoader(
    snli_train_tok,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

snli_loader = DataLoader(
    snli_val_tok,
    batch_size=BATCH_SIZE,
    shuffle=False,
)
# =========================================================
# Noise helpers
# =========================================================
def token_dropout(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    drop_prob: float,
    pad_id: int,
    bos_id: int = 0,
    eos_id: int = 2,
) -> torch.Tensor:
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
    if len(words) == 0:
        return text

    kept = [w for w in words if random.random() > noise_prob]
    if len(kept) == 0:
        kept = words[:1]
    return " ".join(kept)


# =========================================================
# Hyperbolic geometry
# =========================================================
def acosh(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x, min=1.0 + 1e-6)
    return torch.log(x + torch.sqrt(x * x - 1.0))


def expmap0(v: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    sqrt_k = torch.sqrt(kappa).clamp_min(EPS)
    v_norm = torch.norm(v, dim=-1, keepdim=True).clamp_min(EPS)
    scaled = sqrt_k * v_norm
    factor = torch.tanh(scaled) / (sqrt_k * v_norm)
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


# =========================================================
# Model
# =========================================================
class CurvEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = RobertaModel.from_pretrained("roberta-base", add_pooling_layer=False)
        hidden_size = self.encoder.config.hidden_size

        self.use_projection = bool(USE_PROJECTION)
        if self.use_projection:
            self.proj = nn.Linear(hidden_size, PROJ_DIM, bias=False)
            self.output_dim = PROJ_DIM
        else:
            self.proj = None
            self.output_dim = hidden_size

        self.classifier = nn.Linear(self.output_dim, 3)

        if LEARN_KAPPA:
            inv_softplus = math.log(math.exp(KAPPA_INIT) - 1.0) if KAPPA_INIT > 0 else -5.0
            self.kappa_param = nn.Parameter(torch.tensor(inv_softplus, dtype=DTYPE))
        else:
            self.register_buffer("kappa_fixed", torch.tensor(KAPPA_INIT, dtype=DTYPE))

    def kappa(self) -> torch.Tensor:
        if LEARN_KAPPA:
            k = F.softplus(self.kappa_param) + 1e-6
            return torch.clamp(k, KAPPA_MIN, KAPPA_MAX)
        return self.kappa_fixed

    def mean_pool(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
        summed = (last_hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return summed / denom

    def forward(self, input_ids, attention_mask, return_logits=False):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        v = self.mean_pool(out.last_hidden_state, attention_mask)

        if self.proj is not None:
            v = self.proj(v)

        if return_logits:
            logits = self.classifier(v)
            return v, logits

        return v


model = CurvEncoder().to(DEVICE)
optimizer = AdamW(model.parameters(), lr=LR)
print("Has classifier:", hasattr(model, "classifier"))
print(model.classifier)

# =========================================================
# Loss
# =========================================================
def contrastive_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    kappa: torch.Tensor,
    tau: float,
    geometry: str,
) -> torch.Tensor:
    # Euclidean-style loss for euclid and hyp_proj
    if geometry in {"euclid", "hyp_proj"}:
        z1n = F.normalize(z1, dim=-1)
        z2n = F.normalize(z2, dim=-1)
        logits = (z1n @ z2n.t()) / tau
    else:
        dmat = poincare_dist_matrix(z1, z2, kappa)
        logits = -torch.log1p(dmat) / tau

    labels = torch.arange(z1.size(0), device=z1.device)
    loss_a = F.cross_entropy(logits, labels)
    loss_b = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_a + loss_b)


# =========================================================
# Evaluation
# =========================================================
@torch.no_grad()
def evaluate_stsb(noise_prob: float = 0.0, batch_size: int = 256) -> float:
    model.eval()
    kappa = model.kappa()

    s1 = [corrupt_sentence("" if x is None else str(x), noise_prob) for x in val_raw["sentence1"]]
    s2 = [corrupt_sentence("" if x is None else str(x), noise_prob) for x in val_raw["sentence2"]]
    gold = np.array(val_raw["label"], dtype=np.float32)

    preds = []
    for i in range(0, len(s1), batch_size):
        b1 = s1[i:i + batch_size]
        b2 = s2[i:i + batch_size]

        t1 = tokenizer(b1, truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")
        t2 = tokenizer(b2, truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")

        v1 = model(t1["input_ids"].to(DEVICE), t1["attention_mask"].to(DEVICE))
        v2 = model(t2["input_ids"].to(DEVICE), t2["attention_mask"].to(DEVICE))

        if GEOMETRY == "euclid":
            sim = F.cosine_similarity(v1, v2)
            preds.extend(sim.detach().cpu().numpy().tolist())
        else:
            v1 = F.normalize(v1, dim=-1)
            v2 = F.normalize(v2, dim=-1)
            z1 = expmap0(v1, kappa)
            z2 = expmap0(v2, kappa)
            if GEOMETRY == "hyp_proj":
                sim = F.cosine_similarity(z1, z2)
                preds.extend(sim.detach().cpu().numpy().tolist())
            else:
                d = poincare_dist_matrix(z1, z2, kappa).diag()
                preds.extend((-d).detach().cpu().numpy().tolist())

    corr = spearmanr(np.array(preds), gold).correlation
    return 0.0 if corr is None else float(corr)


@torch.no_grad()
def evaluate_stsb_with_eval_noise(noise_prob: float, batch_size: int = 256) -> float:
    model.eval()
    kappa = model.kappa()

    s1 = [("" if x is None else str(x)) for x in val_raw["sentence1"]]
    s2 = [("" if x is None else str(x)) for x in val_raw["sentence2"]]
    gold = np.array(val_raw["label"], dtype=np.float32)

    preds = []
    for i in range(0, len(s1), batch_size):
        b1 = s1[i:i + batch_size]
        b2 = s2[i:i + batch_size]

        t1 = tokenizer(b1, truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")
        t2 = tokenizer(b2, truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")

        ids1 = t1["input_ids"].to(DEVICE)
        m1 = t1["attention_mask"].to(DEVICE)
        ids2 = t2["input_ids"].to(DEVICE)
        m2 = t2["attention_mask"].to(DEVICE)

        pad_id = tokenizer.pad_token_id
        ids1_n = token_dropout(ids1, m1, noise_prob, pad_id=pad_id)
        ids2_n = token_dropout(ids2, m2, noise_prob, pad_id=pad_id)

        v1 = model(ids1_n, m1)
        v2 = model(ids2_n, m2)

        if GEOMETRY == "euclid":
            sim = F.cosine_similarity(v1, v2)
            preds.extend(sim.detach().cpu().numpy().tolist())
        else:
            z1 = expmap0(v1, kappa)
            z2 = expmap0(v2, kappa)
            if GEOMETRY == "hyp_proj":
                sim = F.cosine_similarity(z1, z2)
                preds.extend(sim.detach().cpu().numpy().tolist())
            else:
                d = poincare_dist_matrix(z1, z2, kappa).diag()
                preds.extend((-d).detach().cpu().numpy().tolist())

    corr = spearmanr(np.array(preds), gold).correlation
    return 0.0 if corr is None else float(corr)

@torch.no_grad()
def evaluate_snli():
    model.eval()
    correct = 0
    total = 0

    for batch in snli_loader:
        ids = batch["input_ids"].to(DEVICE)
        mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        v, logits = model(ids, mask, return_logits=True)

        preds = torch.argmax(logits, dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return correct / total

#ADD TRAIN FUNCTION RIGHT HERE
def train_snli_classifier(epochs=1):
    model.train()
    optimizer_cls = torch.optim.Adam(model.classifier.parameters(), lr=1e-4)

    for epoch in range(epochs):
        for batch in snli_train_loader:
            ids = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            _, logits = model(ids, mask, return_logits=True)
            loss = F.cross_entropy(logits, labels)

            optimizer_cls.zero_grad()
            loss.backward()
            optimizer_cls.step()

# =========================================================
# Checkpointing
# =========================================================
def save_best(epoch: int, spearman: float):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "spearman": float(spearman),
            "kappa": float(model.kappa().detach().cpu()),
            "config": {
                "SEED": SEED,
                "GEOMETRY": GEOMETRY,
                "LEARN_KAPPA": LEARN_KAPPA,
                "KAPPA_INIT": KAPPA_INIT,
                "TAU": TAU,
                "BATCH_SIZE": BATCH_SIZE,
                "LR": LR,
                "EPOCHS": EPOCHS,
                "MAX_LEN": MAX_LEN,
                "AUG_TOKEN_DROPOUT": AUG_TOKEN_DROPOUT,
                "USE_PROJECTION": USE_PROJECTION,
                "PROJ_DIM": PROJ_DIM,
            },
        },
        CKPT_PATH,
    )


# =========================================================
# Training
# =========================================================
best = -1.0
bad_epochs = 0
pad_id = tokenizer.pad_token_id

for epoch in range(1, EPOCHS + 1):
    model.train()
    total = 0.0

    for step, batch in enumerate(train_loader, start=1):
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)

        ids_a = token_dropout(input_ids, attention_mask, AUG_TOKEN_DROPOUT, pad_id=pad_id)
        ids_b = token_dropout(input_ids, attention_mask, AUG_TOKEN_DROPOUT, pad_id=pad_id)

        v = model(ids_a, attention_mask)
        v_pos = model(ids_b, attention_mask)

        kappa = model.kappa()

        if GEOMETRY == "euclid":
            z = v
            z_pos = v_pos
        else:
            v = F.normalize(v, dim=-1)
            v_pos = F.normalize(v_pos, dim=-1)
            z = expmap0(v, kappa)
            z_pos = expmap0(v_pos, kappa)

        loss = contrastive_loss(z, z_pos, kappa, TAU, GEOMETRY)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total += loss.item()

        if step % 50 == 0:
            if GEOMETRY == "euclid":
                print(f"Epoch {epoch} Step {step} | Loss {total/step:.4f}")
            else:
                print(
                    f"Epoch {epoch} Step {step} | Loss {total/step:.4f} "
                    f"| kappa {float(kappa.detach().cpu()):.6f}"
                )

    sp = evaluate_stsb(noise_prob=0.0)

    if GEOMETRY == "euclid":
        print(f"Epoch {epoch} DONE | AvgLoss {total/step:.4f} | STS Spearman {sp:.4f} | Best {best:.4f}")
    else:
        print(
            f"Epoch {epoch} DONE | AvgLoss {total/step:.4f} | STS Spearman {sp:.4f} "
            f"| Best {best:.4f} | kappa {float(model.kappa().detach().cpu()):.6f}"
        )

    if sp > best + MIN_DELTA:
        best = sp
        bad_epochs = 0
        save_best(epoch, sp)
        print(f"  -> Saved new best checkpoint to {CKPT_PATH}")
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print(f"  -> Early stopping (no improvement for {bad_epochs} epoch(s))")
            break

print("\nBest Validation Spearman:", best)
print(f"Best checkpoint saved at: {CKPT_PATH}")

ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(ckpt["model_state_dict"])
final_sp = evaluate_stsb(noise_prob=0.0)

print("Loaded best ckpt epoch:", ckpt["epoch"], "saved spearman:", ckpt["spearman"])
print("Re-evaluated Spearman from loaded best:", final_sp)

print("\n=== Noise Robustness Evaluation (Word Dropout) ===")
for noise in NOISE_LEVELS:
    sp_noise = evaluate_stsb(noise_prob=noise)
    print(f"Noise {int(noise*100)}% -> Spearman: {sp_noise:.6f}")

print("\n=== Noise Robustness Evaluation (Token Dropout) ===")
for noise in NOISE_LEVELS:
    sp_noise = evaluate_stsb_with_eval_noise(noise)
    print(f"Noise {int(noise*100)}% -> Spearman: {sp_noise:.6f}")

# ADD THIS RIGHT HERE (END OF SCRIPT)
print("\n=== SNLI Evaluation ===")
snli_acc = evaluate_snli()
print(f"SNLI Accuracy: {snli_acc:.4f}")