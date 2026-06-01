import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets import load_dataset
from transformers import RobertaTokenizer, RobertaModel
from torch.optim import AdamW
from torch.utils.data import DataLoader


# =========================================================
# Config
# =========================================================
SEED = int(os.getenv("SEED", 0))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 32))
EPOCHS = int(os.getenv("EPOCHS", 3))
LR = float(os.getenv("LR", 2e-5))
MAX_LEN = int(os.getenv("MAX_LEN", 128))
CKPT_PATH = os.getenv("CKPT_PATH", "best_snli.pt")
USE_SUBSET = int(os.getenv("USE_SUBSET", 0))
TRAIN_SUBSET = int(os.getenv("TRAIN_SUBSET", 50000))
VAL_SUBSET = int(os.getenv("VAL_SUBSET", 5000))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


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
print("SNLI Supervised Training | RoBERTa-base")
print("=" * 60)
print("Device:", DEVICE)
print("Seed:", SEED)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("Learning rate:", LR)
print("Max length:", MAX_LEN)
print("Checkpoint:", CKPT_PATH)
print("Use subset:", bool(USE_SUBSET))
if USE_SUBSET:
    print("Train subset:", TRAIN_SUBSET)
    print("Val subset:", VAL_SUBSET)
print("=" * 60)


# =========================================================
# Dataset
# =========================================================
tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
snli = load_dataset("snli")

# Remove unlabeled examples
snli_train = snli["train"].filter(lambda x: x["label"] != -1)
snli_val = snli["validation"].filter(lambda x: x["label"] != -1)

# Optional debugging subset
if USE_SUBSET:
    train_n = min(TRAIN_SUBSET, len(snli_train))
    val_n = min(VAL_SUBSET, len(snli_val))
    snli_train = snli_train.select(range(train_n))
    snli_val = snli_val.select(range(val_n))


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

train_loader = DataLoader(snli_train_tok, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(snli_val_tok, batch_size=max(BATCH_SIZE, 64), shuffle=False)


# =========================================================
# Model
# =========================================================
class SNLIModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = RobertaModel.from_pretrained("roberta-base", add_pooling_layer=False)
        hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Linear(hidden_size, 3)

    def mean_pool(self, last_hidden, attention_mask):
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
        summed = (last_hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return summed / denom

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        v = self.mean_pool(out.last_hidden_state, attention_mask)
        logits = self.classifier(v)
        return logits


model = SNLIModel().to(DEVICE)
optimizer = AdamW(model.parameters(), lr=LR)

print("Has classifier:", hasattr(model, "classifier"))
print(model.classifier)


# =========================================================
# Evaluation
# =========================================================
@torch.no_grad()
def evaluate_snli():
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0

    for batch in val_loader:
        ids = batch["input_ids"].to(DEVICE)
        mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        logits = model(ids, mask)
        loss = F.cross_entropy(logits, labels)

        preds = torch.argmax(logits, dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        total_loss += loss.item()

    acc = correct / total if total > 0 else 0.0
    avg_loss = total_loss / max(len(val_loader), 1)
    return acc, avg_loss


# =========================================================
# Training
# =========================================================
best_acc = 0.0

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0

    for step, batch in enumerate(train_loader, start=1):
        ids = batch["input_ids"].to(DEVICE)
        mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        logits = model(ids, mask)
        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if step % 500 == 0:
            print(f"Epoch {epoch} Step {step} | TrainLoss {total_loss / step:.4f}")

    val_acc, val_loss = evaluate_snli()
    print(
        f"Epoch {epoch} DONE | "
        f"TrainLoss {total_loss / max(step,1):.4f} | "
        f"ValLoss {val_loss:.4f} | "
        f"SNLI Acc {val_acc:.4f}"
    )

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), CKPT_PATH)
        print(f"  -> Saved best checkpoint to {CKPT_PATH}")


# =========================================================
# Final Evaluation
# =========================================================
print("\nBest Validation Accuracy:", best_acc)

model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
final_acc, final_loss = evaluate_snli()

print("Loaded best checkpoint:", CKPT_PATH)
print(f"Final SNLI Accuracy: {final_acc:.4f}")
print(f"Final SNLI Loss: {final_loss:.4f}")