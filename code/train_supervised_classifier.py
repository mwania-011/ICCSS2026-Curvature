import argparse
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, default_data_collator


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


TASK_META: Dict[str, Dict[str, object]] = {
    "snli": {
        "loader": lambda: load_dataset("snli"),
        "train_key": "train",
        "val_key": "validation",
        "text_keys": ("premise", "hypothesis"),
        "num_labels": 3,
        "metric_name": "accuracy",
        "filter_invalid": True,
    },
    "mnli": {
        "loader": lambda: load_dataset("glue", "mnli"),
        "train_key": "train",
        "val_key": "validation_matched",
        "text_keys": ("premise", "hypothesis"),
        "num_labels": 3,
        "metric_name": "accuracy",
        "filter_invalid": False,
    },
    "sst2": {
        "loader": lambda: load_dataset("glue", "sst2"),
        "train_key": "train",
        "val_key": "validation",
        "text_keys": ("sentence",),
        "num_labels": 2,
        "metric_name": "accuracy",
        "filter_invalid": False,
    },
    "agnews": {
        "loader": lambda: load_dataset("ag_news"),
        "train_key": "train",
        "val_key": "test",
        "text_keys": ("text",),
        "num_labels": 4,
        "metric_name": "accuracy",
        "filter_invalid": False,
    },
}


@dataclass
class Config:
    task: str = "snli"
    model_name: str = "roberta-base"
    seed: int = 0
    batch_size: int = 32
    epochs: int = 3
    lr: float = 2e-5
    max_len: int = 128
    output_dir: str = "outputs/supervised"
    use_subset: bool = False
    train_subset: int = 50000
    val_subset: int = 5000


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=list(TASK_META.keys()), required=True)
    parser.add_argument("--model_name", default="roberta-base")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--use_subset", action="store_true")
    parser.add_argument("--train_subset", type=int, default=50000)
    parser.add_argument("--val_subset", type=int, default=5000)
    args = parser.parse_args()
    return Config(**vars(args))


def prepare_dataset(cfg: Config, tokenizer):
    meta = TASK_META[cfg.task]
    ds = meta["loader"]()
    train = ds[meta["train_key"]]
    val = ds[meta["val_key"]]

    if meta["filter_invalid"]:
        train = train.filter(lambda x: x["label"] != -1)
        val = val.filter(lambda x: x["label"] != -1)

    if cfg.use_subset:
        train = train.select(range(min(cfg.train_subset, len(train))))
        val = val.select(range(min(cfg.val_subset, len(val))))

    text_keys: Tuple[str, ...] = meta["text_keys"]

    def preprocess(examples):
        if len(text_keys) == 1:
            enc = tokenizer(
                ["" if x is None else str(x) for x in examples[text_keys[0]]],
                truncation=True,
                padding="max_length",
                max_length=cfg.max_len,
            )
        else:
            enc = tokenizer(
                ["" if x is None else str(x) for x in examples[text_keys[0]]],
                ["" if x is None else str(x) for x in examples[text_keys[1]]],
                truncation=True,
                padding="max_length",
                max_length=cfg.max_len,
            )
        enc["labels"] = examples["label"]
        return enc

    train_tok = train.map(preprocess, batched=True, remove_columns=train.column_names)
    val_tok = val.map(preprocess, batched=True, remove_columns=val.column_names)
    train_tok.set_format(type="torch")
    val_tok.set_format(type="torch")
    return train_tok, val_tok, int(meta["num_labels"])


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        total_loss += float(out.loss.item())
        preds = out.logits.argmax(dim=-1)
        labels = batch["labels"]
        correct += int((preds == labels).sum().item())
        total += int(labels.size(0))
    return correct / max(total, 1), total_loss / max(len(loader), 1)


def main():
    cfg = parse_args()
    outdir = Path(cfg.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    train_tok, val_tok, num_labels = prepare_dataset(cfg, tokenizer)
    train_loader = DataLoader(train_tok, batch_size=cfg.batch_size, shuffle=True, collate_fn=default_data_collator)
    val_loader = DataLoader(val_tok, batch_size=max(cfg.batch_size, 64), shuffle=False, collate_fn=default_data_collator)

    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, num_labels=num_labels).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr)

    print(json.dumps(asdict(cfg), indent=2))
    print("Device:", device)
    print("Num labels:", num_labels)

    best_acc = 0.0
    ckpt_path = outdir / "best.pt"
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            if step % 500 == 0:
                print(f"Epoch {epoch} Step {step} | TrainLoss {total_loss / step:.4f}")

        val_acc, val_loss = evaluate(model, val_loader, device)
        print(f"Epoch {epoch} DONE | TrainLoss {total_loss / max(step,1):.4f} | ValLoss {val_loss:.4f} | Accuracy {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> Saved best checkpoint to {ckpt_path}")

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    final_acc, final_loss = evaluate(model, val_loader, device)
    payload = {"config": asdict(cfg), "metrics": {"accuracy": final_acc, "loss": final_loss, "best_validation_accuracy": best_acc}}
    with open(outdir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("\nFinal metrics")
    print(json.dumps(payload["metrics"], indent=2))


if __name__ == "__main__":
    main()
