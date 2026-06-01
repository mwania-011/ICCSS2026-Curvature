import os
import math
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from scipy.stats import spearmanr
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def token_dropout_text(text, prob=0.1):
    words = text.split()
    if len(words) <= 2:
        return text
    kept = [w for w in words if random.random() > prob]
    return " ".join(kept) if kept else text


from sentence_transformers import SentenceTransformer

class BetterContrastiveEncoder(nn.Module):
    def __init__(self, model_name="sentence-transformers/all-mpnet-base-v2", proj_dim=768):
        super().__init__()

        self.sbert = SentenceTransformer(model_name)
        hidden = self.sbert.get_sentence_embedding_dimension()

        self.proj = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, proj_dim)
        )

        self.kappa_param = nn.Parameter(torch.tensor(0.01))

    def forward(self, input_ids=None, attention_mask=None, texts=None):
        # SBERT handles tokenization internally
        emb = self.sbert.encode(texts, convert_to_tensor=True)

        emb = self.proj(emb)
        emb = F.normalize(emb, p=2, dim=1)
        return emb

def info_nce(z1, z2, tau=0.05):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    logits = torch.matmul(z1, z2.T) / tau
    labels = torch.arange(z1.size(0), device=z1.device)

    loss_a = F.cross_entropy(logits, labels)
    loss_b = F.cross_entropy(logits.T, labels)

    return 0.5 * (loss_a + loss_b)


def curvature_regularizer(z1, z2):
    # Lightweight stable geometry regularizer.
    # Encourages smooth pairwise structure without unstable hyperbolic ops.
    d_euc = torch.cdist(z1, z2, p=2)
    return torch.var(d_euc)


def consistency_loss(z_clean, z_noisy):
    return 1.0 - F.cosine_similarity(z_clean, z_noisy, dim=1).mean()


@torch.no_grad()
def encode_texts(model, tokenizer, texts, device, batch_size=128, max_len=64):
    model.eval()
    all_embs = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt"
        ).to(device)

        emb = model(enc["input_ids"], enc["attention_mask"])
        all_embs.append(emb.cpu())

    return torch.cat(all_embs, dim=0)


@torch.no_grad()
def eval_stsb(model, tokenizer, device, max_len=64):
    ds = load_dataset("glue", "stsb", split="validation")

    s1 = list(ds["sentence1"])
    s2 = list(ds["sentence2"])
    labels = np.array(ds["label"]) / 5.0

    e1 = encode_texts(model, tokenizer, s1, device, max_len=max_len)
    e2 = encode_texts(model, tokenizer, s2, device, max_len=max_len)

    sims = torch.sum(e1 * e2, dim=1).numpy()
    return spearmanr(sims, labels).correlation


def make_batches(data, batch_size):
    random.shuffle(data)
    for i in range(0, len(data), batch_size):
        yield data[i:i + batch_size]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name", default="roberta-base")
    parser.add_argument("--output_dir", default="outputs/fast_improved")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_len", type=int, default=64)

    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--aug_token_dropout", type=float, default=0.10)
    parser.add_argument("--train_noise_prob", type=float, default=0.05)

    parser.add_argument("--lambda_hyp", type=float, default=0.02)
    parser.add_argument("--lambda_cons", type=float, default=0.08)

    parser.add_argument("--train_limit", type=int, default=60000)

    args = parser.parse_args()

    set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = BetterContrastiveEncoder(args.model_name).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # Use STS-B train sentences as self-supervised data
    stsb = load_dataset("glue", "stsb", split="train")

    texts = list(stsb["sentence1"]) + list(stsb["sentence2"])
    texts = list(dict.fromkeys(texts))

    if args.train_limit:
        texts = texts[:args.train_limit]

    print("Training sentences:", len(texts))

    best = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []

        for batch_texts in tqdm(make_batches(texts, args.batch_size), desc=f"Epoch {epoch}"):
            x = batch_texts
            x_pos = [token_dropout_text(t, args.aug_token_dropout) for t in x]
            x_noisy = [token_dropout_text(t, args.train_noise_prob) for t in x]

            z = model(texts=x)
            z_pos = model(texts=x_pos)
            z_noisy = model(texts=x_noisy)
            loss_con = info_nce(z, z_pos, tau=args.tau)
            loss_hyp = curvature_regularizer(z, z_pos)
            loss_cons = consistency_loss(z, z_noisy)

            loss = loss_con + args.lambda_hyp * loss_hyp + args.lambda_cons * loss_cons

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            losses.append(loss.item())

        score = eval_stsb(model, tokenizer, device, max_len=args.max_len)

        print(f"\nEpoch {epoch}")
        print(f"Train loss: {np.mean(losses):.4f}")
        print(f"STS-B Spearman: {score:.4f}")

        ckpt = {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "spearman": score,
            "config": vars(args),
        }

        torch.save(ckpt, os.path.join(args.output_dir, "last.pt"))

        if score > best:
            best = score
            torch.save(ckpt, os.path.join(args.output_dir, "best.pt"))
            print("Saved best checkpoint.")

    print("\nBest STS-B:", best)
    print("Best checkpoint:", os.path.join(args.output_dir, "best.pt"))


if __name__ == "__main__":
    main()