import os, random, argparse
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


class RobustSentenceEncoder(nn.Module):
    def __init__(self, model_name="sentence-transformers/all-mpnet-base-v2", proj_dim=768):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size

        self.proj = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, proj_dim)
        )

        self.kappa_param = nn.Parameter(torch.tensor(0.01))

    def mean_pool(self, last_hidden, attention_mask):
        mask = attention_mask.unsqueeze(-1).float()
        return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        emb = self.mean_pool(out.last_hidden_state, attention_mask)
        emb = self.proj(emb)
        emb = F.normalize(emb, p=2, dim=1)
        return emb


def info_nce(z1, z2, tau=0.05):
    logits = torch.matmul(z1, z2.T) / tau
    labels = torch.arange(z1.size(0), device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def curvature_regularizer(z1, z2):
    d = torch.cdist(z1, z2, p=2)
    return torch.var(d)


def consistency_loss(z_clean, z_noisy):
    return 1.0 - F.cosine_similarity(z_clean, z_noisy, dim=1).mean()


@torch.no_grad()
def encode_texts(model, tokenizer, texts, device, batch_size=128, max_len=128):
    model.eval()
    embs = []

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
        embs.append(emb.cpu())

    return torch.cat(embs, dim=0)


@torch.no_grad()
def eval_stsb(model, tokenizer, device, max_len=128):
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

    parser.add_argument("--model_name", default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--output_dir", default="outputs/sbert_robust_s0")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max_len", type=int, default=128)

    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--aug_token_dropout", type=float, default=0.08)
    parser.add_argument("--train_noise_prob", type=float, default=0.05)
    parser.add_argument("--lambda_hyp", type=float, default=0.01)
    parser.add_argument("--lambda_cons", type=float, default=0.05)

    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = RobustSentenceEncoder(args.model_name).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    stsb = load_dataset("glue", "stsb", split="train")
    texts = list(stsb["sentence1"]) + list(stsb["sentence2"])
    texts = list(dict.fromkeys(texts))

    print("Training sentences:", len(texts))

    best = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []

        for x in tqdm(make_batches(texts, args.batch_size), desc=f"Epoch {epoch}"):
            x_pos = [token_dropout_text(t, args.aug_token_dropout) for t in x]
            x_noisy = [token_dropout_text(t, args.train_noise_prob) for t in x]

            enc_x = tokenizer(x, padding=True, truncation=True, max_length=args.max_len, return_tensors="pt").to(device)
            enc_pos = tokenizer(x_pos, padding=True, truncation=True, max_length=args.max_len, return_tensors="pt").to(device)
            enc_noisy = tokenizer(x_noisy, padding=True, truncation=True, max_length=args.max_len, return_tensors="pt").to(device)

            z = model(enc_x["input_ids"], enc_x["attention_mask"])
            z_pos = model(enc_pos["input_ids"], enc_pos["attention_mask"])
            z_noisy = model(enc_noisy["input_ids"], enc_noisy["attention_mask"])

            loss_con = info_nce(z, z_pos, args.tau)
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
        print(f"Loss: {np.mean(losses):.4f}")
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
