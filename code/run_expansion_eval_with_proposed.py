import os
import random
import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from scipy.stats import spearmanr

from datasets import load_dataset
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModel


# ============================================================
# Noise functions
# ============================================================

def token_noise(text, prob=0.2):
    words = text.split()
    if len(words) <= 2:
        return text
    kept = [w for w in words if random.random() > prob]
    return " ".join(kept) if kept else text


def typo_noise(text, prob=0.15):
    chars = list(text)
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    for i in range(len(chars)):
        if chars[i].isalpha() and random.random() < prob:
            chars[i] = random.choice(alphabet)
    return "".join(chars)


def real_style_noise(text):
    text = typo_noise(text, prob=0.08)
    text = token_noise(text, prob=0.10)
    return text


# ============================================================
# Custom proposed model wrapper
# ============================================================

class ProposedRobertaEncoder(torch.nn.Module):
    def __init__(self, model_name="roberta-base", use_projection=True, proj_dim=768):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size

        self.proj = torch.nn.Linear(hidden, proj_dim, bias=False) if use_projection else None

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state

        # Use mean pooling first; switch to h[:, 0] only if needed
        mask = attention_mask.unsqueeze(-1)
        emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

        if self.proj is not None:
            emb = self.proj(emb)

        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        return emb


def clean_state_dict_keys(state_dict):
    new_state = {}

    for k, v in state_dict.items():
        nk = k

        # remove common wrappers
        for prefix in [
            "module.",
            "model.",
            "net.",
        ]:
            if nk.startswith(prefix):
                nk = nk[len(prefix):]

        # map possible encoder names to our wrapper
        if nk.startswith("roberta."):
            nk = "encoder." + nk
        elif nk.startswith("backbone."):
            nk = "encoder." + nk[len("backbone."):]
        elif nk.startswith("encoder.roberta."):
            nk = "encoder." + nk[len("encoder."):]
        elif nk.startswith("encoder.encoder."):
            nk = nk[len("encoder."):]
        elif nk.startswith("transformer."):
            nk = "encoder." + nk[len("transformer."):]

        # projection aliases
        if nk.startswith("proj."):
            nk = "projection." + nk[len("proj."):]
        elif nk.startswith("projector."):
            nk = "projection." + nk[len("projector."):]
        elif nk.startswith("projection_head."):
            nk = "projection." + nk[len("projection_head."):]

        new_state[nk] = v

    return new_state


def extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for key in [
            "model_state_dict",
            "state_dict",
            "model",
            "encoder_state_dict",
            "net_state_dict",
        ]:
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]

    return ckpt


def infer_projection_dim(state_dict):
    candidates = []

    for k, v in state_dict.items():
        if any(x in k.lower() for x in ["projection", "projector", "proj"]):
            if len(v.shape) == 2:
                candidates.append((k, v.shape))

    if not candidates:
        return None

    # Usually final projection layer has shape [proj_dim, hidden]
    last_key, last_shape = candidates[-1]
    return int(last_shape[0])


# ============================================================
# General encoder wrapper
# ============================================================

class EncoderWrapper:
    def __init__(self, label, model_name, device):
        self.label = label
        self.model_name = model_name
        self.device = device

        if os.path.exists(model_name):
            self.kind = "custom"
            self.tokenizer = AutoTokenizer.from_pretrained("roberta-base")

            ckpt = torch.load(model_name, map_location="cpu")
            state_dict = extract_state_dict(ckpt)
            state_dict = clean_state_dict_keys(state_dict)

            proj_dim = infer_projection_dim(state_dict)

            print(f"\nLoading custom checkpoint: {model_name}")
            print(f"Inferred projection dim: {proj_dim}")

            cfg = ckpt.get("config", {})
            use_projection = cfg.get("use_projection", "proj.weight" in state_dict)
            proj_dim = cfg.get("proj_dim", 768)

            self.model = ProposedRobertaEncoder(
                model_name=cfg.get("model_name", "roberta-base"),
                use_projection=use_projection,
                proj_dim=proj_dim
            )

            missing, unexpected = self.model.load_state_dict(state_dict, strict=False)

            print("Loaded full model with correct projection")
            print("Missing keys:", len(missing), missing[:10])
            print("Unexpected keys:", len(unexpected), unexpected[:10])

            if len(unexpected) > 0:
                print("First unexpected keys:", unexpected[:10])
            if len(missing) > 0:
                print("First missing keys:", missing[:10])

            self.model.to(device)
            self.model.eval()

        elif "sentence-transformers" in model_name or model_name.startswith("all-"):
            self.kind = "sentence_transformer"
            self.model = SentenceTransformer(model_name, device=device)

        else:
            self.kind = "hf"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name).to(device)
            self.model.eval()

    @torch.no_grad()
    def encode(self, texts, batch_size=64):
        if self.kind == "sentence_transformer":
            return self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

        all_embs = []

        for i in tqdm(range(0, len(texts), batch_size), desc=f"Encoding {self.label}"):
            batch = texts[i:i + batch_size]

            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            ).to(self.device)

            if self.kind == "custom":
                emb = self.model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"]
                )
            else:
                out = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1)
                emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)

            all_embs.append(emb.detach().cpu())

        return torch.cat(all_embs, dim=0).to(self.device)


# ============================================================
# STS-B evaluation
# ============================================================

def evaluate_stsb(model, noise_type=None, noise_prob=0.0, max_samples=None):
    ds = load_dataset("glue", "stsb", split="validation")

    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    s1 = list(ds["sentence1"])
    s2 = list(ds["sentence2"])
    labels = np.array(ds["label"]) / 5.0

    if noise_type == "token":
        s1 = [token_noise(x, noise_prob) for x in s1]
        s2 = [token_noise(x, noise_prob) for x in s2]
    elif noise_type == "typo":
        s1 = [typo_noise(x, noise_prob) for x in s1]
        s2 = [typo_noise(x, noise_prob) for x in s2]
    elif noise_type == "real":
        s1 = [real_style_noise(x) for x in s1]
        s2 = [real_style_noise(x) for x in s2]

    e1 = model.encode(s1)
    e2 = model.encode(s2)

    sims = torch.sum(e1 * e2, dim=1).detach().cpu().numpy()
    score = spearmanr(sims, labels).correlation

    return float(score)


# ============================================================
# SciFact retrieval evaluation
# ============================================================

def evaluate_retrieval_scifact(model, noise_type=None, noise_prob=0.0, max_queries=None):
    corpus_ds = load_dataset("BeIR/scifact", "corpus", split="corpus")
    query_ds = load_dataset("BeIR/scifact", "queries", split="queries")
    qrels_ds = load_dataset("BeIR/scifact-qrels", split="test")

    corpus_ids = [str(x) for x in corpus_ds["_id"]]
    corpus_texts = [
        (str(title) + " " + str(text)).strip()
        for title, text in zip(corpus_ds["title"], corpus_ds["text"])
    ]

    qrels = {}
    for qid, cid, score in zip(qrels_ds["query-id"], qrels_ds["corpus-id"], qrels_ds["score"]):
        if score > 0:
            qrels.setdefault(str(qid), set()).add(str(cid))

    query_ids_all = [str(x) for x in query_ds["_id"]]
    query_texts_all = list(query_ds["text"])

    filtered = [
        (qid, text)
        for qid, text in zip(query_ids_all, query_texts_all)
        if qid in qrels
    ]

    if max_queries:
        filtered = filtered[:max_queries]

    query_ids = [x[0] for x in filtered]
    query_texts = [x[1] for x in filtered]

    print("Valid queries:", len(query_ids))

    if len(query_ids) == 0:
        raise ValueError("No valid SciFact queries matched qrels. Dataset ID mismatch.")

    if noise_type == "token":
        query_texts = [token_noise(x, noise_prob) for x in query_texts]
    elif noise_type == "typo":
        query_texts = [typo_noise(x, noise_prob) for x in query_texts]
    elif noise_type == "real":
        query_texts = [real_style_noise(x) for x in query_texts]

    corpus_emb = model.encode(corpus_texts, batch_size=64)
    query_emb = model.encode(query_texts, batch_size=64)

    sim = util.cos_sim(query_emb, corpus_emb)

    ndcg10_scores = []
    recall100_scores = []
    corpus_id_array = np.array(corpus_ids)

    for i, qid in enumerate(query_ids):
        scores = sim[i].detach().cpu().numpy()
        ranking = np.argsort(-scores)

        top10 = corpus_id_array[ranking[:10]]
        top100 = corpus_id_array[ranking[:100]]
        relevant = qrels[qid]

        recall100_scores.append(len(set(top100) & relevant) / max(1, len(relevant)))

        dcg = 0.0
        for rank, cid in enumerate(top10, start=1):
            if str(cid) in relevant:
                dcg += 1.0 / np.log2(rank + 1)

        ideal_hits = min(len(relevant), 10)
        idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
        ndcg10_scores.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        "nDCG@10": float(np.mean(ndcg10_scores)),
        "Recall@100": float(np.mean(recall100_scores)),
    }

# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--output", type=str, default="expanded_results_with_proposed.csv")
    parser.add_argument("--max_sts_samples", type=int, default=None)
    parser.add_argument("--max_queries", type=int, default=None)

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    models = {
        "Proposed_SBERT_Robust": "/workspace/ICCSS2026/tier1_curvature_code/tier1_curvature_code/outputs/sbert_robust_s0/best.pt",
        "Euclidean_s0": "/workspace/ICCSS2026/tier1_curvature_code/tier1_curvature_code/outputs/euclid_s0/best.pt",
        "HyperbolicProj_s0": "/workspace/ICCSS2026/tier1_curvature_code/tier1_curvature_code/outputs/hyp_proj_s0/best.pt",

        "SimCSE": "princeton-nlp/sup-simcse-roberta-base",
        "SBERT": "sentence-transformers/all-mpnet-base-v2",
        
    }

    noise_settings = [
        ("clean", None, 0.0),
        ("token20", "token", 0.20),
        ("token40", "token", 0.40),
        ("typo20", "typo", 0.20),
        ("real_noise", "real", 0.0),
    ]

    rows = []

    for model_label, model_name in models.items():
        print("\n==============================")
        print("Evaluating:", model_label)
        print("Model:", model_name)
        print("==============================")

        try:
            model = EncoderWrapper(model_label, model_name, device)
        except Exception as e:
            print(f"FAILED TO LOAD {model_label}: {e}")
            continue

        for noise_label, noise_type, noise_prob in noise_settings:
            print("\nNoise setting:", noise_label)

            try:
                stsb_score = evaluate_stsb(
                    model,
                    noise_type=noise_type,
                    noise_prob=noise_prob,
                    max_samples=args.max_sts_samples
                )

                retrieval = evaluate_retrieval_scifact(
                    model,
                    noise_type=noise_type,
                    noise_prob=noise_prob,
                    max_queries=args.max_queries
                )

                row = {
                    "model": model_label,
                    "noise": noise_label,
                    "STS_B_Spearman": stsb_score,
                    "SciFact_nDCG@10": retrieval["nDCG@10"],
                    "SciFact_Recall@100": retrieval["Recall@100"],
                }

                print(row)
                rows.append(row)

                pd.DataFrame(rows).to_csv(args.output, index=False)

            except Exception as e:
                print(f"FAILED EVAL {model_label} / {noise_label}: {e}")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    print("\nFinal Results:")
    print(df)
    df.to_csv(args.output, index=False)

    print("\nSaved to:", args.output)


if __name__ == "__main__":
    main()