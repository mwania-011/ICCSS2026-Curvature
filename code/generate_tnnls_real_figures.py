import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

CSV_PATH = "/workspace/ICCSS2026/tier1_curvature_code/tier1_curvature_code/expanded_results_with_proposed.csv"
OUTPUT_DIR = "tnnls_real_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)

# -----------------------------
# NORMALIZE NOISE ORDER
# -----------------------------
noise_order = ["clean", "token20", "token40", "typo20", "real_noise"]

df["noise"] = pd.Categorical(df["noise"], categories=noise_order, ordered=True)

# Clean model names
def clean(m):
    m = str(m)
    if "Proposed" in m:
        return "Proposed"
    elif "Euclidean" in m:
        return "Euclidean"
    elif "SimCSE" in m:
        return "SimCSE"
    elif "SBERT" in m:
        return "SBERT"
    return m

df["model_clean"] = df["model"].apply(clean)

models = df["model_clean"].unique()

# -----------------------------
# FIG 1 — STS ROBUSTNESS CURVE
# -----------------------------
plt.figure(figsize=(6.5, 4.2))

for m in models:
    sub = df[df["model_clean"] == m].sort_values("noise")

    lw = 3 if m == "Proposed" else 2

    plt.plot(
        sub["noise"],
        sub["STS_B_Spearman"],
        marker='o',
        linewidth=lw,
        label=m
    )

plt.xlabel("Noise Type", fontsize=11)
plt.ylabel("STS Spearman", fontsize=11)
plt.title("STS Robustness under Different Noise Conditions", fontsize=11)

plt.grid(alpha=0.25)
plt.legend(frameon=False)
plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/fig1_sts_curve.pdf")
plt.savefig(f"{OUTPUT_DIR}/fig1_sts_curve.png", dpi=600)
plt.close()

# -----------------------------
# FIG 2 — RETRIEVAL CURVE
# -----------------------------
plt.figure(figsize=(6.5, 4.2))

for m in models:
    sub = df[df["model_clean"] == m].sort_values("noise")

    lw = 3 if m == "Proposed" else 2

    plt.plot(
        sub["noise"],
        sub["SciFact_nDCG@10"],
        marker='s',
        linewidth=lw,
        label=m
    )

plt.xlabel("Noise Type", fontsize=11)
plt.ylabel("nDCG@10", fontsize=11)
plt.title("Retrieval Robustness (SciFact)", fontsize=11)

plt.grid(alpha=0.25)
plt.legend(frameon=False)
plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/fig2_retrieval_curve.pdf")
plt.savefig(f"{OUTPUT_DIR}/fig2_retrieval_curve.png", dpi=600)
plt.close()

# -----------------------------
# FIG 3 — PANEL FIGURE (TNNLS)
# -----------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# STS
for m in models:
    sub = df[df["model_clean"] == m].sort_values("noise")

    lw = 3 if m == "Proposed" else 2

    axes[0].plot(
        sub["noise"],
        sub["STS_B_Spearman"],
        marker='o',
        linewidth=lw,
        label=m
    )

axes[0].set_title("(a) STS Robustness", fontweight="bold")
axes[0].set_ylabel("Spearman")
axes[0].grid(alpha=0.25)

# Retrieval
for m in models:
    sub = df[df["model_clean"] == m].sort_values("noise")

    lw = 3 if m == "Proposed" else 2

    axes[1].plot(
        sub["noise"],
        sub["SciFact_nDCG@10"],
        marker='s',
        linewidth=lw,
        label=m
    )

axes[1].set_title("(b) Retrieval Robustness", fontweight="bold")
axes[1].grid(alpha=0.25)

axes[1].legend(frameon=False, fontsize=8)

plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/fig_main_panel.pdf")
plt.savefig(f"{OUTPUT_DIR}/fig_main_panel.png", dpi=600)
plt.close()

print("DONE →", OUTPUT_DIR)
