import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# =========================
# PATHS
# =========================
CSV_PATH = "/workspace/ICCSS2026/tier1_curvature_code/tier1_curvature_code/expanded_results_with_proposed.csv"
OUTPUT_DIR = "tnnls_camera_ready_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# LOAD
# =========================
df = pd.read_csv(CSV_PATH)

print("Loaded:", CSV_PATH)
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

# =========================
# MODEL CLEANING
# =========================
def clean_model_name(m):
    m = str(m)
    if "Proposed" in m:
        return "Proposed"
    if "SBERT" in m:
        return "SBERT"
    if "SimCSE" in m:
        return "SimCSE"
    if "Euclidean" in m:
        return "Euclidean"
    if "Hyperbolic" in m:
        return "Hyperbolic"
    return m

df["model_clean"] = df["model"].apply(clean_model_name)

# =========================
# MAIN FIGURE: TOKEN NOISE ONLY
# =========================
main_models = ["Proposed", "SBERT", "SimCSE"]
token_order = ["clean", "token20", "token40"]

token_df = df[
    df["noise"].isin(token_order) &
    df["model_clean"].isin(main_models)
].copy()

token_map = {
    "clean": 0,
    "token20": 20,
    "token40": 40
}

token_df["noise_level"] = token_df["noise"].map(token_map)
token_df = token_df.sort_values(["model_clean", "noise_level"])

# =========================
# STYLE
# =========================
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

style_map = {
    "Proposed": {"marker": "o", "linewidth": 2.8, "linestyle": "-"},
    "SBERT": {"marker": "s", "linewidth": 1.8, "linestyle": "--"},
    "SimCSE": {"marker": "^", "linewidth": 1.8, "linestyle": "--"},
    "Euclidean": {"marker": "D", "linewidth": 1.5, "linestyle": ":"},
    "Hyperbolic": {"marker": "v", "linewidth": 1.5, "linestyle": ":"}
}

# =========================
# FIGURE 1: MAIN TWO-PANEL
# =========================
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))

# Panel A: STS
ax = axes[0]
for model in main_models:
    sub = token_df[token_df["model_clean"] == model].sort_values("noise_level")
    st = style_map[model]
    ax.plot(
        sub["noise_level"],
        sub["STS_B_Spearman"],
        marker=st["marker"],
        linewidth=st["linewidth"],
        linestyle=st["linestyle"],
        markersize=4.8,
        label=model
    )

ax.set_title("(a) STS-B robustness", fontweight="bold")
ax.set_xlabel("Token corruption level (%)")
ax.set_ylabel("STS-B (Spearman’s ρ)")
ax.set_xticks([0, 20, 40])
ax.set_ylim(0.3, 0.95)
ax.grid(True, alpha=0.25, linewidth=0.5)

# Panel B: Retrieval
ax = axes[1]
for model in main_models:
    sub = token_df[token_df["model_clean"] == model].sort_values("noise_level")
    st = style_map[model]
    ax.plot(
        sub["noise_level"],
        sub["SciFact_nDCG@10"],
        marker=st["marker"],
        linewidth=st["linewidth"],
        linestyle=st["linestyle"],
        markersize=4.8,
        label=model
    )

ax.set_title("(b) Retrieval robustness", fontweight="bold")
ax.set_xlabel("Token corruption level (%)")
ax.set_ylabel("SciFact nDCG@10")
ax.set_xticks([0, 20, 40])
ax.set_yscale("log")
ax.grid(True, alpha=0.25, linewidth=0.5, which="both")

axes[1].legend(frameon=False, loc="best")

plt.tight_layout(w_pad=2.0)
plt.savefig(f"{OUTPUT_DIR}/fig1_token_noise_main_panel.pdf", bbox_inches="tight")
plt.savefig(f"{OUTPUT_DIR}/fig1_token_noise_main_panel.png", dpi=600, bbox_inches="tight")
plt.close()

# =========================
# FIGURE 2: ALL MODELS TOKEN NOISE APPENDIX
# =========================
all_models = ["Proposed", "Euclidean", "Hyperbolic", "SimCSE", "SBERT"]

all_token_df = df[
    df["noise"].isin(token_order) &
    df["model_clean"].isin(all_models)
].copy()

all_token_df["noise_level"] = all_token_df["noise"].map(token_map)

fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))

for metric, ylabel, title, ax in [
    ("STS_B_Spearman", "STS-B Spearman", "(a) STS-B", axes[0]),
    ("SciFact_nDCG@10", "SciFact nDCG@10", "(b) SciFact", axes[1])
]:
    for model in all_models:
        sub = all_token_df[all_token_df["model_clean"] == model].sort_values("noise_level")
        if sub.empty:
            continue
        st = style_map.get(model, {"marker": "o", "linewidth": 1.5, "linestyle": "--"})
        ax.plot(
            sub["noise_level"],
            sub[metric],
            marker=st["marker"],
            linewidth=st["linewidth"],
            linestyle=st["linestyle"],
            markersize=4.4,
            label=model
        )
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Token corruption level (%)")
    ax.set_ylabel(ylabel)
    ax.set_xticks([0, 20, 40])
    ax.grid(True, alpha=0.25, linewidth=0.5)

axes[1].set_yscale("log")
axes[1].legend(frameon=False, fontsize=7, loc="best")

plt.tight_layout(w_pad=2.0)
plt.savefig(f"{OUTPUT_DIR}/fig2_all_models_token_noise.pdf", bbox_inches="tight")
plt.savefig(f"{OUTPUT_DIR}/fig2_all_models_token_noise.png", dpi=600, bbox_inches="tight")
plt.close()

# =========================
# FIGURE 3: NOISE TYPE GENERALIZATION
# Separate categorical plot for clean, typo, real noise
# =========================
general_noise_order = ["clean", "typo20", "real_noise"]
general_labels = ["Clean", "Typo 20%", "Real noise"]

general_df = df[
    df["noise"].isin(general_noise_order) &
    df["model_clean"].isin(main_models)
].copy()

general_df["noise"] = pd.Categorical(
    general_df["noise"],
    categories=general_noise_order,
    ordered=True
)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))

for metric, ylabel, title, ax in [
    ("STS_B_Spearman", "STS-B Spearman", "(a) Semantic similarity", axes[0]),
    ("SciFact_nDCG@10", "SciFact nDCG@10", "(b) Retrieval", axes[1])
]:
    for model in main_models:
        sub = general_df[general_df["model_clean"] == model].sort_values("noise")
        st = style_map[model]
        ax.plot(
            range(len(general_noise_order)),
            sub[metric],
            marker=st["marker"],
            linewidth=st["linewidth"],
            linestyle=st["linestyle"],
            markersize=4.8,
            label=model
        )
    ax.set_title(title, fontweight="bold")
    ax.set_xticks(range(len(general_noise_order)))
    ax.set_xticklabels(general_labels)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25, linewidth=0.5)

axes[1].set_yscale("log")
axes[1].legend(frameon=False, fontsize=8, loc="best")

plt.tight_layout(w_pad=2.0)
plt.savefig(f"{OUTPUT_DIR}/fig3_typo_real_noise_generalization.pdf", bbox_inches="tight")
plt.savefig(f"{OUTPUT_DIR}/fig3_typo_real_noise_generalization.png", dpi=600, bbox_inches="tight")
plt.close()

# =========================
# FIGURE 4: ROBUSTNESS RETENTION
# Token40 / Clean ratio
# =========================
ret_df = all_token_df.pivot_table(
    index="model_clean",
    columns="noise",
    values=["STS_B_Spearman", "SciFact_nDCG@10"],
    aggfunc="mean"
)

rows = []
for model in all_models:
    if model not in ret_df.index:
        continue
    sts_clean = ret_df.loc[model, ("STS_B_Spearman", "clean")]
    sts_token40 = ret_df.loc[model, ("STS_B_Spearman", "token40")]
    ndcg_clean = ret_df.loc[model, ("SciFact_nDCG@10", "clean")]
    ndcg_token40 = ret_df.loc[model, ("SciFact_nDCG@10", "token40")]
    rows.append({
        "model": model,
        "STS retention": 100 * sts_token40 / sts_clean,
        "nDCG retention": 100 * ndcg_token40 / ndcg_clean if ndcg_clean > 0 else np.nan
    })

retention_df = pd.DataFrame(rows)

x = np.arange(len(retention_df))
width = 0.36

plt.figure(figsize=(7.2, 3.0))
plt.bar(x - width/2, retention_df["STS retention"], width, label="STS-B")
plt.bar(x + width/2, retention_df["nDCG retention"], width, label="SciFact")

plt.xticks(x, retention_df["model"], rotation=20, ha="right")
plt.ylabel("Retention at 40% token noise (%)")
plt.title("Relative robustness under severe token corruption")
plt.grid(axis="y", alpha=0.25, linewidth=0.5)
plt.legend(loc='upper right', frameon=False)

for i, v in enumerate(retention_df["STS retention"]):
    plt.text(i - width/2, v + 1.0, f"{v:.1f}", ha="center", fontsize=7)

for i, v in enumerate(retention_df["nDCG retention"]):
    if np.isfinite(v):
        plt.text(i + width/2, v + 1.0, f"{v:.1f}", ha="center", fontsize=7)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig4_retention_token40.pdf", bbox_inches="tight")
plt.savefig(f"{OUTPUT_DIR}/fig4_retention_token40.png", dpi=600, bbox_inches="tight")
plt.close()

# =========================
# SAVE CLEANED CSV USED FOR PLOTS
# =========================
df.to_csv(f"{OUTPUT_DIR}/plot_data_used.csv", index=False)

print("\nDONE.")
print("Figures saved in:", OUTPUT_DIR)
print("\nGenerated files:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    print(" -", f)
