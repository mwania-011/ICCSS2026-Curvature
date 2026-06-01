import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("final_eval_multiseed.csv")

order = ["clean", "token20", "token40", "typo20", "real_noise"]
labels = ["Clean", "Token-20%", "Token-40%", "Typo-20%", "Real Noise"]
x = np.arange(len(order))

ours = df[df["model"].str.contains("Ours_s")]
sbert = df[df["model"] == "SBERT"].set_index("noise").loc[order]
simcse = df[df["model"] == "SimCSE"].set_index("noise").loc[order]

mean_ours = ours.groupby("noise", observed=False).mean(numeric_only=True).loc[order]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
})

fig, axes = plt.subplots(2, 2, figsize=(10.5, 7))

# =========================
# (a) Line STS
# =========================
ax = axes[0,0]
ax.plot(x, mean_ours["STS_B_Spearman"], marker="o", linewidth=2, label="Ours")
ax.plot(x, sbert["STS_B_Spearman"], "--o", label="SBERT")
ax.plot(x, simcse["STS_B_Spearman"], ":o", label="SimCSE")
ax.set_title("(a) Semantic Similarity (STS-B)")
ax.set_ylabel("Spearman")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=25)

# =========================
# (b) Line Retrieval
# =========================
ax = axes[0,1]
ax.plot(x, mean_ours["SciFact_nDCG@10"], marker="o", linewidth=2, label="Ours")
ax.plot(x, sbert["SciFact_nDCG@10"], "--o", label="SBERT")
ax.plot(x, simcse["SciFact_nDCG@10"], ":o", label="SimCSE")
ax.set_title("(b) Retrieval (nDCG@10)")
ax.set_ylabel("nDCG@10")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=25)

# =========================
# (c) Box STS
# =========================
ax = axes[1,0]
box_data = [ours[ours["noise"] == n]["STS_B_Spearman"].values for n in order]

ax.boxplot(
    box_data,
    labels=labels,
    patch_artist=True,
    showfliers=False,
    boxprops=dict(facecolor="white", edgecolor="black"),
    medianprops=dict(color="black"),
)
means = [np.mean(v) for v in box_data]
ax.plot(range(1, len(order)+1), means, "o-", label="Mean")
ax.set_title("(c) Stability (STS-B)")
ax.set_ylabel("Spearman")
ax.tick_params(axis="x", rotation=25)

# =========================
# (d) Box Retrieval
# =========================
ax = axes[1,1]
box_data = [ours[ours["noise"] == n]["SciFact_nDCG@10"].values for n in order]

ax.boxplot(
    box_data,
    labels=labels,
    patch_artist=True,
    showfliers=False,
    boxprops=dict(facecolor="white", edgecolor="black"),
    medianprops=dict(color="black"),
)
means = [np.mean(v) for v in box_data]
ax.plot(range(1, len(order)+1), means, "o-", label="Mean")
ax.set_title("(d) Stability (nDCG@10)")
ax.set_ylabel("nDCG@10")
ax.tick_params(axis="x", rotation=25)

# clean style
for ax in axes.flatten():
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="-", alpha=0.3)

# shared legend
handles, labels_legend = axes[0,0].get_legend_handles_labels()
fig.legend(handles, labels_legend, loc="lower center", ncol=3, frameon=False)

plt.tight_layout(rect=[0, 0.05, 1, 1])

plt.savefig("Fig_4Panel_Final.png", dpi=400, bbox_inches="tight")
plt.savefig("Fig_4Panel_Final.pdf", bbox_inches="tight")
