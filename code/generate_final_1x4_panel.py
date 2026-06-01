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
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
})

fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))

# (a) STS Line
ax = axes[0]
ax.plot(x, mean_ours["STS_B_Spearman"], marker="o", linewidth=2, label="Ours")
ax.plot(x, sbert["STS_B_Spearman"], "--o", label="SBERT")
ax.plot(x, simcse["STS_B_Spearman"], ":o", label="SimCSE")
ax.set_title("(a) STS-B")
ax.set_ylabel("Spearman")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=25)

# (b) Retrieval Line
ax = axes[1]
ax.plot(x, mean_ours["SciFact_nDCG@10"], marker="o", linewidth=2)
ax.plot(x, sbert["SciFact_nDCG@10"], "--o")
ax.plot(x, simcse["SciFact_nDCG@10"], ":o")
ax.set_title("(b) nDCG@10")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=25)

# (c) STS Box
ax = axes[2]
box_data = [ours[ours["noise"] == n]["STS_B_Spearman"].values for n in order]
ax.boxplot(
    box_data,
    labels=labels,
    showfliers=False,
    patch_artist=True,
    boxprops=dict(facecolor="white", edgecolor="black"),
    medianprops=dict(color="black"),
)
means = [np.mean(v) for v in box_data]
ax.plot(range(1, len(order)+1), means, "o-")
ax.set_title("(c) STS Stability")
ax.set_xticklabels(labels, rotation=25)

# (d) Retrieval Box
ax = axes[3]
box_data = [ours[ours["noise"] == n]["SciFact_nDCG@10"].values for n in order]
ax.boxplot(
    box_data,
    labels=labels,
    showfliers=False,
    patch_artist=True,
    boxprops=dict(facecolor="white", edgecolor="black"),
    medianprops=dict(color="black"),
)
means = [np.mean(v) for v in box_data]
ax.plot(range(1, len(order)+1), means, "o-")
ax.set_title("(d) nDCG Stability")
ax.set_xticklabels(labels, rotation=25)

# clean style
for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

# shared legend (only once)
handles, labels_legend = axes[0].get_legend_handles_labels()
fig.legend(handles, labels_legend, loc="lower center", ncol=3, frameon=False)

plt.tight_layout(rect=[0, 0.08, 1, 1])

plt.savefig("Fig_1x4_Final.png", dpi=400, bbox_inches="tight")
plt.savefig("Fig_1x4_Final.pdf", bbox_inches="tight")
