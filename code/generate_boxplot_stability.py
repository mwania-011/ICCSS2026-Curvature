import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("final_eval_multiseed.csv")

order = ["clean", "token20", "token40", "typo20", "real_noise"]
labels = ["Clean", "Token-20%", "Token-40%", "Typo-20%", "Real Noise"]

ours = df[df["model"].str.contains("Ours_s")].copy()

metrics = [
    ("STS_B_Spearman", "(a) Semantic Similarity", "STS-B Spearman"),
    ("SciFact_nDCG@10", "(b) Retrieval Performance", "nDCG@10"),
]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 11,
})

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

for ax, (metric, title, ylabel) in zip(axes, metrics):
    box_data = [
        ours[ours["noise"] == n][metric].values
        for n in order
    ]

    ax.boxplot(
        box_data,
        labels=labels,
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(facecolor="white", edgecolor="black", linewidth=1.2),
        medianprops=dict(color="black", linewidth=1.4),
        whiskerprops=dict(color="black", linewidth=1.1),
        capprops=dict(color="black", linewidth=1.1),
    )

    means = [np.mean(v) for v in box_data]
    ax.plot(
        range(1, len(order) + 1),
        means,
        marker="o",
        linewidth=1.6,
        markersize=5,
        label="Mean",
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", linestyle="-", linewidth=0.4, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

handles, labels_legend = axes[0].get_legend_handles_labels()
fig.legend(handles, labels_legend, loc="lower center", ncol=1, frameon=False)

plt.tight_layout(rect=[0, 0.08, 1, 1])

plt.savefig("Fig_Stability_Boxplots.png", dpi=400, bbox_inches="tight")
plt.savefig("Fig_Stability_Boxplots.pdf", bbox_inches="tight")
