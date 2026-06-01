import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# Load data
# =========================
df = pd.read_csv("final_eval_multiseed.csv")

order = ["clean", "token20", "token40", "typo20", "real_noise"]
labels = ["Clean", "Token-20%", "Token-40%", "Typo-20%", "Real Noise"]
x = np.arange(len(order))

ours = df[df["model"].str.contains("Ours_s")].copy()
sbert = df[df["model"] == "SBERT"].set_index("noise").loc[order]
simcse = df[df["model"] == "SimCSE"].set_index("noise").loc[order]

mean_ours = ours.groupby("noise", observed=False).mean(numeric_only=True).loc[order]

# =========================
# Plot setup
# =========================
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 11,
})

fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))

def draw_panel(ax, metric, title, ylabel):
    box_data = [
        ours[ours["noise"] == n][metric].values
        for n in order
    ]

    ax.boxplot(
        box_data,
        positions=x,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(facecolor="white", edgecolor="black", linewidth=1.1, alpha=0.55),
        medianprops=dict(color="black", linewidth=1.3),
        whiskerprops=dict(color="black", linewidth=1.0, alpha=0.75),
        capprops=dict(color="black", linewidth=1.0, alpha=0.75),
    )

    ax.plot(
        x,
        mean_ours[metric].values,
        marker="o",
        linewidth=2.4,
        markersize=6,
        label="Ours",
        zorder=3,
    )

    ax.plot(
        x,
        sbert[metric].values,
        marker="o",
        linestyle="--",
        linewidth=1.8,
        markersize=5,
        label="SBERT",
        zorder=2,
    )

    ax.plot(
        x,
        simcse[metric].values,
        marker="o",
        linestyle=":",
        linewidth=1.8,
        markersize=5,
        label="SimCSE",
        zorder=2,
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.grid(axis="y", linestyle="-", linewidth=0.4, alpha=0.35)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

draw_panel(
    axes[0],
    "STS_B_Spearman",
    "(a) Semantic Similarity",
    "STS-B Spearman",
)

draw_panel(
    axes[1],
    "SciFact_nDCG@10",
    "(b) Retrieval Performance",
    "nDCG@10",
)

handles, labels_legend = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels_legend,
    loc="lower center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, -0.02),
)

plt.tight_layout(rect=[0, 0.08, 1, 1])

plt.savefig("Fig_Final_Robustness_Panel.png", dpi=400, bbox_inches="tight")
plt.savefig("Fig_Final_Robustness_Panel.pdf", bbox_inches="tight")

