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

mean_ours = (
    ours.groupby("noise", observed=False)
    .mean(numeric_only=True)
    .loc[order]
)

# =========================
# Publication-quality style
# =========================
plt.style.use("default")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "axes.labelweight": "bold",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(
    1, 2,
    figsize=(11.2, 4.6),
    dpi=300
)

# =========================
# Colors
# =========================
c_ours = "#1f77b4"
c_sbert = "#ff7f0e"
c_simcse = "#2ca02c"

# =========================
# Panel plotting function
# =========================
def draw_panel(ax, metric, title, ylabel, ylim=None):

    # ---- boxplots for ours (multi-seed variance)
    box_data = [
        ours[ours["noise"] == n][metric].values
        for n in order
    ]

    ax.boxplot(
        box_data,
        positions=x,
        widths=0.24,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(
            facecolor="white",
            edgecolor="black",
            linewidth=1.0,
            alpha=0.85
        ),
        medianprops=dict(
            color="black",
            linewidth=1.3
        ),
        whiskerprops=dict(
            color="black",
            linewidth=0.9
        ),
        capprops=dict(
            color="black",
            linewidth=0.9
        ),
    )

    # ---- ours
    ax.plot(
        x,
        mean_ours[metric].values,
        color=c_ours,
        marker="o",
        markersize=7,
        linewidth=2.8,
        label="Ours",
        zorder=4,
    )

    # ---- sbert
    ax.plot(
        x,
        sbert[metric].values,
        color=c_sbert,
        marker="o",
        markersize=6,
        linewidth=2.2,
        linestyle="--",
        label="SBERT",
        zorder=3,
    )

    # ---- simcse
    ax.plot(
        x,
        simcse[metric].values,
        color=c_simcse,
        marker="o",
        markersize=6,
        linewidth=2.2,
        linestyle=":",
        label="SimCSE",
        zorder=3,
    )

    # ---- labels
    ax.set_title(title, pad=10)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")

    # ---- cleaner journal grid
    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.55,
        alpha=0.35
    )

    # ---- remove clutter
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ---- better spacing
    ax.margins(x=0.04)

    if ylim:
        ax.set_ylim(ylim)


# =========================
# Draw panels
# =========================
draw_panel(
    axes[0],
    "STS_B_Spearman",
    "(a) Semantic Similarity",
    "STS-B Spearman",
    ylim=(0.35, 0.91)
)

draw_panel(
    axes[1],
    "SciFact_nDCG@10",
    "(b) Retrieval Performance",
    "nDCG@10",
    ylim=(0.03, 0.68)
)

# =========================
# Shared legend
# =========================
handles, legend_labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    legend_labels,
    loc="lower center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, -0.02),
    columnspacing=1.8,
    handlelength=2.2
)

# =========================
# Layout
# =========================
plt.tight_layout(rect=[0, 0.09, 1, 1])

# =========================
# Save high-quality outputs
# =========================
plt.savefig(
    "Fig_Final_Robustness_Panel_Journal.png",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

plt.savefig(
    "Fig_Final_Robustness_Panel_Journal.pdf",
    bbox_inches="tight",
    facecolor="white"
)

plt.close()