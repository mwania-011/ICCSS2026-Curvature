import matplotlib.pyplot as plt

# -----------------------------
# Data (from your results)
# -----------------------------
noise_labels = ["Clean", "Token20", "Token40", "Typo20", "RealNoise"]
x = list(range(len(noise_labels)))

# STS
ours_sts = [0.914, 0.739, 0.588, 0.474, 0.583]
sbert_sts = [0.938, 0.766, 0.608, 0.327, 0.546]
simcse_sts = [0.928, 0.744, 0.484, 0.368, 0.598]

# Retrieval (nDCG@10)
ours_ndcg = [0.691, 0.619, 0.522, 0.252, 0.494]
sbert_ndcg = [0.783, 0.673, 0.514, 0.299, 0.585]
simcse_ndcg = [0.371, 0.308, 0.239, 0.086, 0.205]

# -----------------------------
# Global style (journal-like)
# -----------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10
})

# -----------------------------
# Create multi-panel figure
# -----------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# -------- (a) STS --------
ax = axes[0]

ax.plot(x, ours_sts, marker='o', linewidth=2.5, label='Ours')
ax.plot(x, sbert_sts, marker='o', linestyle='--', linewidth=1.8, label='SBERT')
ax.plot(x, simcse_sts, marker='o', linestyle=':', linewidth=1.8, label='SimCSE')

ax.set_title("(a) Semantic Similarity (STS-B)")
ax.set_xlabel("Noise Condition")
ax.set_ylabel("Spearman Correlation")
ax.set_xticks(x)
ax.set_xticklabels(noise_labels, rotation=20)
ax.grid(True, linewidth=0.5, alpha=0.6)

# -------- (b) Retrieval --------
ax = axes[1]

ax.plot(x, ours_ndcg, marker='o', linewidth=2.5, label='Ours')
ax.plot(x, sbert_ndcg, marker='o', linestyle='--', linewidth=1.8, label='SBERT')
ax.plot(x, simcse_ndcg, marker='o', linestyle=':', linewidth=1.8, label='SimCSE')

ax.set_title("(b) Retrieval (nDCG@10)")
ax.set_xlabel("Noise Condition")
ax.set_ylabel("nDCG@10")
ax.set_xticks(x)
ax.set_xticklabels(noise_labels, rotation=20)
ax.grid(True, linewidth=0.5, alpha=0.6)

# -----------------------------
# Shared legend (clean layout)
# -----------------------------
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)

# Adjust layout
plt.tight_layout(rect=[0, 0.1, 1, 1])

# Save (high resolution for journal)
plt.savefig("figure3_robustness_journal.png", dpi=400, bbox_inches='tight')

print("Saved: figure3_robustness_journal.png")