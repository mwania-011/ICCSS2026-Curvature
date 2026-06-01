import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel

# =============================
# CONFIG
# =============================
MODEL_NAME = "roberta-base"
CHECKPOINT_PATH = "outputs/final_B_hyp005_s0/best.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================
# LOAD MODEL
# =============================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, clean_up_tokenization_spaces=True)
model = AutoModel.from_pretrained(MODEL_NAME)

state_dict = torch.load(CHECKPOINT_PATH, map_location="cpu")
if "model_state_dict" in state_dict:
    state_dict = state_dict["model_state_dict"]

model.load_state_dict(state_dict, strict=False)
model.to(DEVICE)
model.eval()

print("✅ Model loaded")

# =============================
# ENCODING FUNCTION
# =============================
def encode(sentence):
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True).to(DEVICE)
    with torch.no_grad():
        outputs = model(**inputs)

    emb = outputs.last_hidden_state.mean(dim=1).squeeze()
    emb = emb / (emb.norm(p=2) + 1e-8)  # normalize

    return emb.cpu().numpy()

# =============================
# NOISE FUNCTION
# =============================
def add_noise(sentence, drop_prob):
    tokens = sentence.split()
    noisy = [t for t in tokens if np.random.rand() > drop_prob]
    return " ".join(noisy) if len(noisy) > 0 else sentence

# =============================
# HYPERBOLIC FUNCTIONS
# =============================
def hyperbolic_map(x, c=0.05):
    norm = np.linalg.norm(x)
    return np.tanh(np.sqrt(c) * norm) * x / (np.sqrt(c) * norm + 1e-8)

def hyperbolic_distance(x, y, c=0.05):
    x_norm = np.linalg.norm(x)
    y_norm = np.linalg.norm(y)
    diff_norm = np.linalg.norm(x - y)

    num = 2 * diff_norm**2
    denom = (1 - c * x_norm**2) * (1 - c * y_norm**2)
    return np.arccosh(1 + num / (denom + 1e-8))

# =============================
# DATA (REPLACE WITH STS FOR FINAL PAPER)
# =============================
sentences = [
    "A man is playing guitar",
    "A woman is cooking food",
    "Children are playing in the park",
    "A dog is running in the field",
    "A person is riding a bicycle",
    "Two people are talking in a room",
    "A child is eating an apple",
    "Someone is driving a car",
]

# =============================
# NOISE ANALYSIS
# =============================
noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4]

euclidean_distances = []
hyperbolic_distances = []

print("🔍 Computing noise sensitivity...")

for noise in noise_levels:
    euc_vals = []
    hyp_vals = []

    for s in sentences:
        x = encode(s)
        s_noisy = add_noise(s, noise)
        x_noisy = encode(s_noisy)

        # Euclidean
        euc = np.linalg.norm(x - x_noisy)

        # Hyperbolic
        hx = hyperbolic_map(x)
        hx_noisy = hyperbolic_map(x_noisy)
        hyp = hyperbolic_distance(hx, hx_noisy)

        euc_vals.append(euc)
        hyp_vals.append(hyp)

    euclidean_distances.append(np.mean(euc_vals))
    hyperbolic_distances.append(np.mean(hyp_vals))

# =============================
# SEMANTIC SEPARATION
# =============================
print("🔍 Computing semantic separation...")

euclidean_sep = []
hyperbolic_sep = []

for i in range(len(sentences) - 1):
    x = encode(sentences[i])
    y = encode(sentences[i + 1])

    euc = np.linalg.norm(x - y)

    hx = hyperbolic_map(x)
    hy = hyperbolic_map(y)
    hyp = hyperbolic_distance(hx, hy)

    euclidean_sep.append(euc)
    hyperbolic_sep.append(hyp)

# =============================
# PLOTTING (TIER-1 STYLE)
# =============================
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
})

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

# -----------------------------
# (a) Noise Sensitivity
# -----------------------------
ax = axes[0]

noise_pct = [n * 100 for n in noise_levels]

euclidean_mean = np.array(euclidean_distances)
hyperbolic_mean = np.array(hyperbolic_distances)

# Placeholder std (replace with real later)
euclidean_std = euclidean_mean * 0.05
hyperbolic_std = hyperbolic_mean * 0.05

ax.plot(noise_pct, euclidean_mean, marker='o', label='Euclidean')
ax.fill_between(noise_pct, euclidean_mean - euclidean_std, euclidean_mean + euclidean_std, alpha=0.2)

ax.plot(noise_pct, hyperbolic_mean, marker='o', label='Hyperbolic')
ax.fill_between(noise_pct, hyperbolic_mean - hyperbolic_std, hyperbolic_mean + hyperbolic_std, alpha=0.2)

ax.set_title("(a) Noise Sensitivity")
ax.set_xlabel("Noise (%)")
ax.set_ylabel("Distance")
ax.grid(True, linestyle='--', alpha=0.5)

# -----------------------------
# (b) CDF
# -----------------------------
ax = axes[1]

def compute_cdf(data):
    data = np.sort(data)
    cdf = np.arange(len(data)) / float(len(data))
    return data, cdf

euc_sorted, euc_cdf = compute_cdf(euclidean_sep)
hyp_sorted, hyp_cdf = compute_cdf(hyperbolic_sep)

ax.plot(euc_sorted, euc_cdf, label="Euclidean")
ax.plot(hyp_sorted, hyp_cdf, label="Hyperbolic")

ax.set_title("(b) Distance CDF")
ax.set_xlabel("Distance")
ax.set_ylabel("CDF")
ax.grid(True, linestyle='--', alpha=0.5)

# -----------------------------
# (c) Separation
# -----------------------------
ax = axes[2]

euclidean_sorted = np.sort(euclidean_sep)
hyperbolic_sorted = np.sort(hyperbolic_sep)

x_axis = np.linspace(0, 1, len(euclidean_sorted))

ax.plot(x_axis, euclidean_sorted, label="Euclidean")
ax.plot(x_axis, hyperbolic_sorted, label="Hyperbolic")

ax.set_title("(c) Semantic Separation")
ax.set_xlabel("Percentile")
ax.set_ylabel("Distance")
ax.grid(True, linestyle='--', alpha=0.5)

# -----------------------------
# Shared legend
# -----------------------------
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=2)

plt.tight_layout(rect=[0, 0.15, 1, 1])
plt.savefig("figure_tier1_combined.png", dpi=500)
plt.close()

print("✅ Saved: figure_tier1_combined.png")