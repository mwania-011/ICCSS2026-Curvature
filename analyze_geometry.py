import torch
import numpy as np
import matplotlib.pyplot as plt

from train import model, expmap0, poincare_dist_matrix

@torch.no_grad()
def analyze(model, dataloader):
    model.eval()
    kappa = model.kappa()

    norms_clean = []
    norms_noisy = []

    for batch in dataloader:
        ids = batch["input_ids"].to("cuda")
        mask = batch["attention_mask"].to("cuda")

        v = model(ids, mask)
        z = expmap0(v, kappa)

        norms = torch.norm(z, dim=-1).cpu().numpy()
        norms_clean.extend(norms)

        # noisy version
        ids_noisy = ids.clone()
        ids_noisy[:, ::3] = 1  # crude noise
        v_n = model(ids_noisy, mask)
        z_n = expmap0(v_n, kappa)

        norms_n = torch.norm(z_n, dim=-1).cpu().numpy()
        norms_noisy.extend(norms_n)

    return np.array(norms_clean), np.array(norms_noisy)


def plot(norms_clean, norms_noisy):
    plt.hist(norms_clean, bins=50, alpha=0.6, label="clean")
    plt.hist(norms_noisy, bins=50, alpha=0.6, label="noisy")
    plt.legend()
    plt.title("Radial Distribution in Poincaré Ball")
    plt.savefig("radial_distribution.png", dpi=300)