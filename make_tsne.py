#!/usr/bin/env python3
"""t-SNE figure for NSynth-100: 2 rows (classical frozen embedding vs SPECTRA's
calibrated/projected embedding) x 5 columns (sessions), colour = class.
Reads the .npy dumped by `train.py --dump_embeddings figures/tsne_data`.
Run on HOST:  python3 make_tsne.py   ->  figures/fig_tsne_nsynth.{pdf,png}

House style: bold axis labels, no titles. (No per-class colour legend: up to
25 classes makes a legend impractical; sessions/method are labelled on the axes.)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

REPO = Path(__file__).resolve().parent
DATA = REPO / "figures/tsne_data"
OUT = REPO / "figures"
SESSIONS = range(5)
ROWS = [("frozen", "Frozen (classical)"), ("spectra", "SPECTRA (ours)")]

plt.rcParams.update({"font.size": 12, "axes.labelweight": "bold",
                     "figure.dpi": 120, "savefig.bbox": "tight"})

def tsne2d(X):
    n = len(X)
    perp = max(5, min(30, (n - 1) // 3))
    return TSNE(n_components=2, init="pca", perplexity=perp,
                random_state=0, learning_rate="auto").fit_transform(X.astype(np.float32))

def main():
    if not DATA.exists():
        print(f"[error] {DATA} not found - run the TSNEdump job first."); return
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for r, (key, rlabel) in enumerate(ROWS):
        for s in SESSIONS:
            ax = axes[r, s]
            fX = DATA / f"sess{s}_{key}.npy"; fY = DATA / f"sess{s}_labels.npy"
            if not (fX.exists() and fY.exists()):
                ax.text(0.5, 0.5, "missing", ha="center", va="center",
                        transform=ax.transAxes); ax.set_xticks([]); ax.set_yticks([]); continue
            X = np.load(fX); y = np.load(fY)
            Z = tsne2d(X)
            ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab20", s=6, alpha=0.7, linewidths=0)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 1:
                ax.set_xlabel(f"Session {s + 1}")
            if s == 0:
                ax.set_ylabel(rlabel)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_tsne_nsynth.{ext}")
    print("wrote figures/fig_tsne_nsynth.pdf (+png)")

if __name__ == "__main__":
    main()
