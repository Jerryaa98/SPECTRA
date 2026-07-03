#!/usr/bin/env python3
"""Extra t-SNE figure for NSynth-100 showing prototypes vs queries.
Queries are drawn as 'x' and class prototypes as 'o' (circles); t-SNE is fit on
queries+prototypes jointly per panel so both live in the same 2-D space.
2 rows (Baseline frozen / SPECTRA) x 5 progressive sessions, colour = class.
Run on HOST after the dump:  python3 make_tsne_proto.py
  -> figures/fig_tsne_nsynth_proto.{pdf,png}

House style: bold axis labels, no titles.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE

REPO = Path(__file__).resolve().parent
DATA = REPO / "figures/tsne_data"
OUT = REPO / "figures"
SESSIONS = range(5)
ROWS = [("frozen", "Baseline"), ("spectra", "SPECTRA (ours)")]

plt.rcParams.update({"font.size": 12, "axes.labelweight": "bold",
                     "figure.dpi": 120, "savefig.bbox": "tight"})

def tsne2d(X):
    n = len(X)
    perp = max(5, min(30, (n - 1) // 3))
    return TSNE(n_components=2, init="pca", perplexity=perp,
                random_state=0, learning_rate="auto").fit_transform(X.astype(np.float32))

def main():
    if not (DATA / "sess0_frozen_proto.npy").exists():
        print(f"[error] prototype dumps not found in {DATA} - re-run the TSNEdump job."); return
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for r, (key, rlabel) in enumerate(ROWS):
        for s in SESSIONS:
            ax = axes[r, s]
            Xq = np.load(DATA / f"sess{s}_{key}.npy");        yq = np.load(DATA / f"sess{s}_labels.npy")
            Xp = np.load(DATA / f"sess{s}_{key}_proto.npy");  yp = np.load(DATA / f"sess{s}_proto_labels.npy")
            nq = len(Xq)
            Z = tsne2d(np.concatenate([Xq, Xp], axis=0))          # joint embedding
            Zq, Zp = Z[:nq], Z[nq:]
            ax.scatter(Zq[:, 0], Zq[:, 1], c=yq, cmap="tab20", marker="x", s=14,
                       alpha=0.55, linewidths=0.6)
            ax.scatter(Zp[:, 0], Zp[:, 1], c=yp, cmap="tab20", marker="o", s=130,
                       edgecolors="black", linewidths=1.1)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 1: ax.set_xlabel(f"Session {s + 1}")
            if s == 0: ax.set_ylabel(rlabel)
    # shape legend (prototype vs query), under the figure
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor="gray",
                      markeredgecolor="black", markersize=11, label="Prototype"),
               Line2D([0], [0], marker="x", color="gray", linestyle="none",
                      markersize=9, label="Query")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.045),
               ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_tsne_nsynth_proto.{ext}")
    print("wrote figures/fig_tsne_nsynth_proto.pdf (+png)")

if __name__ == "__main__":
    main()
