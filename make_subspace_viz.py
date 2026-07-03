#!/usr/bin/env python3
"""Illustrate WHY subspace replay works, on real NSynth PENGI embeddings.
For a few classes we take K support points, find their SVD subspace, and draw:
  * the support points and class mean (prototype),
  * the SVD subspace (a line in 2-D / a plane in 3-D),
  * subspace replay samples  -> stay ON the subspace,
  * Gaussian replay samples   -> isotropic blob, ignore the subspace,
with the SAME total variance in the shown space, so the contrast is shape only.

Run on HOST (uses the already-dumped embeddings):
  python3 make_subspace_viz.py  -> figures/fig_replay_viz_2d.{pdf,png}
                                    figures/fig_replay_viz_3d.{pdf,png}
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from sklearn.decomposition import PCA

REPO = Path(__file__).resolve().parent
DATA = REPO / "figures/tsne_data"
OUT = REPO / "figures"
CLASSES = [0, 1, 2]          # three classes from session 0
K = 5                        # support shots per class
N_REPLAY = 80
COLORS = ["#d73027", "#4575b4", "#1a9850"]
rng = np.random.default_rng(0)

plt.rcParams.update({"font.size": 12, "axes.labelweight": "bold",
                     "figure.dpi": 120, "savefig.bbox": "tight"})

def load_supports():
    X = np.load(DATA / "sess0_frozen.npy"); y = np.load(DATA / "sess0_labels.npy")
    sup = {}
    for c in CLASSES:
        idx = np.where(y == c)[0]
        sup[c] = X[rng.choice(idx, K, replace=False)]   # K support points (1024-d)
    return sup

def fig_2d(sup, figsize=(9, 4.4), suffix=""):
    allsup = np.concatenate([sup[c] for c in CLASSES])
    P = PCA(2).fit(allsup)
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax in axes:
        ax.set_aspect("equal")
    for c, col in zip(CLASSES, COLORS):
        S = P.transform(sup[c])                       # [K,2]
        mu = S.mean(0)
        U, s, Vt = np.linalg.svd(S - mu, full_matrices=False)
        v1 = Vt[0]; sd1 = s[0] / np.sqrt(K - 1)       # principal axis + std
        # subspace replay: rank-1 along v1 (variance sd1^2)
        zr = rng.standard_normal(N_REPLAY)
        sub = mu + zr[:, None] * sd1 * v1[None, :]
        # gaussian replay: isotropic, matched total variance (sd1^2 over 2 dims)
        tau = sd1 / np.sqrt(2)
        gau = mu + rng.standard_normal((N_REPLAY, 2)) * tau
        # panel A: subspace
        a = axes[0]
        seg = np.array([mu - 2.5 * sd1 * v1, mu + 2.5 * sd1 * v1])
        a.plot(seg[:, 0], seg[:, 1], color=col, lw=1.5, ls="--", alpha=0.8, zorder=1)
        a.scatter(sub[:, 0], sub[:, 1], s=10, color=col, alpha=0.35, zorder=2)
        a.scatter(S[:, 0], S[:, 1], s=70, color=col, edgecolors="black", linewidths=1.0, zorder=4)
        a.scatter(*mu, marker="*", s=240, color=col, edgecolors="black", linewidths=1.0, zorder=5)
        # panel B: gaussian
        b = axes[1]
        b.add_patch(Ellipse(mu, 4 * tau, 4 * tau, fill=False, edgecolor=col, ls="--", lw=1.5, alpha=0.8))
        b.scatter(gau[:, 0], gau[:, 1], s=10, color=col, alpha=0.35, zorder=2)
        b.scatter(S[:, 0], S[:, 1], s=70, color=col, edgecolors="black", linewidths=1.0, zorder=4)
        b.scatter(*mu, marker="*", s=240, color=col, edgecolors="black", linewidths=1.0, zorder=5)
    for ax, lab in zip(axes, ["SVD subspace replay", "Gaussian replay"]):
        ax.set_xlabel(lab); ax.set_ylabel("")
        ax.set_xticks([]); ax.set_yticks([])
    # shared limits
    xl = (min(a.get_xlim()[0] for a in axes), max(a.get_xlim()[1] for a in axes))
    yl = (min(a.get_ylim()[0] for a in axes), max(a.get_ylim()[1] for a in axes))
    for ax in axes: ax.set_xlim(xl); ax.set_ylim(yl)
    from matplotlib.lines import Line2D
    leg = [Line2D([0],[0], marker="*", color="w", markerfacecolor="gray", markeredgecolor="k", markersize=14, label="prototype (mean)"),
           Line2D([0],[0], marker="o", color="w", markerfacecolor="gray", markeredgecolor="k", markersize=9, label="support shot"),
           Line2D([0],[0], marker="o", color="gray", linestyle="none", markersize=6, alpha=0.5, label="replay sample")]
    fig.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, 0.045), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("pdf", "png"): fig.savefig(OUT / f"fig_replay_viz_2d{suffix}.{ext}")
    plt.close(fig); print(f"wrote figures/fig_replay_viz_2d{suffix}.pdf (+png)")

def fig_3d(sup):
    allsup = np.concatenate([sup[c] for c in CLASSES])
    P = PCA(3).fit(allsup)
    fig = plt.figure(figsize=(11, 5))
    axes = [fig.add_subplot(1, 2, i + 1, projection="3d") for i in range(2)]
    for c, col in zip(CLASSES, COLORS):
        S = P.transform(sup[c]); mu = S.mean(0)
        U, s, Vt = np.linalg.svd(S - mu, full_matrices=False)
        V2 = Vt[:2]; sd = s[:2] / np.sqrt(K - 1)            # rank-2 plane
        zr = rng.standard_normal((N_REPLAY, 2))
        sub = mu + (zr * sd) @ V2                            # on the plane
        tau = np.sqrt((sd ** 2).sum() / 3)                  # matched total variance over 3 dims
        gau = mu + rng.standard_normal((N_REPLAY, 3)) * tau
        # plane patch (the subspace)
        g = np.array([[-2.2, -2.2], [2.2, -2.2], [2.2, 2.2], [-2.2, 2.2]])
        corners = mu + (g * sd) @ V2
        for ax, pts, draw_plane in [(axes[0], sub, True), (axes[1], gau, False)]:
            if draw_plane:
                ax.add_collection3d(Poly3DCollection([corners], alpha=0.12, facecolor=col))
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=8, color=col, alpha=0.3)
            ax.scatter(S[:, 0], S[:, 1], S[:, 2], s=55, color=col, edgecolors="black", linewidths=0.8)
            ax.scatter(*mu, marker="*", s=200, color=col, edgecolors="black", linewidths=0.8)
    for ax, lab in zip(axes, ["SVD subspace replay (plane)", "Gaussian replay (ball)"]):
        ax.set_xlabel(lab); ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    fig.tight_layout()
    for ext in ("pdf", "png"): fig.savefig(OUT / f"fig_replay_viz_3d.{ext}")
    plt.close(fig); print("wrote figures/fig_replay_viz_3d.pdf (+png)")

def fig_sessions(sessions=(0, 1, 2), per_session=5, figsize=None, suffix=""):
    """2 rows (SVD subspace vs Gaussian replay) x len(sessions) columns.
    Column s shows ALL classes seen up to that session (5,10,15,...), so you can
    see how Gaussian balls increasingly collide as classes accumulate while
    subspace lines stay separated."""
    cmap = plt.get_cmap("tab20")
    if figsize is None: figsize = (4.6 * len(sessions), 8)
    fig, axes = plt.subplots(2, len(sessions), figsize=figsize)
    for col, s in enumerate(sessions):
        X = np.load(DATA / f"sess{s}_frozen.npy"); y = np.load(DATA / f"sess{s}_labels.npy")
        classes = sorted(set(y.tolist()))
        sup = {}
        for c in classes:
            idx = np.where(y == c)[0]
            sup[c] = X[np.random.default_rng(c).choice(idx, per_session, replace=False)]
        P = PCA(2).fit(np.concatenate([sup[c] for c in classes]))
        aS, aG = axes[0, col], axes[1, col]
        for ax in (aS, aG): ax.set_aspect("equal")
        for c in classes:
            col_c = cmap(c % 20)
            S = P.transform(sup[c]); mu = S.mean(0)
            U, sv, Vt = np.linalg.svd(S - mu, full_matrices=False)
            v1 = Vt[0]; sd1 = sv[0] / np.sqrt(per_session - 1)
            zr = np.random.default_rng(100 + c).standard_normal(40)
            sub = mu + zr[:, None] * sd1 * v1[None, :]
            tau = sd1 / np.sqrt(2)
            gau = mu + np.random.default_rng(200 + c).standard_normal((40, 2)) * tau
            seg = np.array([mu - 2.5 * sd1 * v1, mu + 2.5 * sd1 * v1])
            aS.plot(seg[:, 0], seg[:, 1], color=col_c, lw=1.0, ls="-", alpha=0.5, zorder=1)
            aS.scatter(sub[:, 0], sub[:, 1], s=5, color=col_c, alpha=0.30, zorder=2)
            aS.scatter(S[:, 0], S[:, 1], s=28, color=col_c, edgecolors="black", linewidths=0.5, zorder=4)
            aG.scatter(gau[:, 0], gau[:, 1], s=5, color=col_c, alpha=0.30, zorder=2)
            aG.scatter(S[:, 0], S[:, 1], s=28, color=col_c, edgecolors="black", linewidths=0.5, zorder=4)
        for ax in (aS, aG):
            xl = (min(aS.get_xlim()[0], aG.get_xlim()[0]), max(aS.get_xlim()[1], aG.get_xlim()[1]))
            yl = (min(aS.get_ylim()[0], aG.get_ylim()[0]), max(aS.get_ylim()[1], aG.get_ylim()[1]))
            ax.set_xlim(xl); ax.set_ylim(yl); ax.set_xticks([]); ax.set_yticks([])
        aG.set_xlabel(f"Session {s + 1}  ({len(classes)} classes)")
    axes[0, 0].set_ylabel("SVD subspace replay")
    axes[1, 0].set_ylabel("Gaussian replay")
    fig.tight_layout()
    for ext in ("pdf", "png"): fig.savefig(OUT / f"fig_replay_viz_sessions{suffix}.{ext}")
    plt.close(fig); print(f"wrote figures/fig_replay_viz_sessions{suffix}.pdf (+png)")

if __name__ == "__main__":
    sup = load_supports()
    fig_2d(sup)                                      # full size (no PCA-2 label)
    fig_2d(sup, figsize=(5.6, 2.9), suffix="_v2")    # smaller v2
    fig_3d(sup)
    fig_sessions()                                   # full size
    fig_sessions(figsize=(8.4, 4.6), suffix="_v2")   # smaller v2
