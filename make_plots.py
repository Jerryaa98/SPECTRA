#!/usr/bin/env python3
"""Generate publication figures for the GeoTAPE ablations.
Run on HOST (matplotlib only, no torch):  python3 make_plots.py
Outputs vector PDF + PNG into ./figures/.

House style (applied globally):
  * axis labels AND tick labels in bold
  * legend placed UNDER the x-axis (below the plot)
  * no titles
"""
import csv, statistics, math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent
LOGS = REPO / "logs"
OUT = REPO / "figures"; OUT.mkdir(exist_ok=True)
DATASETS = [("Ny", "Nsynth-100"), ("FSC", "FSC-89")]

# ---------------- global style ----------------
plt.rcParams.update({
    "font.size": 12,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.2,
    "legend.frameon": False,
    "figure.dpi": 120,
    "savefig.bbox": "tight",
})

def bold_ticks(ax):
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        lab.set_fontweight("bold")

def legend_below(ax, ncol, y=-0.22):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False)

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote figures/{name}.pdf (+png)")

# ---------------- data access ----------------
def read_acc(p):
    if not p.exists(): return None
    rows = []
    with p.open(newline="") as h:
        for r in csv.reader(h):
            if r and r[0].strip() == "Acc":
                rows.append([float(c.strip()) for c in r[1:] if c.strip()])
    return rows[-1] if rows else None

def cell(mn, ds, max_seed=50):
    accs = [read_acc(LOGS / mn / f"{ds}_{s}.csv") for s in range(max_seed)]
    accs = [a for a in accs if a and len(a) == 5]
    if not accs: return None
    sc = 100 if max(accs[0]) <= 1.01 else 1
    arr = np.array(accs) * sc                          # [n,5] per-session acc
    aa = arr.mean(1); pd = arr[:, 0] - arr[:, -1]
    return dict(n=len(accs), per=arr.mean(0), per_sem=arr.std(0)/math.sqrt(len(accs)),
                aa=aa.mean(), aa_sem=aa.std()/math.sqrt(len(accs)),
                pd=pd.mean(), pd_sem=pd.std()/math.sqrt(len(accs)))

# ===================================================================
# Figure 1: replay ablation -- AA and PD, grouped bars per dataset
# ===================================================================
def fig_replay():
    cfgs = [("Vanilla TAPE", "vanilla50"),
            ("No replay", "rep_e3_none"),
            ("Gaussian replay", "rep_e3_gaussian"),
            ("Subspace replay (ours)", "rep_e3_subspace")]
    colors = ["#9aa0a6", "#74add1", "#f4a582", "#d73027"]
    data = {ds: [cell(mn, ds) for _, mn in cfgs] for ds, _ in DATASETS}
    if all(v is None for vs in data.values() for v in vs):
        print("  [skip] replay ablation: no data"); return
    for metric, key, semk, ylab in [("AA", "aa", "aa_sem", "Average accuracy (%)"),
                                     ("PD", "pd", "pd_sem", "Performance drop (%)")]:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
        for ax, (ds, nice) in zip(axes, DATASETS):
            vals = [c[key] if c else 0 for c in data[ds]]
            errs = [c[semk] if c else 0 for c in data[ds]]
            x = np.arange(len(cfgs))
            bars = ax.bar(x, vals, yerr=errs, color=colors, capsize=4, width=0.7,
                          edgecolor="black", linewidth=0.6)
            ax.set_xticks([])  # dataset name goes on xlabel; legend identifies bars
            ax.set_xlabel(nice)
            ax.set_ylabel(ylab)
            ax.margins(y=0.18)
            for b, v in zip(bars, vals):
                ax.text(b.get_x()+b.get_width()/2, v, f"{v:.1f}", ha="center",
                        va="bottom", fontsize=9, fontweight="bold")
            bold_ticks(ax)
        handles = [plt.Rectangle((0,0),1,1,color=c,ec="black",lw=0.6) for c in colors]
        fig.legend(handles, [n for n,_ in cfgs], loc="upper center",
                   bbox_to_anchor=(0.5, 0.02), ncol=4, frameon=False)
        fig.tight_layout(rect=(0,0.06,1,1))
        save(fig, f"fig_replay_{metric}")

# ===================================================================
# Figure 2: per-session accuracy curves, vanilla vs ours
# ===================================================================
def fig_persession():
    cfgs = [("Vanilla TAPE", "vanilla50", "#9aa0a6", "o", "--"),
            ("GeoTAPE (ours)", "rep_e3_subspace", "#d73027", "s", "-")]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    any_data = False
    for ax, (ds, nice) in zip(axes, DATASETS):
        for name, mn, col, mk, ls in cfgs:
            c = cell(mn, ds)
            if not c: continue
            any_data = True
            xs = np.arange(1, 6)
            ax.errorbar(xs, c["per"], yerr=c["per_sem"], label=name, color=col,
                        marker=mk, linestyle=ls, capsize=3, linewidth=1.8, markersize=6)
        ax.set_xlabel(f"Session  ({nice})")
        ax.set_ylabel("Cumulative accuracy (%)")
        ax.set_xticks(range(1, 6))
        ax.grid(True, alpha=0.3)
        bold_ticks(ax)
    if not any_data:
        print("  [skip] per-session: no data"); plt.close(fig); return
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.04), ncol=len(l), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "fig_persession")

# ===================================================================
# Figure 3: classification-subspace alpha sensitivity (30-seed grid)
#   AA vs alpha for k=2,3,4 (exp=4). Shows it is neutral / the trade-off.
# ===================================================================
def fig_alpha_sensitivity(exp=4):
    alphas = [i/10 for i in range(11)]
    ks = [(2, "#4575b4"), (3, "#f46d43"), (4, "#1a9850")]
    for metric, idx, ylab in [("AA", "aa", "Average accuracy (%)"),
                              ("PD", "pd", "Performance drop (%)")]:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
        any_data = False
        for ax, (ds, nice) in zip(axes, DATASETS):
            for k, col in ks:
                ys = []
                for a in alphas:
                    mn = f"geo_e{exp}_k{k}_a{str(a).replace('.','')}"
                    c = cell(mn, ds, max_seed=30)
                    ys.append(c[idx] if c else np.nan)
                if np.all(np.isnan(ys)): continue
                any_data = True
                ax.plot(alphas, ys, marker="o", markersize=4, linewidth=1.7,
                        color=col, label=f"k = {k}")
            ax.set_xlabel(rf"Subspace blend $\alpha$   ({nice})")
            ax.set_ylabel(ylab)
            ax.grid(True, alpha=0.3)
            bold_ticks(ax)
        if not any_data:
            print(f"  [skip] alpha sensitivity {metric}: no data"); plt.close(fig); continue
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.04), ncol=len(l), frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        save(fig, f"fig_alpha_{metric}_e{exp}")

# ===================================================================
# Figure 4: component decomposition  vanilla -> +adapter -> +OT -> +replay
#   (adapter-only cell may still be running; auto-skips if absent)
# ===================================================================
def fig_components():
    chain = [("Vanilla", "vanilla50"),
             ("+ Adapter", "adp_only_e3"),
             ("+ OT", "rep_e3_none"),
             ("+ Subspace replay", "rep_e3_subspace")]
    for metric, key, semk, ylab in [("AA", "aa", "aa_sem", "Average accuracy (%)"),
                                    ("PD", "pd", "pd_sem", "Performance drop (%)")]:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
        ok = False
        for ax, (ds, nice) in zip(axes, DATASETS):
            cells = [cell(mn, ds) for _, mn in chain]
            if any(c is None for c in cells):
                ax.text(0.5, 0.5, "pending", ha="center", va="center",
                        transform=ax.transAxes, fontweight="bold"); continue
            ok = True
            xs = np.arange(len(chain))
            ax.errorbar(xs, [c[key] for c in cells], yerr=[c[semk] for c in cells],
                        marker="o", markersize=7, linewidth=1.8, color="#d73027", capsize=4)
            ax.set_xticks(xs); ax.set_xticklabels([n for n, _ in chain], rotation=20, ha="right")
            ax.set_xlabel(nice)
            ax.set_ylabel(ylab)
            ax.grid(True, alpha=0.3)
            bold_ticks(ax)
        if not ok:
            print(f"  [skip] components {metric}: adapter-only not finished yet"); plt.close(fig); continue
        fig.tight_layout()
        save(fig, f"fig_components_{metric}")

if __name__ == "__main__":
    # 4-page paper: keep figures to a MINIMUM. The per-session curves are the one
    # visual headline; everything else (replay ablation, component chain, alpha/k
    # sensitivity) goes into compact LaTeX tables -> see make_tables.py.
    print("Generating the single results figure into ./figures/ ...")
    fig_persession()
    print("Done. (Ablations are tables: run make_tables.py)")
