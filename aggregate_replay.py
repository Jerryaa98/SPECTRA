#!/usr/bin/env python3
"""New benchmark + replay ablation (NO classification subspace).
Inference head = adapter + OT + cosine. Run on HOST: python3 aggregate_replay.py
Shows, per dataset: vanilla baseline, then for exp3/exp4 the
no-replay / gaussian-replay / subspace-replay rows (AA, PD, per-session)."""
import csv, statistics
from pathlib import Path

REPO = Path(__file__).resolve().parent / "logs"
SEEDS = range(50)
EXPS = [3, 4]
MODES = [("no replay", "none"), ("gaussian replay", "gaussian"), ("subspace replay", "subspace")]
DATASETS = ["Ny", "FSC"]
mean = statistics.fmean
std = lambda v: statistics.stdev(v) if len(v) > 1 else 0.0

def read_acc(p):
    if not p.exists(): return None
    rows = []
    with p.open(newline="") as h:
        for r in csv.reader(h):
            if r and r[0].strip() == "Acc":
                rows.append([float(c.strip()) for c in r[1:] if c.strip()])
    return rows[-1] if rows else None

def cell(mn, ds):
    accs = [read_acc(REPO / mn / f"{ds}_{s}.csv") for s in SEEDS]
    accs = [a for a in accs if a and len(a) == 5]
    if not accs: return None
    sc = 100 if max(accs[0]) <= 1.01 else 1
    cols = list(zip(*accs))
    pm = [mean(c)*sc for c in cols]
    aa = [sum(a)/5*sc for a in accs]; pd = [(a[0]-a[-1])*sc for a in accs]
    return len(accs), mean(aa), std(aa), mean(pd), std(pd), pm

for ds in DATASETS:
    print(f"\n{'='*78}\n  {ds}   new benchmark (50 seeds) -- adapter + OT + cosine (no subspace head)\n{'='*78}")
    print(f"{'config':28s} {'n':>3s} {'AA':>13s} {'PD':>13s}   per-session S1..S5")
    print("-"*78)
    for mn, tag in [("vanilla50", "vanilla TAPE")]:
        r = cell(mn, ds)
        if r:
            n, aam, aas, pdm, pds, pm = r
            ses = " ".join(f"{v:.1f}" for v in pm)
            print(f"{tag:28s} {n:3d} {aam:6.2f}+/-{aas:<5.2f} {pdm:6.2f}+/-{pds:<5.2f}   {ses}")
    for exp in EXPS:
        for tag, mode in MODES:
            mn = f"rep_e{exp}_{mode}"
            r = cell(mn, ds)
            lbl = f"x{exp} {tag}"
            if not r:
                print(f"{lbl:28s}  n/a"); continue
            n, aam, aas, pdm, pds, pm = r
            ses = " ".join(f"{v:.1f}" for v in pm)
            print(f"{lbl:28s} {n:3d} {aam:6.2f}+/-{aas:<5.2f} {pdm:6.2f}+/-{pds:<5.2f}   {ses}")
print("\nKey check: subspace replay AA/PD vs gaussian replay vs no replay.")
print("If subspace > gaussian > none -> low-rank replay is a real, defensible contribution.")
