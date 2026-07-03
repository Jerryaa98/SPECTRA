#!/usr/bin/env python3
"""Aggregate the full GeoTAPE grid: expansion x rank x alpha, 30 seeds, both datasets.
Run on the HOST (no torch needed):  python3 aggregate_grid.py
Prints, per dataset: a full AA/PD table over (EXP,K,alpha), plus the global best cell.
Also prints vanilla baseline and the per-session table of the best cell."""
import csv, statistics
from pathlib import Path

REPO = Path(__file__).resolve().parent / "logs"
SEEDS = range(30)
EXPS = [3, 4]
KS = [2, 3, 4]
ALPHAS = ["0.0","0.1","0.2","0.3","0.4","0.5","0.6","0.7","0.8","0.9","1.0"]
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

def cell_accs(mn, ds):
    accs = [read_acc(REPO / mn / f"{ds}_{s}.csv") for s in SEEDS]
    return [a for a in accs if a and len(a) == 5]

def summ(mn, ds):
    accs = cell_accs(mn, ds)
    if not accs: return None
    sc = 100 if max(accs[0]) <= 1.01 else 1
    aa = [sum(a)/5*sc for a in accs]; pd = [(a[0]-a[-1])*sc for a in accs]
    return len(accs), mean(aa), std(aa), mean(pd), std(pd)

def persession(mn, ds):
    accs = cell_accs(mn, ds)
    if not accs: return None
    sc = 100 if max(accs[0]) <= 1.01 else 1
    cols = list(zip(*accs))
    return len(accs), [mean(c)*sc for c in cols], [std(c)*sc for c in cols]

for ds in DATASETS:
    print(f"\n{'='*70}\n  {ds}   full grid (30 seeds)   AA  /  PD\n{'='*70}")
    v = summ("vanilla30", ds)
    if v: print(f"vanilla TAPE        n={v[0]:2d}   AA {v[1]:6.2f}+/-{v[2]:<5.2f}   PD {v[3]:6.2f}+/-{v[4]:<5.2f}")
    print(f"\n{'cell':18s} {'n':>3s} {'AA':>14s} {'PD':>14s}")
    print("-"*54)
    best = None
    for exp in EXPS:
        for k in KS:
            for a in ALPHAS:
                mn = f"geo_e{exp}_k{k}_a{a.replace('.','')}"
                r = summ(mn, ds)
                tag = f"e{exp} k{k} a{a}"
                if not r:
                    print(f"{tag:18s}  n/a"); continue
                n, aam, aas, pdm, pds = r
                print(f"{tag:18s} {n:3d} {aam:6.2f}+/-{aas:<5.2f} {pdm:6.2f}+/-{pds:<5.2f}")
                if best is None or aam > best["aa"]:
                    best = {"mn": mn, "tag": tag, "aa": aam, "aas": aas, "pd": pdm, "pds": pds}
    if best:
        print(f"\n  >>> BEST AA on {ds}: {best['tag']}  ->  AA {best['aa']:.2f}+/-{best['aas']:.2f}  PD {best['pd']:.2f}+/-{best['pds']:.2f}")
        ps = persession(best["mn"], ds)
        if ps:
            n, pm, pstd = ps
            print("      per-session: " + "  ".join(f"S{i+1} {m:.2f}+/-{s:.2f}" for i,(m,s) in enumerate(zip(pm,pstd))))
