#!/usr/bin/env python3
"""Aggregate the full replay hyperparameter grid (n x k x lambda) on NSynth.
Run on HOST: python3 aggregate_replay_grid.py
Prints AA/PD per cell and the global best (by AA) and lowest-PD cells."""
import csv, statistics
from pathlib import Path

REPO = Path(__file__).resolve().parent / "logs"
SEEDS = range(30)
NS = [5, 10, 20, 40, 80]
KS = [1, 2, 3, 4]
LS = ["0.5", "1.0", "2.0"]
mean = statistics.fmean
std = lambda v: statistics.stdev(v) if len(v) > 1 else 0.0

def read_acc(p):
    if not p.exists(): return None
    rows = []
    with p.open(newline="") as h:
        for r in csv.reader(h):
            if r and r[0].strip() == "Acc":
                rows.append([float(c) for c in r[1:] if c.strip()])
    return rows[-1] if rows else None

def cell(k, l, n):
    mn = f"rg_k{k}_l{l.replace('.','')}_n{n}"
    accs = [read_acc(REPO / mn / f"Ny_{s}.csv") for s in SEEDS]
    accs = [a for a in accs if a and len(a) == 5]
    if not accs: return None
    sc = 100 if max(accs[0]) <= 1.01 else 1
    aa = [sum(a)/5*sc for a in accs]; pd = [(a[0]-a[-1])*sc for a in accs]
    return len(accs), mean(aa), std(aa), mean(pd), std(pd)

rows = []
print(f"{'k':>2s} {'lam':>4s} {'n':>3s} {'cnt':>3s} {'AA':>13s} {'PD':>13s}")
print("-" * 46)
for k in KS:
    for l in LS:
        for n in NS:
            r = cell(k, l, n)
            if not r:
                print(f"{k:>2d} {l:>4s} {n:>3d}  n/a"); continue
            cnt, aam, aas, pdm, pds = r
            print(f"{k:>2d} {l:>4s} {n:>3d} {cnt:>3d} {aam:6.2f}+/-{aas:<5.2f} {pdm:6.2f}+/-{pds:<5.2f}")
            rows.append((k, l, n, cnt, aam, pdm))

if rows:
    best_aa = max(rows, key=lambda r: r[4])
    best_pd = min(rows, key=lambda r: r[5])
    print(f"\nBEST AA : k={best_aa[0]} lam={best_aa[1]} n={best_aa[2]}  -> AA {best_aa[4]:.2f}  PD {best_aa[5]:.2f}")
    print(f"LOWEST PD: k={best_pd[0]} lam={best_pd[1]} n={best_pd[2]}  -> AA {best_pd[4]:.2f}  PD {best_pd[5]:.2f}")
    print(f"default  : k=3 lam=1.0 n=20 -> "
          + (lambda r: f"AA {r[4]:.2f} PD {r[5]:.2f}" if r else "n/a")
            (next((r for r in rows if r[0]==3 and r[1]=='1.0' and r[2]==20), None)))
    print(f"\ncells complete: {len(rows)}/60")
