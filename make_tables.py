#!/usr/bin/env python3
"""Emit compact LaTeX tables for the GeoTAPE paper (4 pages -> space is tight).
Run on HOST:  python3 make_tables.py    (writes ./figures/*.tex and prints them)

Two tables:
  1. main_results.tex  -- per-session AA + AA/PD, vanilla vs ours, both datasets.
  2. ablation.tex      -- ONE compact ablation: component chain + replay ablation
                          (vanilla -> +adapter -> +OT -> +Gaussian replay -> +subspace),
                          AA/PD for both datasets. Fits ~half a column.
"""
import csv, math
from pathlib import Path
import statistics

REPO = Path(__file__).resolve().parent
LOGS = REPO / "logs"
OUT = REPO / "figures"; OUT.mkdir(exist_ok=True)
mean = statistics.fmean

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
    per = [mean([a[i] for a in accs]) * sc for i in range(5)]
    aa = [sum(a)/5*sc for a in accs]; pd = [(a[0]-a[-1])*sc for a in accs]
    return dict(n=len(accs), per=per, aa=mean(aa), pd=mean(pd))

# ---------------- 1. main results table ----------------
def main_results():
    rows = [("Vanilla TAPE", "vanilla50"), ("GeoTAPE (ours)", "rep_e3_subspace")]
    lines = [
        r"\begin{table}[t]\centering",
        r"\caption{Per-session accuracy (\%), average accuracy (AA$\uparrow$) and "
        r"performance drop (PD$\downarrow$) over 50 seeds.}",
        r"\label{tab:main}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{ll ccccc cc}",
        r"\toprule",
        r"Dataset & Method & S1 & S2 & S3 & S4 & S5 & AA & PD \\",
        r"\midrule",
    ]
    for ds, nice in [("Ny", "Nsynth-100"), ("FSC", "FSC-89")]:
        for i, (name, mn) in enumerate(rows):
            c = cell(mn, ds)
            if not c:
                lines.append(f"{nice if i==0 else ''} & {name} & \\multicolumn{{7}}{{c}}{{n/a}} \\\\")
                continue
            per = " & ".join(f"{v:.1f}" for v in c["per"])
            bold = (name.startswith("GeoTAPE"))
            fmt = (lambda x: f"\\textbf{{{x:.2f}}}") if bold else (lambda x: f"{x:.2f}")
            d = nice if i == 0 else ""
            lines.append(f"{d} & {name} & {per} & {fmt(c['aa'])} & {fmt(c['pd'])} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)

# ---------------- 2. compact ablation table ----------------
def ablation():
    chain = [("Vanilla TAPE", "vanilla50"),
             (r"+ Adapter", "adp_only_e3"),
             (r"+ OT-EM", "rep_e3_none"),
             (r"\quad w/ Gaussian replay", "rep_e3_gaussian"),
             (r"\quad w/ subspace replay (ours)", "rep_e3_subspace")]
    lines = [
        r"\begin{table}[t]\centering",
        r"\caption{Ablation (50 seeds): each component's effect on AA$\uparrow$ / "
        r"PD$\downarrow$. Subspace feature replay beats Gaussian replay "
        r"(paired $t$, all $|t|\!\ge\!6$).}",
        r"\label{tab:ablation}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l cc cc}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Nsynth-100} & \multicolumn{2}{c}{FSC-89} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Configuration & AA & PD & AA & PD \\",
        r"\midrule",
    ]
    for name, mn in chain:
        ny, fsc = cell(mn, "Ny"), cell(mn, "FSC")
        last = "ours" in name
        def f(c, k):
            if not c: return "--"
            return f"\\textbf{{{c[k]:.1f}}}" if last else f"{c[k]:.1f}"
        lines.append(f"{name} & {f(ny,'aa')} & {f(ny,'pd')} & {f(fsc,'aa')} & {f(fsc,'pd')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)

if __name__ == "__main__":
    for name, fn in [("main_results", main_results), ("ablation", ablation)]:
        tex = fn()
        (OUT / f"{name}.tex").write_text(tex + "\n")
        print(f"\n===== {name}.tex =====\n{tex}\n")
    print("Wrote figures/main_results.tex and figures/ablation.tex")
