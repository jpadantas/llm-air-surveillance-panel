"""Summarizes the batch-vs-isolated rerun of the four local models.

Inputs:  Data/expert_labels.csv, Data/model_labels.csv, Data/rerun_labels.csv
Usage:   python Code/analysis_rerun.py   (run from the repository root)
A missing label (no class marked in the answer) counts as wrong.
"""
import csv
import itertools
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
N = 20
SEV = {c: i for i, c in enumerate("RUWSH")}
MODELS = ["Mistral 7B", "Llama 3.1 8B", "Gemma2 9B", "Qwen2.5 14B"]
CONDS = ["isolated", "batch"]


def read(name):
    with open(ROOT / "Data" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


exp = defaultdict(lambda: [None] * N)
for r in read("expert_labels.csv"):
    exp[r["expert"]][int(r["case"]) - 1] = r["label"]
PANEL = [Counter(col).most_common(1)[0][0] for col in zip(*exp.values())]
july = defaultdict(lambda: [None] * N)
for r in read("model_labels.csv"):
    july[r["model"]][int(r["case"]) - 1] = r["label"]
runs = defaultdict(lambda: [None] * N)          # (model, cond, rep) -> labels
for r in read("rerun_labels.csv"):
    runs[(r["model"], r["condition"], int(r["rep"]))][int(r["case"]) - 1] = r["label"] or None
REPS = sorted({k[2] for k in runs})


def agree(a, b):
    return np.mean([x is not None and x == y for x, y in zip(a, b)])


print(f"reps: {REPS}; a missing label counts as wrong\n")
print(f"{'model':13s} {'cond':8s} {'missing':>7s} {'acc mean':>8s} {'range':>9s} "
      f"{'run-run':>7s} {'vs July':>7s} {'up share':>8s}")
summary = {}
for m in MODELS:
    for c in CONDS:
        L = [runs[(m, c, k)] for k in REPS]
        miss = sum(x is None for lab in L for x in lab)
        acc = [agree(lab, PANEL) for lab in L]
        rr = np.mean([agree(a, b) for a, b in itertools.combinations(L, 2)])
        vj = np.mean([agree(lab, july[m]) for lab in L])
        errs = [(SEV[x] > SEV[p]) for lab in L for x, p in zip(lab, PANEL) if x is not None and x != p]
        up = np.mean(errs) if errs else float("nan")
        summary[(m, c)] = L
        print(f"{m:13s} {c:8s} {miss:7d} {np.mean(acc):8.2f} {min(acc):4.2f}-{max(acc):4.2f} "
              f"{rr:7.2f} {vj:7.2f} {up:8.2f}")
    print(f"{'':13s} July acc = {agree(july[m], PANEL):.2f}")

print("\nisolated vs batch, same seed (mean label agreement over reps, answered cases only):")
for m in MODELS:
    pairs = [(a, b) for k in REPS for a, b in zip(runs[(m, 'isolated', k)], runs[(m, 'batch', k)])]
    ans = [(a, b) for a, b in pairs if a is not None and b is not None]
    s = f"{np.mean([a == b for a, b in ans]):.2f} over {len(ans)} answered pairs" if ans else "no answered pairs"
    print(f"  {m:13s} {s}")

allerr = [(SEV[x] > SEV[p]) for L in summary.values() for lab in L
          for x, p in zip(lab, PANEL) if x is not None and x != p]
print(f"\nall reruns: {sum(allerr)} of {len(allerr)} errors more severe than the panel "
      f"({np.mean(allerr):.2f})")
