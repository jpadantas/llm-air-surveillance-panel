"""Compares all prompt conditions of the local models, one case per call, seeds 1 to 5.

  original   Portuguese prompt (Data/rerun_labels.csv, isolated)
  english    same prompt and cases in English (Data/followup_labels.csv)
  two-output class and actions asked separately, probability per class (Data/two_output_labels.csv)
  few-shot   two-output prompt plus three worked examples (Data/followup_labels.csv)

Usage:  python Code/analysis_followups.py   (run from the repository root)
A missing label counts as wrong. Changes are pooled over models and runs, with a
case bootstrap (10,000 resamples) for the 95% interval.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
N, CL = 20, "RUWSH"
SEV = {c: i for i, c in enumerate(CL)}
MODELS = ["Mistral 7B", "Llama 3.1 8B", "Gemma2 9B", "Qwen2.5 14B"]
RNG = np.random.default_rng(2030)


def read(name):
    with open(ROOT / "Data" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


exp = defaultdict(lambda: [None] * N)
for r in read("expert_labels.csv"):
    exp[r["expert"]][int(r["case"]) - 1] = r["label"]
PANEL = [Counter(col).most_common(1)[0][0] for col in zip(*exp.values())]
UNK = [c for c in range(N) if PANEL[c] == "U"]
onehot = {c: np.eye(5)[SEV[PANEL[c]]] for c in range(N)}

lab = defaultdict(lambda: [None] * N)       # (cond, model, rep) -> labels
act, prob = {}, {}
for r in read("rerun_labels.csv"):
    if r["condition"] == "isolated":
        lab[("original", r["model"], int(r["rep"]))][int(r["case"]) - 1] = r["label"] or None
for name, rows in [("two-output", read("two_output_labels.csv")), (None, read("followup_labels.csv"))]:
    for r in rows:
        cond = name or {"english": "english", "fewshot": "few-shot"}[r["condition"]]
        k, c = (cond, r["model"], int(r["rep"])), int(r["case"]) - 1
        lab[k][c] = r["label"] or None
        act[k + (c,)] = r["actions"]
        p = [float(r[f"p_{x}"]) if r.get(f"p_{x}") else np.nan for x in CL]
        if not np.isnan(p).any() and sum(p) > 0:
            prob[k + (c,)] = np.array(p) / sum(p)
CONDS = ["original", "english", "two-output", "few-shot"]
REPS = sorted({k[2] for k in lab})


def ece(conf, ok, bins=10):
    conf, ok = np.array(conf), np.array(ok, float)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return sum(abs(conf[idx == b].mean() - ok[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())


def per_case_acc(cond, models=MODELS):
    L = [lab[(cond, m, k)] for m in models for k in REPS]
    return np.array([[x == p for x, p in zip(l, PANEL)] for l in L], float).mean(0), L


print(f"reps {REPS}; panel Unknown cases {[c + 1 for c in UNK]}")
print(f"\n{'condition':11s} {'model':13s} {'acc':>5s} {'up share':>10s} {'U kept':>6s} "
      f"{'strong@U':>8s} {'Brier':>6s} {'ECE':>5s} {'missing':>7s}")
base, _ = per_case_acc("original")
for cond in CONDS:
    for m in MODELS + ["pooled"]:
        ms = MODELS if m == "pooled" else [m]
        acc_c, L = per_case_acc(cond, ms)
        errs = [SEV[x] > SEV[p] for l in L for x, p in zip(l, PANEL) if x and x != p]
        keep = np.mean([l[c] == "U" for l in L for c in UNK])
        keys = [(cond, mm, k, c) for mm in ms for k in REPS for c in range(N)]
        st = [("D" in act[k] or "V" in act[k]) for k in keys if k in act and k[3] in UNK]
        P = [(prob[k], k[3]) for k in keys if k in prob]
        br = np.mean([((p - onehot[c]) ** 2).sum() for p, c in P]) if P else np.nan
        e = ece([p.max() for p, c in P], [CL[int(p.argmax())] == PANEL[c] for p, c in P]) if P else np.nan
        miss = sum(x is None for l in L for x in l)
        print(f"{cond:11s} {m:13s} {acc_c.mean():5.2f} {np.mean(errs):5.2f}/{len(errs):<4d} {keep:6.2f} "
              f"{(np.mean(st) if st else np.nan):8.2f} {br:6.3f} {e:5.2f} {miss:7d}")
    if cond != "original":
        d = acc_c - base
        boot = [d[RNG.integers(0, N, N)].mean() for _ in range(10000)]
        print(f"{'':11s} change vs original: {d.mean():+.3f} "
              f"(95% CI {np.percentile(boot, 2.5):+.3f} to {np.percentile(boot, 97.5):+.3f})")
    print()
two, _ = per_case_acc("two-output")
few, _ = per_case_acc("few-shot")
d = few - two
boot = [d[RNG.integers(0, N, N)].mean() for _ in range(10000)]
print(f"few-shot vs two-output: {d.mean():+.3f} (95% CI {np.percentile(boot, 2.5):+.3f} to "
      f"{np.percentile(boot, 97.5):+.3f})")
