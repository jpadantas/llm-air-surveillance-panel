"""Compares the two-output prompt with the original prompt on the local models.

Inputs:  Data/expert_labels.csv, Data/rerun_labels.csv (isolated condition),
         Data/two_output_labels.csv
Usage:   python Code/analysis_two_output.py   (run from the repository root)
Both conditions: one call per case, seeds 1 to 5. A missing label counts as wrong.
Probabilities are rescaled to sum to 1. Brier score is the multiclass version
(sum over the five classes, 0 is perfect, 2 is worst).
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
N = 20
CL = "RUWSH"
SEV = {c: i for i, c in enumerate(CL)}
MODELS = ["Mistral 7B", "Llama 3.1 8B", "Gemma2 9B", "Qwen2.5 14B"]
RNG = np.random.default_rng(2029)


def read(name):
    with open(ROOT / "Data" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


exp_lab, exp_act = defaultdict(lambda: [None] * N), defaultdict(lambda: [None] * N)
for r in read("expert_labels.csv"):
    exp_lab[r["expert"]][int(r["case"]) - 1] = r["label"]
    exp_act[r["expert"]][int(r["case"]) - 1] = r["actions"]
PANEL = [Counter(col).most_common(1)[0][0] for col in zip(*exp_lab.values())]
UNK = [c for c in range(N) if PANEL[c] == "U"]
strong = lambda a: ("D" in a) or ("V" in a)          # forward to DIVOC or investigate
exp_strong_unk = np.mean([strong(exp_act[e][c]) for e in exp_act for c in UNK if exp_lab[e][c] == "U"])

old = defaultdict(lambda: [None] * N)                  # (model, rep) -> labels, original prompt
for r in read("rerun_labels.csv"):
    if r["condition"] == "isolated":
        old[(r["model"], int(r["rep"]))][int(r["case"]) - 1] = r["label"] or None
new, prob, act = defaultdict(lambda: [None] * N), {}, {}
for r in read("two_output_labels.csv"):
    k, c = (r["model"], int(r["rep"])), int(r["case"]) - 1
    new[k][c] = r["label"] or None
    p = [float(r[f"p_{x}"]) if r[f"p_{x}"] else np.nan for x in CL]
    prob[k + (c,)] = np.array(p) / np.nansum(p) if np.nansum(p) > 0 and not np.isnan(p).any() else None
    act[k + (c,)] = r["actions"]
REPS = sorted({k[1] for k in new})


def acc(lab):
    return np.mean([x == p for x, p in zip(lab, PANEL)])


def up_share(labs):
    e = [SEV[x] > SEV[p] for lab in labs for x, p in zip(lab, PANEL) if x and x != p]
    return np.mean(e), len(e)


def ece(conf, ok, bins=10):
    conf, ok = np.array(conf), np.array(ok)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return sum(abs(conf[idx == b].mean() - ok[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())


onehot = {c: np.eye(5)[SEV[PANEL[c]]] for c in range(N)}
clim = np.array([Counter(PANEL)[x] / N for x in CL])
print(f"reps: {REPS}; panel Unknown cases: {[c + 1 for c in UNK]}")
print(f"climatology Brier (panel class shares for every case) = "
      f"{np.mean([((clim - onehot[c]) ** 2).sum() for c in range(N)]):.3f}")
print(f"experts: {100 * exp_strong_unk:.0f}% of their Unknown labels on these cases asked for DIVOC or investigation\n")

print(f"{'model':13s} {'acc old':>7s} {'acc new':>7s} {'up old':>9s} {'up new':>9s} {'U kept old':>10s} "
      f"{'U kept new':>10s} {'strong@U':>8s} {'Brier':>6s} {'ECE':>5s} {'maxp-acc':>8s} {'complete':>8s}")
pool = {"old": [], "new": [], "ok": [], "conf": [], "brier": []}
for m in MODELS:
    O = [old[(m, k)] for k in REPS]
    Nw = [new[(m, k)] for k in REPS]
    uo, no = up_share(O)
    un, nn = up_share(Nw)
    keep_o = np.mean([lab[c] == "U" for lab in O for c in UNK])
    keep_n = np.mean([lab[c] == "U" for lab in Nw for c in UNK])
    st = np.mean([strong(act[(m, k, c)]) for k in REPS for c in UNK])
    P = [(prob[(m, k, c)], c) for k in REPS for c in range(N) if prob[(m, k, c)] is not None]
    br = [((p - onehot[c]) ** 2).sum() for p, c in P]
    conf = [p.max() for p, c in P]
    ok = [CL[int(p.argmax())] == PANEL[c] for p, c in P]
    pool["conf"] += conf
    pool["ok"] += ok
    pool["brier"] += br
    pool["old"] += O
    pool["new"] += Nw
    print(f"{m:13s} {np.mean([acc(l) for l in O]):7.2f} {np.mean([acc(l) for l in Nw]):7.2f} "
          f"{uo:5.2f}/{no:<3d} {un:5.2f}/{nn:<3d} {keep_o:10.2f} {keep_n:10.2f} {st:8.2f} "
          f"{np.mean(br):6.3f} {ece(conf, ok):5.2f} {np.mean(conf) - np.mean(ok):+8.2f} {len(P):5d}/{N * len(REPS)}")

ao = np.array([[x == p for x, p in zip(lab, PANEL)] for lab in pool["old"]], float)
an = np.array([[x == p for x, p in zip(lab, PANEL)] for lab in pool["new"]], float)
d = an.mean(0) - ao.mean(0)                             # per-case accuracy change, pooled over models and reps
boot = [d[RNG.integers(0, N, N)].mean() for _ in range(10000)]
print(f"\npooled accuracy: old {ao.mean():.3f}, new {an.mean():.3f}, change {d.mean():+.3f} "
      f"(case bootstrap 95% CI {np.percentile(boot, 2.5):+.3f} to {np.percentile(boot, 97.5):+.3f})")
print(f"pooled up share: old {up_share(pool['old'])[0]:.2f} of {up_share(pool['old'])[1]}, "
      f"new {up_share(pool['new'])[0]:.2f} of {up_share(pool['new'])[1]}")
print(f"pooled Unknown kept: old {np.mean([l[c] == 'U' for l in pool['old'] for c in UNK]):.2f}, "
      f"new {np.mean([l[c] == 'U' for l in pool['new'] for c in UNK]):.2f}")
print(f"pooled probabilities: Brier {np.mean(pool['brier']):.3f}, ECE {ece(pool['conf'], pool['ok']):.3f}, "
      f"mean max prob {np.mean(pool['conf']):.3f}, accuracy {np.mean(pool['ok']):.3f}")
