"""Analysis of the hosted-model API runs (Code/run_hosted_api.py).

Reads the raw answers in Outputs/hosted_api/, writes Data/hosted_api_labels.csv, and
prints, per model and condition, the same measures used for the local models:
accuracy against the panel (mean and range over repetitions), share of errors more
severe than the panel, share of panel-Unknown cases left Unknown, agreement with the
July web-chat label, and, for the probability prompts, Brier score and ECE. Pooled
over models, each prompt variant is compared with the isolated condition by a case
bootstrap, as in Code/analysis_followups.py.

Usage:  python Code/analysis_hosted_api.py [--out Outputs/hosted_api]
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from run_hosted_api import MODELS, ROOT, parse_folder

N, CL = 20, "RUWSH"
SEV = {c: i for i, c in enumerate(CL)}
RNG = np.random.default_rng(2031)
FIELDS = ["case", "model", "condition", "rep", "label", "confidence",
          "p_R", "p_U", "p_W", "p_S", "p_H", "actions", "model_api", "stop"]


def read(name):
    with open(ROOT / "Data" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


exp = defaultdict(lambda: [None] * N)
for r in read("expert_labels.csv"):
    exp[r["expert"]][int(r["case"]) - 1] = r["label"]
PANEL = [Counter(col).most_common(1)[0][0] for col in zip(*exp.values())]
UNK = [c for c in range(N) if PANEL[c] == "U"]
JULY = defaultdict(lambda: [None] * N)
for r in read("model_labels.csv"):
    JULY[r["model"]][int(r["case"]) - 1] = r["label"]


def ece(conf, ok, bins=10):
    conf, ok = np.array(conf), np.array(ok)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return sum(abs(conf[idx == b].mean() - ok[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())


def up_share(labs):
    e = [SEV[x] > SEV[p] for lab in labs for x, p in zip(lab, PANEL) if x and x != p]
    return (np.mean(e) if e else np.nan), len(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "Outputs" / "hosted_api"))
    ap.add_argument("--csv", default=str(ROOT / "Data" / "hosted_api_labels.csv"))
    a = ap.parse_args()

    rows = parse_folder(a.out)
    with open(a.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    lab, prob, act = defaultdict(lambda: [None] * N), {}, defaultdict(list)
    for r in rows:
        k = (r["model"], r["condition"], r["rep"])
        lab[k][r["case"] - 1] = r["label"] or None
        if r.get("actions") and r["case"] - 1 in UNK:     # DIVOC (D) or investigation (V) on panel-Unknown cases
            act[r["condition"]].append("D" in r["actions"] or "V" in r["actions"])
        if "p_R" in r:
            p = [float(r[f"p_{x}"]) if r[f"p_{x}"] != "" else np.nan for x in CL]
            ok = not np.isnan(p).any() and np.nansum(p) > 0
            prob[k + (r["case"] - 1,)] = np.array(p) / np.sum(p) if ok else None
    conds = [c for c in ("isolated", "batch", "two_output", "fewshot") if any(k[1] == c for k in lab)]
    models = [m for m in MODELS if any(k[0] == m for k in lab)] + \
             sorted({k[0] for k in lab} - set(MODELS))
    onehot = {c: np.eye(5)[SEV[PANEL[c]]] for c in range(N)}
    clim = np.array([Counter(PANEL)[x] / N for x in CL])
    print(f"Panel Unknown cases: {[c + 1 for c in UNK]}. Class-share Brier: "
          f"{np.mean([((clim - onehot[c]) ** 2).sum() for c in range(N)]):.3f}\n")

    print(f"{'model':18s} {'condition':11s} {'reps':>4s} {'acc':>5s} {'range':>9s} {'up':>9s} "
          f"{'U kept':>6s} {'=July':>5s} {'unread':>6s} {'Brier':>6s} {'ECE':>5s}")
    per_case = defaultdict(list)           # condition -> list of per-run correctness vectors
    pooled = defaultdict(list)
    for m in models:
        july_name = next((j for j in JULY if j.split()[0] == m.split()[0]), None)
        for cond in conds:
            runs = sorted((k for k in lab if k[0] == m and k[1] == cond), key=lambda k: k[2])
            if not runs:
                continue
            L = [lab[k] for k in runs]
            accs = [np.mean([x == p for x, p in zip(l, PANEL)]) for l in L]
            up, n_err = up_share(L)
            keep = np.mean([l[c] == "U" for l in L for c in UNK])
            same = np.mean([x == j for l in L for x, j in zip(l, JULY[july_name])]) if july_name else np.nan
            unread = sum(x is None for l in L for x in l)
            line = (f"{m:18s} {cond:11s} {len(L):4d} {np.mean(accs):5.2f} {min(accs):4.2f}-{max(accs):4.2f} "
                    f"{up:5.2f}/{n_err:<3d} {keep:6.2f} {same:5.2f} {unread:6d}")
            P = [(prob.get(k + (c,)), c) for k in runs for c in range(N)]
            P = [(p, c) for p, c in P if p is not None]
            if P:
                br = np.mean([((p - onehot[c]) ** 2).sum() for p, c in P])
                e = ece([p.max() for p, _ in P], [CL[int(p.argmax())] == PANEL[c] for p, c in P])
                line += f" {br:6.3f} {e:5.2f}"
                pooled[cond + "_P"] += P
            print(line)
            per_case[cond] += [[x == p for x, p in zip(l, PANEL)] for l in L]
            pooled[cond] += L

    print("\nPooled over models")
    for cond in conds:
        up, n_err = up_share(pooled[cond])
        keep = np.mean([l[c] == "U" for l in pooled[cond] for c in UNK])
        line = f"  {cond:11s} acc {np.mean(per_case[cond]):.3f}, up {up:.2f} of {n_err}, U kept {keep:.2f}"
        if act[cond]:
            line += f", DIVOC or investigation on Unknown cases {np.mean(act[cond]):.2f}"
        P = pooled.get(cond + "_P")
        if P:
            line += (f", Brier {np.mean([((p - onehot[c]) ** 2).sum() for p, c in P]):.3f}"
                     f", ECE {ece([p.max() for p, _ in P], [CL[int(p.argmax())] == PANEL[c] for p, c in P]):.3f}")
        print(line)
    base = {"batch": "isolated", "two_output": "isolated", "fewshot": "two_output"}
    for cond, ref in base.items():
        if cond in per_case and ref in per_case:
            d = np.array(per_case[cond], float).mean(0) - np.array(per_case[ref], float).mean(0)
            boot = [d[RNG.integers(0, N, N)].mean() for _ in range(10000)]
            print(f"  {cond} vs {ref}: {d.mean():+.3f} "
                  f"(uncorrected case bootstrap 95% CI {np.percentile(boot, 2.5):+.3f} to "
                  f"{np.percentile(boot, 97.5):+.3f})")
    ids = sorted({(r["model"], r["model_api"]) for r in rows})
    print("\nModel ids returned by the APIs:", "; ".join(f"{m}: {i}" for m, i in ids))


if __name__ == "__main__":
    main()
