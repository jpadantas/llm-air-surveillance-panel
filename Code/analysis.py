"""Reproduces every statistic and figure of the IGARSS 2027 paper.

Inputs:  Data/expert_labels.csv, Data/model_labels.csv
Usage:   python Code/analysis.py      (run from the repository root)
Needs:   numpy, scipy, matplotlib
"""
import csv
import itertools
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest, chi2

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Figures"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(2027)

CLASSES = "RUWSH"                       # ordered by severity
SEV = {c: i for i, c in enumerate(CLASSES)}
CLASS_NAMES = ["Regular", "Unknown", "Watch", "Suspicious", "Hostile"]
MODELS = ["GPT-5.6 Thinking", "Gemini 2.5 Flash", "Claude Sonnet 5",
          "Mistral 7B", "Llama 3.1 8B", "Gemma2 9B", "Qwen2.5 14B"]
N = 20

# ------------------------------------------------------------------ load data
exp_lab, exp_conf, exp_act = defaultdict(lambda: [None] * N), defaultdict(lambda: [None] * N), defaultdict(lambda: [None] * N)
with open(ROOT / "Data" / "expert_labels.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        c = int(r["case"]) - 1
        exp_lab[r["expert"]][c] = r["label"]
        exp_conf[r["expert"]][c] = float(r["confidence"])
        exp_act[r["expert"]][c] = r["actions"]
EXPERTS = sorted(exp_lab)
E = [exp_lab[e] for e in EXPERTS]
mod_lab, mod_conf = defaultdict(lambda: [None] * N), defaultdict(lambda: [None] * N)
with open(ROOT / "Data" / "model_labels.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        mod_lab[r["model"]][int(r["case"]) - 1] = r["label"]
        mod_conf[r["model"]][int(r["case"]) - 1] = float(r["confidence"])
P = [mod_lab[m] for m in MODELS]
MEAN_CONF = {m: float(np.mean(mod_conf[m])) for m in MODELS}  # self-reported, 0-100


# ------------------------------------------------------------------- helpers
def plurality(columns):
    """Per case: list of the most-voted labels (len > 1 on ties)."""
    out = []
    for col in zip(*columns):
        cnt = Counter(col).most_common()
        out.append([k for k, v in cnt if v == cnt[0][1]])
    return out


def score(pred, ref_sets):
    """Tie-aware accuracy: 1/|tied set| if pred is among the tied labels."""
    return np.array([(1 / len(t)) if p in t else 0.0 for p, t in zip(pred, ref_sets)])


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def kappa(a, b):
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(c) / N) * (b.count(c) / N) for c in CLASSES)
    return (po - pe) / (1 - pe)


def mcc(pred, ref):
    k = np.zeros((5, 5))
    for p, r in zip(pred, ref):
        k[SEV[r], SEV[p]] += 1
    t, p, c, s = k.sum(1), k.sum(0), np.trace(k), k.sum()
    den = math.sqrt((s * s - (p * p).sum()) * (s * s - (t * t).sum()))
    return (c * s - (t * p).sum()) / den if den else 0.0


def macro_f1(pred, ref):
    f1 = []
    for c in CLASSES:
        if c not in ref:
            continue
        tp = sum(p == c and r == c for p, r in zip(pred, ref))
        fp = sum(p == c and r != c for p, r in zip(pred, ref))
        fn = sum(p != c and r == c for p, r in zip(pred, ref))
        pr, rc = (tp / (tp + fp) if tp + fp else 0.0), tp / (tp + fn)
        f1.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(f1))


def fleiss(cols):
    R = len(cols)
    P_i, tot = [], Counter()
    for col in zip(*cols):
        cnt = Counter(col)
        tot.update(cnt)
        P_i.append((sum(v * v for v in cnt.values()) - R) / (R * (R - 1)))
    Pe = sum((v / (N * R)) ** 2 for v in tot.values())
    return (np.mean(P_i) - Pe) / (1 - Pe)


def kripp_alpha_nominal(cols):
    o = np.zeros((5, 5))
    for col in zip(*cols):
        m = len(col)
        for i, j in itertools.permutations(range(m), 2):
            o[SEV[col[i]], SEV[col[j]]] += 1 / (m - 1)
    n_c = o.sum(1)
    n = n_c.sum()
    Do = (o.sum() - np.trace(o)) / n
    De = (n * n - (n_c ** 2).sum()) / (n * (n - 1))
    return 1 - Do / De


def mcnemar_exact(a, b):
    n10 = int(sum(x and not y for x, y in zip(a, b)))
    n01 = int(sum(y and not x for x, y in zip(a, b)))
    p = binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return n10, n01, p


def holm(pvals):
    m = len(pvals)
    adj, running = np.empty(m), 0.0
    for rank, i in enumerate(np.argsort(pvals)):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def cochran_q(X):
    T, L, k = X.sum(0), X.sum(1), X.shape[1]
    Q = (k - 1) * (k * (T ** 2).sum() - T.sum() ** 2) / (k * L.sum() - (L ** 2).sum())
    return Q, chi2.sf(Q, k - 1)


# ============================================================== 1. the panel
print("== Expert panel ==")
PANEL_SETS = plurality(E)
assert all(len(t) == 1 for t in PANEL_SETS), "panel has ties"
PANEL = [t[0] for t in PANEL_SETS]
support = [Counter(col)[PANEL[c]] for c, col in enumerate(zip(*E))]
print("panel  :", " ".join(PANEL))
print("support:", " ".join(map(str, support)), "| unanimous:", sum(s == 5 for s in support),
      "| 4/5:", sum(s == 4 for s in support), "| 3/5:", sum(s == 3 for s in support))
print("class counts:", Counter(PANEL))
print("panel differs from E1 in cases:", [c + 1 for c in range(N) if PANEL[c] != exp_lab["E1"][c]])
pa = [np.mean([x == y for x, y in zip(E[i], E[j])]) for i, j in itertools.combinations(range(len(E)), 2)]
print(f"experts: Fleiss kappa = {fleiss(E):.3f}, Krippendorff alpha = {kripp_alpha_nominal(E):.3f}, "
      f"pairwise agreement = {np.mean(pa):.3f} ({min(pa):.2f}-{max(pa):.2f})")
pm = [np.mean([x == y for x, y in zip(P[i], P[j])]) for i, j in itertools.combinations(range(7), 2)]
print(f"models : Fleiss kappa = {fleiss(P):.3f}, Krippendorff alpha = {kripp_alpha_nominal(P):.3f}, "
      f"pairwise agreement = {np.mean(pm):.3f} ({min(pm):.2f}-{max(pm):.2f})")

# ======================================== 2. human baseline (leave-one-out)
print("\n== Human baseline: each expert vs. plurality of the other four ==")
LOO_SETS = {e: plurality([E[j] for j in range(len(E)) if j != i]) for i, e in enumerate(EXPERTS)}
human = {}
for i, e in enumerate(EXPERTS):
    s = score(E[i], LOO_SETS[e])
    human[e] = s
    print(f"  {e}: LOO accuracy = {s.mean():.3f}  mean confidence = {np.mean(exp_conf[e]):.1f}  "
          f"gap = {np.mean(exp_conf[e]) - 100 * s.mean():+.1f}")
human_mean = np.mean([human[e] for e in EXPERTS], axis=0)   # per-case mean over experts
print(f"  mean LOO accuracy over experts = {human_mean.mean():.3f} "
      f"(range {min(h.mean() for h in human.values()):.2f}-{max(h.mean() for h in human.values()):.2f})")

# =========================================================== 3. models
print("\n== Models vs. panel ==")
maj_label = Counter(PANEL).most_common(1)[0][0]
majority = [maj_label] * N
X = np.array([[int(P[j][i] == PANEL[i]) for j in range(7)] for i in range(N)])
maj_ok = [int(m == r) for m, r in zip(majority, PANEL)]
mc = [mcnemar_exact(X[:, j], maj_ok) for j in range(7)]
p_maj = holm([t[2] for t in mc])
results = {}
for j, m in enumerate(MODELS):
    k = int(X[:, j].sum())
    lo, hi = wilson(k, N)
    # comparable to the human baseline: model vs. each 4-expert subpanel, averaged
    sub = np.mean([score(P[j], LOO_SETS[e]) for e in EXPERTS], axis=0)
    diff = human_mean - sub
    boot = [diff[RNG.integers(0, N, N)].mean() for _ in range(10000)]
    b_lo, b_hi = np.percentile(boot, [2.5, 97.5])
    results[m] = dict(k=k, acc=k / N, lo=lo, hi=hi, kappa=kappa(P[j], PANEL), mcc=mcc(P[j], PANEL),
                      f1=macro_f1(P[j], PANEL), p_maj=p_maj[j], sub=sub.mean(),
                      gap_h=diff.mean(), gap_lo=b_lo, gap_hi=b_hi,
                      acc_e1=np.mean([x == y for x, y in zip(P[j], exp_lab["E1"])]))
    r = results[m]
    print(f"  {m:17s} acc={r['acc']:.2f} [{lo:.2f}-{hi:.2f}] F1={r['f1']:.3f} k={r['kappa']:.3f} "
          f"MCC={r['mcc']:.3f} p_maj(Holm)={r['p_maj']:.2f} | subpanel={r['sub']:.3f} "
          f"human-model={r['gap_h']:+.3f} [{b_lo:+.3f},{b_hi:+.3f}] | vsE1={r['acc_e1']:.2f} "
          f"| conf gap={MEAN_CONF[m] - 100 * r['acc']:+.1f}")
k = sum(maj_ok)
print(f"  majority class ('{maj_label}') = {k / N:.2f} [{wilson(k, N)[0]:.2f}-{wilson(k, N)[1]:.2f}]")
modal = [Counter(col).most_common(1)[0][0] for col in zip(*P)]
print(f"  modal LLM vote = {np.mean([a == b for a, b in zip(modal, PANEL)]):.2f}")
Q, pQ = cochran_q(X)
print(f"  Cochran's Q = {Q:.3f}, p = {pQ:.3f}")
pairs = list(itertools.combinations(range(7), 2))
pw = [mcnemar_exact(X[:, i], X[:, j])[2] for i, j in pairs]
adj = holm(pw)
b = int(np.argmin(pw))
print(f"  smallest pairwise p: {MODELS[pairs[b][0]]} vs {MODELS[pairs[b][1]]} p={pw[b]:.4f} Holm={adj[b]:.3f}")
unan = [c for c in range(N) if len(set(col := [p[c] for p in P])) == 1]
print("  unanimous model cases:", [c + 1 for c in unan],
      "| unanimous and wrong:", [c + 1 for c in unan if P[0][c] != PANEL[c]])
print("  cases no model got right:", [c + 1 for c in range(N) if X[c].sum() == 0])

# ================================================ 4. direction of disagreement
print("\n== Direction of disagreement with the panel ==")
for name, cols in [("models", P), ("experts", E)]:
    up = sum(SEV[x[c]] > SEV[PANEL[c]] for x in cols for c in range(N))
    dn = sum(SEV[x[c]] < SEV[PANEL[c]] for x in cols for c in range(N))
    print(f"  {name:7s}: more severe {up}, less severe {dn}, of {len(cols) * N} judgments; "
          f"binomial p = {binomtest(up, up + dn, 0.5).pvalue:.2g}")
print("  model outputs on panel-Unknown cases:", Counter(p[c] for p in P for c in range(N) if PANEL[c] == "U"))
# The judgments above share cases, so they are not independent. Case-level checks:
# (a) sign test over cases on the net direction of disagreement in each case;
# (b) case bootstrap of the share of disagreements that are escalations.
rng_dir = np.random.default_rng(2028)    # separate stream: leaves later bootstraps unchanged
for name, cols in [("models", P), ("experts", E)]:
    up_c = np.array([sum(SEV[x[c]] > SEV[PANEL[c]] for x in cols) for c in range(N)])
    dn_c = np.array([sum(SEV[x[c]] < SEV[PANEL[c]] for x in cols) for c in range(N)])
    net = up_c - dn_c
    k_up, k_dn = int((net > 0).sum()), int((net < 0).sum())
    share = []
    for _ in range(10000):
        idx = rng_dir.integers(0, N, N)
        tot = up_c[idx].sum() + dn_c[idx].sum()
        if tot:
            share.append(up_c[idx].sum() / tot)
    lo, hi = np.percentile(share, [2.5, 97.5])
    print(f"  {name:7s} by case: {k_up} cases mostly more severe, {k_dn} mostly less severe, "
          f"{N - k_up - k_dn} tied/no disagreement; sign test p = {binomtest(k_up, k_up + k_dn, 0.5).pvalue:.2g}; "
          f"share more severe = {up_c.sum() / (up_c.sum() + dn_c.sum()):.2f} [case bootstrap {lo:.2f}-{hi:.2f}]")

# ======================================= 5. identification vs. response (experts)
lowcls = [(exp_lab[e][c], exp_act[e][c]) for e in EXPERTS for c in range(N) if exp_lab[e][c] in "RU"]
esc = sum(("D" in a or "V" in a) for _, a in lowcls)
multi = sum(len(set(exp_act[e][c]) - {"O"}) > 1 for e in EXPERTS for c in range(N))
print(f"\n== Experts: Regular/Unknown judgments with DIVOC or investigation action: "
      f"{esc}/{len(lowcls)} ({esc / len(lowcls):.0%}); judgments with >1 action: {multi}/{len(EXPERTS) * N}")
uonly = [(a) for e in EXPERTS for c in range(N) if exp_lab[e][c] == "U" for a in [exp_act[e][c]]]
print(f"   Unknown judgments with DIVOC or investigation: {sum(('D' in a or 'V' in a) for a in uonly)}/{len(uonly)}")

# ============================================================ 6. sensitivity
print("\n== Does model confidence separate right from wrong (vs. panel)? ==")


def auroc(conf, ok):
    """P(conf of a correct answer > conf of a wrong one), ties count 1/2."""
    conf, ok = np.asarray(conf, float), np.asarray(ok, bool)
    pos, neg = conf[ok], conf[~ok]
    if not len(pos) or not len(neg):
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


for j, m in enumerate(MODELS):
    ok = X[:, j].astype(bool)
    cf = np.array(mod_conf[m])
    print(f"  {m:17s} conf right={cf[ok].mean():5.1f} (n={ok.sum():2d})  wrong={cf[~ok].mean():5.1f} "
          f"(n={(~ok).sum():2d})  AUROC={auroc(cf, ok):.2f}")
CF = np.array([mod_conf[m] for m in MODELS]).T          # cases x models
pool = lambda idx: auroc(CF[idx].ravel(), X[idx].ravel().astype(bool))
boot = [pool(RNG.integers(0, N, N)) for _ in range(10000)]
print(f"  pooled: conf right={CF[X == 1].mean():.1f}  wrong={CF[X == 0].mean():.1f}  "
      f"AUROC={pool(np.arange(N)):.2f} [{np.nanpercentile(boot, 2.5):.2f}-{np.nanpercentile(boot, 97.5):.2f}]")
wrong_hi = sum(1 for c in range(N) for j in range(7) if not X[c, j] and CF[c, j] >= 80)
print(f"  wrong answers with confidence >= 80: {wrong_hi}/{int((X == 0).sum())}")
ue = [CF[c, j] for c in range(N) for j in range(7) if not X[c, j]]
print(f"  confidence on unanimous-but-wrong cases:",
      {c + 1: round(CF[c].mean(), 1) for c in range(N) if len(set(P[j][c] for j in range(7))) == 1 and not X[c, 0]})

print("\n== Sensitivity: alternative references ==")
indep = plurality(E[1:])   # E2-E5 only (did not inform scenario design)
print("  E2-E5 plurality ties at cases:", [c + 1 for c in range(N) if len(indep[c]) > 1])
for name, ref in [("E1 only", [[x] for x in exp_lab["E1"]]), ("E2-E5 plurality", indep)]:
    accs = [score(p, ref).mean() for p in P]
    print(f"  {name:16s}: model accuracy {min(accs):.2f}-{max(accs):.2f} | "
          + " ".join(f"{a:.2f}" for a in accs))

# ===================================================== LaTeX table of all labels
BS = chr(92)
lines = []
for c in range(N):
    cells = [f"{c + 1:02d}"] + [E[i][c] for i in range(len(E))] + [f"{PANEL[c]}$^{{{support[c]}}}$"]
    cells += [(f"{BS}textbf{{{p[c]}}}" if p[c] == PANEL[c] else p[c]) for p in P]
    lines.append(" & ".join(cells) + f" {BS}{BS}")
(ROOT / "Tables").mkdir(exist_ok=True)
(ROOT / "Tables" / "cases_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ================================================================== figures
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "pdf.fonttype": 42,
})
BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#8a8984"

# Fig. 1: experts (leave-one-out) and models (vs. panel), with confidence
rows = []
for m in sorted(MODELS, key=lambda m: (results[m]["acc"], -MEAN_CONF[m])):
    r = results[m]
    rows.append((m, r["acc"], r["lo"], r["hi"], MEAN_CONF[m], BLUE))
for e in sorted(EXPERTS, key=lambda e: (human[e].mean(), e), reverse=False):
    a = human[e].mean()
    lo, hi = wilson(a * N, N)
    rows.append((f"Expert {e}", a, lo, hi, np.mean(exp_conf[e]), AQUA))
ypos = list(range(7)) + [y + 8 for y in range(len(EXPERTS))]
fig, ax = plt.subplots(figsize=(3.45, 2.9))
for y, (lab, a, lo, hi, conf, col) in zip(ypos, rows):
    ax.plot([lo * 100, hi * 100], [y, y], color=col, lw=1.6, solid_capstyle="round", zorder=2)
    ax.plot([a * 100, conf], [y, y], color=MUTED, lw=0.8, ls=":", zorder=1)
    ax.plot(a * 100, y, "o", ms=5.5, color=col, mec="white", mew=1.2, zorder=3)
    ax.plot(conf, y, "D", ms=4.8, mfc="white", mec=ORANGE, mew=1.5, zorder=3)
base = 100 * np.mean(maj_ok)
ax.axvline(base, color=INK, lw=0.8, ls="--", zorder=0)
ax.text(base - 1.2, -1.0, "majority-class baseline", fontsize=6.5, color="#52514e", va="center", ha="right")
ax.axhline(7, color="#d6d5d0", lw=0.6)
ax.set_yticks(ypos, [r[0] for r in rows])
ax.set_ylim(-1.45, ypos[-1] + 0.6)
ax.set_xlim(10, 102)
ax.set_xlabel("Percentage (%)")
ax.grid(axis="x", color="#e4e3df", lw=0.6)
ax.set_axisbelow(True)
h1, = ax.plot([], [], "o", color=BLUE, mec="white", label="LLM vs. panel")
h2, = ax.plot([], [], "o", color=AQUA, mec="white", label="Expert vs. other 4")
h3, = ax.plot([], [], "D", mfc="white", mec=ORANGE, mew=1.5, label="Mean confidence")
ax.legend(handles=[h1, h2, h3], loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=3,
          frameon=False, handletextpad=0.2, columnspacing=0.8)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig_accuracy_confidence.pdf")
plt.close(fig)

# Fig. 2: pooled confusion matrix of the models against the panel
K = np.zeros((5, 5), dtype=int)
for p in P:
    for a, r in zip(p, PANEL):
        K[SEV[r], SEV[a]] += 1
fig, ax = plt.subplots(figsize=(3.2, 2.45))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "seqblue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#2a78d6", "#184f95", "#0d366b"])
im = ax.imshow(K, cmap=cmap, vmin=0, vmax=K.max())
for i in range(5):
    for j in range(5):
        v = K[i, j]
        ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                color="white" if v > 0.6 * K.max() else (INK if v else "#b5b4ae"),
                fontweight="bold" if i == j else "normal")
ax.set_xticks(range(5), CLASS_NAMES, rotation=25, ha="right")
ax.set_yticks(range(5), [f"{c} ({PANEL.count(CLASSES[i])})" for i, c in enumerate(CLASS_NAMES)])
ax.set_xlabel("Model classification (7 models pooled)")
ax.set_ylabel("Panel reference (n cases)")
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-.5, 5), minor=True)
ax.set_yticks(np.arange(-.5, 5), minor=True)
ax.grid(which="minor", color="white", lw=2)
ax.tick_params(which="both", length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=6.5, length=0)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig_confusion.pdf")
plt.close(fig)
print("\nFigures written to Figures/ and Tables/")
