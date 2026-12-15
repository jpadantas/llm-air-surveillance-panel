"""Two follow-up runs of the four local models, one case per call.

  english  : the original prompt and cases in English (Prompts/prompt_local_en.txt,
             Scenarios/cases_en.txt, each case followed by the English answer form).
             Control: the isolated condition of Code/rerun_batch_vs_isolated.py.
  fewshot  : the two-output prompt plus three worked examples, other cases with the
             panel's class and the actions chosen by most experts (one panel-Unknown
             case, one panel-Regular case, and one more severe case, never the case
             being judged). Control: Code/run_two_output.py.

Same settings as the other runs: temperature 0.2, same context window, seeds 1 to 5.

Outputs
  Outputs/followups/<condition>/<model>/rep<k>.txt   raw answers
  Data/followup_labels.csv    case, model, condition, rep, label, confidence, p_R..p_H, actions
  Outputs/followups/run_info.json

Usage:  python Code/run_followups.py [--conditions english fewshot] [--reps 5]
"""
import argparse
import csv
import json
import random
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

import requests

from rerun_batch_vs_isolated import (DEFAULT_CTX, MODELS, NUM_CTX, ROOT, TEMPERATURE, URL,
                                     chat, label_conf, parse_cases)
from run_two_output import actions, probs

FIELDS = ["case", "model", "condition", "rep", "label", "confidence",
          "p_R", "p_U", "p_W", "p_S", "p_H", "actions"]
CLASS_EN = {"regular": "R", "unknown": "U", "watch": "W", "suspicious": "S", "hostile": "H"}
ACTIONS_EN = [("A", r"monitor"), ("T", r"record|TADREL"), ("D", r"DIVOC"),
              ("V", r"investigat"), ("O", r"other\s*:")]
FORM_EN = """1. Classification            [ ] Regular  [ ] Unknown  [ ] Watch  [ ] Suspicious  [ ] Hostile
2. Up to three deciding factors  1) ______  2) ______  3) ______
3. Confidence                ______ %
4. Recommended action        [ ] Monitor  [ ] Record/TADREL  [ ] Forward to DIVOC  [ ] Recommend an investigation  [ ] Other: ______"""
CLASS_PT = {"R": "Regular", "U": "Desconhecido", "W": "A vigiar", "S": "Suspeito", "H": "Hostil"}
ACT_PT = {"A": "Continuar acompanhamento", "T": "Registrar o tráfego", "D": "Encaminhar à DIVOC",
          "V": "Recomendar medida de averiguação", "O": "Outra"}


def parse_en(block):
    t = block.replace("*", "")
    m = re.search(r"Classification\s*:\s*\[?\s*([A-Za-z]+)", t, re.I)
    lab = CLASS_EN.get(m.group(1).lower()) if m else None
    c = re.search(r"Confidence\s*:\s*(\d+)", t, re.I)
    a = re.search(r"Recommended\s+actions?\s*:\s*(.*)", t, re.I)
    act = "".join(k for k, pat in ACTIONS_EN if a and re.search(pat, a.group(1), re.I))
    return lab, (int(c.group(1)) if c else None), act


def panel_info():
    lab, act = defaultdict(list), defaultdict(list)
    with open(ROOT / "Data" / "expert_labels.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lab[int(r["case"])].append(r["label"])
            act[int(r["case"])].append(r["actions"])
    panel = {c: Counter(v).most_common(1)[0][0] for c, v in lab.items()}
    acts = {}
    for c, v in act.items():
        cnt = Counter(ch for a in v for ch in set(a))
        maj = [k for k in "ATDVO" if cnt[k] >= 3]
        acts[c] = maj or [cnt.most_common(1)[0][0]]
    return panel, acts


def strip_form(body):
    return body.split("\n1. Classifica")[0].strip()


def fewshot_system(base, case, rep, cases_pt, panel, acts):
    rng = random.Random(1000 * rep + case)
    pools = [[c for c in panel if panel[c] == "U" and c != case],
             [c for c in panel if panel[c] == "R" and c != case],
             [c for c in panel if panel[c] in "WSH" and c != case]]
    ex = [rng.choice(p) for p in pools]
    rng.shuffle(ex)
    text = ["Exemplos avaliados por controladores",
            "A seguir há três cenários já avaliados por um painel de controladores de defesa aérea, com a "
            "classificação e as condutas escolhidas pela maioria. Use-os apenas como referência de critério. "
            "Eles não são o caso a avaliar.", ""]
    for i, c in enumerate(ex, 1):
        text += [f"Exemplo {i}", strip_form(cases_pt[c]),
                 f"Classificação do painel: {CLASS_PT[panel[c]]}",
                 f"Condutas do painel: {', '.join(ACT_PT[a] for a in acts[c])}", ""]
    return base + "\n\n" + "\n".join(text).strip(), ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["english", "fewshot"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    args = ap.parse_args()

    cases_pt = dict(parse_cases((ROOT / "Scenarios" / "cases_pt.txt").read_text(encoding="utf-8")))
    en = (ROOT / "Scenarios" / "cases_en.txt").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^(CASE\s+\d+)\s*$", en)
    cases_en = {int(parts[i].split()[1]): parts[i + 1].strip().rstrip("-").strip() + "\n\n" + FORM_EN
                for i in range(1, len(parts), 2)}
    assert len(cases_en) == 20 == len(cases_pt)
    sys_en = (ROOT / "Prompts" / "prompt_local_en.txt").read_text(encoding="utf-8").strip()
    sys_two = (ROOT / "Prompts" / "prompt_two_output_pt.txt").read_text(encoding="utf-8").strip()
    panel, acts = panel_info()

    out = ROOT / "Outputs" / "followups"
    out.mkdir(parents=True, exist_ok=True)
    tags = {m["name"]: m["digest"] for m in requests.get(f"{URL}/api/tags", timeout=60).json()["models"]}
    info = {"date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ollama_version": requests.get(f"{URL}/api/version", timeout=60).json()["version"],
            "temperature": TEMPERATURE, "num_ctx": {m: NUM_CTX.get(m, DEFAULT_CTX) for m in args.models},
            "seeds": list(range(1, args.reps + 1)), "digests": {m: tags.get(m) for m in args.models},
            "fewshot_examples": {}}
    csv_path = ROOT / "Data" / "followup_labels.csv"
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8"))) if csv_path.exists() else []
    done = {(r["model"], r["condition"], r["rep"]) for r in rows}

    for cond in args.conditions:
        for tag in args.models:
            name = MODELS[tag]
            d = out / cond / tag.replace(":", "_")
            d.mkdir(parents=True, exist_ok=True)
            for rep in range(1, args.reps + 1):
                if (name, cond, str(rep)) in done:
                    continue
                t0, raw, miss = time.time(), [], 0
                for n in sorted(cases_pt):
                    if cond == "english":
                        ans, *_ = chat(tag, sys_en, cases_en[n], seed=rep)
                        lab, conf, act = parse_en(ans)
                        p = {k: None for k in "RUWSH"}
                    else:
                        system, ex = fewshot_system(sys_two, n, rep, cases_pt, panel, acts)
                        info["fewshot_examples"][f"case{n:02d}_rep{rep}"] = ex
                        ans, *_ = chat(tag, system, cases_pt[n], seed=rep)
                        lab, conf = label_conf(ans)
                        p, act = probs(ans), actions(ans)
                        miss += None in p.values()
                    miss += lab is None
                    raw.append(f"## Case {n:02d}\n\n{ans}\n")
                    rows.append({"case": n, "model": name, "condition": cond, "rep": rep,
                                 "label": lab or "", "confidence": "" if conf is None else conf,
                                 **{f"p_{k}": "" if v is None else v for k, v in p.items()},
                                 "actions": act})
                (d / f"rep{rep}.txt").write_text("\n".join(raw), encoding="utf-8")
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS)
                    w.writeheader()
                    w.writerows(rows)
                print(f"{cond:8s} {name:13s} rep{rep}: {time.time() - t0:6.0f}s, incomplete {miss}", flush=True)
                (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
