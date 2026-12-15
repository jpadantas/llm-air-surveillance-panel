"""Runs the four local models with the two-output prompt.

The prompt (Prompts/prompt_two_output_pt.txt) asks for the class and the
recommended actions as separate outputs, allows more than one action, and asks
for a probability for every class. Everything else matches the isolated
condition of Code/rerun_batch_vs_isolated.py: one call per case, the same case
text, temperature 0.2, the same context window, and seeds 1 to 5. That condition
is the comparison.

Outputs
  Outputs/two_output/<model>/rep<k>.txt   raw answers
  Data/two_output_labels.csv              case, model, rep, label, p_R, p_U, p_W, p_S, p_H, actions
  Outputs/two_output/run_info.json        Ollama version, model digests, settings

Usage:  python Code/run_two_output.py [--reps 5] [--models mistral:7b ...]
"""
import argparse
import csv
import json
import re
import time
from datetime import datetime, timezone

import requests

from rerun_batch_vs_isolated import (DEFAULT_CTX, MODELS, NUM_CTX, ROOT, TEMPERATURE, URL,
                                     chat, label_conf, parse_cases)

PNAMES = [("R", r"Regular"), ("U", r"Desconhecido"), ("W", r"A\s+vigiar"),
          ("S", r"Suspeito"), ("H", r"Hostil")]
ACTIONS = [("A", r"acompanhamento|acompanhar"), ("T", r"registrar|TADREL"), ("D", r"DIVOC"),
           ("V", r"averigua"), ("O", r"outra\s*:")]
FIELDS = ["case", "model", "rep", "label", "p_R", "p_U", "p_W", "p_S", "p_H", "actions"]


def probs(block):
    """Probabilities as stated (0-100) from the 'Probabilidades' line, or Nones."""
    m = re.search(r"Probabilidades\s*:\s*(.*)", block.replace("*", ""), re.I)
    out = {}
    for k, pat in PNAMES:
        v = re.search(pat + r"\s*[:=]?\s*\[?\s*(\d+(?:[.,]\d+)?)", m.group(1), re.I) if m else None
        out[k] = float(v.group(1).replace(",", ".")) if v else None
    return out


def actions(block):
    m = re.search(r"Condutas?\s+recomendadas?\s*:\s*(.*)", block.replace("*", ""), re.I)
    return "".join(k for k, pat in ACTIONS if m and re.search(pat, m.group(1), re.I))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    args = ap.parse_args()

    cases = parse_cases((ROOT / "Scenarios" / "cases_pt.txt").read_text(encoding="utf-8"))
    system = (ROOT / "Prompts" / "prompt_two_output_pt.txt").read_text(encoding="utf-8").strip()
    out_dir = ROOT / "Outputs" / "two_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    tags = {m["name"]: m["digest"] for m in requests.get(f"{URL}/api/tags", timeout=60).json()["models"]}
    info = {"date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ollama_version": requests.get(f"{URL}/api/version", timeout=60).json()["version"],
            "temperature": TEMPERATURE, "num_ctx": {m: NUM_CTX.get(m, DEFAULT_CTX) for m in args.models},
            "seeds": list(range(1, args.reps + 1)), "digests": {m: tags.get(m) for m in args.models}}

    csv_path = ROOT / "Data" / "two_output_labels.csv"
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8"))) if csv_path.exists() else []
    done = {(r["model"], r["rep"]) for r in rows}
    for tag in args.models:
        name = MODELS[tag]
        (out_dir / tag.replace(":", "_")).mkdir(exist_ok=True)
        for rep in range(1, args.reps + 1):
            if (name, str(rep)) in done:
                continue
            t0, raw, miss = time.time(), [], 0
            for n, body in cases:
                ans, *_ = chat(tag, system, body, seed=rep)
                raw.append(f"## Caso {n:02d}\n\n{ans}\n")
                lab, _ = label_conf(ans)
                p = probs(ans)
                miss += lab is None or None in p.values()
                rows.append({"case": n, "model": name, "rep": rep, "label": lab or "",
                             **{f"p_{k}": "" if v is None else v for k, v in p.items()},
                             "actions": actions(ans)})
            (out_dir / tag.replace(":", "_") / f"rep{rep}.txt").write_text("\n".join(raw), encoding="utf-8")
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)
            print(f"{name:13s} rep{rep}: {time.time() - t0:6.0f}s, incomplete {miss}", flush=True)
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
