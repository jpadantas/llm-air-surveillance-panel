"""Reruns the four local models in two conditions, with repetitions.

  isolated : one call per case, system prompt = Prompts/prompt_local_pt.txt
             (the protocol used for the local models in July 2026)
  batch    : one call with all 20 cases, system prompt = Prompts/prompt_hosted_pt.txt
             (the protocol used for the hosted models in July 2026)

Both conditions use the same model weights, temperature 0.2, the same context
window, and the same seeds, so differences come from the way the cases are sent.
The case text is Scenarios/cases_pt.txt, as in July (each case is followed by the
experts' answer form).

Outputs
  Outputs/rerun/<model>/<condition>_rep<k>.txt   raw answers
  Data/rerun_labels.csv                          case, model, condition, rep, label, confidence
  Outputs/rerun/run_info.json                    Ollama version, model digests, settings

Usage:  python Code/rerun_batch_vs_isolated.py [--reps 5] [--models mistral:7b ...]
Needs:  Ollama running on localhost:11434 with the models pulled; requests
"""
import argparse
import csv
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
URL = "http://localhost:11434"
MODELS = {  # Ollama tag -> name used in the paper
    "mistral:7b": "Mistral 7B",
    "llama3.1:8b": "Llama 3.1 8B",
    "gemma2:9b": "Gemma2 9B",
    "qwen2.5:14b": "Qwen2.5 14B",
}
NUM_CTX = {"gemma2:9b": 8192}           # Gemma2 was trained with an 8k window
DEFAULT_CTX = 16384
TEMPERATURE = 0.2
CLASS = {"regular": "R", "desconhecido": "U", "a vigiar": "W", "suspeito": "S", "hostil": "H"}


def parse_cases(text):
    parts = re.split(r"(?m)^(CASO\s+\d+)\s*$", text)
    return [(int(re.search(r"\d+", parts[i]).group()), parts[i + 1].strip())
            for i in range(1, len(parts), 2)]


def chat(model, system, user, seed):
    body = {"model": model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": TEMPERATURE, "seed": seed,
                        "num_ctx": NUM_CTX.get(model, DEFAULT_CTX), "num_predict": 6000}}
    r = requests.post(f"{URL}/api/chat", json=body, timeout=3600)
    r.raise_for_status()
    d = r.json()
    return d["message"]["content"], d.get("prompt_eval_count"), d.get("eval_count"), d.get("done_reason")


def label_conf(block):
    """Class letter and confidence from one answer, or (None, None)."""
    t = block.replace("*", "")
    m = re.search(r"Classifica[çc][ãa]o\s*:\s*\[?\s*([A-Za-zÀ-ú ]+)", t, re.I)
    lab = None
    if m:
        word = m.group(1).strip().lower()
        for k, v in CLASS.items():
            if word.startswith(k):
                lab = v
                break
    c = re.search(r"Confian[çc]a\s*:\s*(\d+)", t, re.I)
    return lab, (int(c.group(1)) if c else None)


def split_batch(text):
    """Map case number -> answer block, using the 'Caso XX' headers."""
    t = text.replace("*", "").replace("#", "")
    parts = re.split(r"(?mi)^\s*Caso\s+(\d+)\s*[:.\-]?\s*$", t)
    if len(parts) < 3:                      # header on the same line as other text
        parts = re.split(r"(?i)\bCaso\s+(\d{1,2})\b", t)
    out = {}
    for i in range(1, len(parts) - 1, 2):
        n = int(parts[i])
        if n not in out:
            out[n] = parts[i + 1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    args = ap.parse_args()

    cases = parse_cases((ROOT / "Scenarios" / "cases_pt.txt").read_text(encoding="utf-8"))
    raw_cases = (ROOT / "Scenarios" / "cases_pt.txt").read_text(encoding="utf-8")
    sys_iso = (ROOT / "Prompts" / "prompt_local_pt.txt").read_text(encoding="utf-8").strip()
    sys_bat = (ROOT / "Prompts" / "prompt_hosted_pt.txt").read_text(encoding="utf-8").strip()
    out_dir = ROOT / "Outputs" / "rerun"
    out_dir.mkdir(parents=True, exist_ok=True)

    tags = {m["name"]: m["digest"] for m in requests.get(f"{URL}/api/tags", timeout=60).json()["models"]}
    info = {"date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ollama_version": requests.get(f"{URL}/api/version", timeout=60).json()["version"],
            "temperature": TEMPERATURE, "num_ctx": {m: NUM_CTX.get(m, DEFAULT_CTX) for m in args.models},
            "seeds": list(range(1, args.reps + 1)),
            "digests": {m: tags.get(m) for m in args.models}, "notes": []}

    csv_path = ROOT / "Data" / "rerun_labels.csv"
    rows = []
    if csv_path.exists():                   # resume: keep finished runs
        rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    done = {(r["model"], r["condition"], r["rep"]) for r in rows}

    for tag in args.models:
        name = MODELS[tag]
        (out_dir / tag.replace(":", "_")).mkdir(exist_ok=True)
        for rep in range(1, args.reps + 1):
            for cond in ("isolated", "batch"):
                if (name, cond, str(rep)) in done:
                    continue
                t0 = time.time()
                got, raw = {}, []
                if cond == "isolated":
                    for n, body in cases:
                        ans, *_ = chat(tag, sys_iso, body, seed=rep)
                        raw.append(f"## Caso {n:02d}\n\n{ans}\n")
                        got[n] = label_conf(ans)
                else:
                    ans, p_tok, e_tok, reason = chat(tag, sys_bat, raw_cases, seed=rep)
                    raw.append(ans)
                    blocks = split_batch(ans)
                    got = {n: label_conf(blocks[n]) if n in blocks else (None, None) for n, _ in cases}
                    if reason != "stop":
                        info["notes"].append(f"{tag} batch rep{rep}: done_reason={reason}, "
                                             f"prompt={p_tok}, output={e_tok} tokens")
                (out_dir / tag.replace(":", "_") / f"{cond}_rep{rep}.txt").write_text(
                    "\n".join(raw), encoding="utf-8")
                for n, _ in cases:
                    lab, conf = got.get(n, (None, None))
                    rows.append({"case": n, "model": name, "condition": cond, "rep": rep,
                                 "label": lab or "", "confidence": "" if conf is None else conf})
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=["case", "model", "condition", "rep", "label", "confidence"])
                    w.writeheader()
                    w.writerows(rows)
                miss = sum(1 for n, _ in cases if not got.get(n, (None,))[0])
                print(f"{name:13s} {cond:8s} rep{rep}: {time.time() - t0:6.0f}s, unparsed {miss}", flush=True)
        (out_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
