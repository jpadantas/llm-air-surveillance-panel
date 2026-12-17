"""Runs the hosted models through their APIs in the same design as the local reruns.

Conditions (each case is the text of Scenarios/cases_pt.txt, with the answer form):
  isolated    one call per case, system prompt = Prompts/prompt_local_pt.txt
  batch       one call with all 20 cases, system prompt = Prompts/prompt_hosted_pt.txt
  two_output  one call per case, system prompt = Prompts/prompt_two_output_pt.txt
  fewshot     one call per case, system prompt = the two-output prompt plus three worked
              examples, built by fewshot_system() in Code/run_followups.py with the same
              seed rule, so each case and repetition gets the same examples as the local runs

The local runs used the same system prompts and the same user messages, so the only
differences are the model and the provider's default sampling settings, which are
not changed here (the July web chats also ran at default settings). The APIs take
no seed, so repetitions are independent samples.

Outputs, one folder per model and condition:
  <out>/<model>/<condition>/rep<k>_case<nn>.txt   raw answer (batch: rep<k>_batch.txt)
  <out>/<model>/<condition>/rep<k>_case<nn>.json  model id returned by the API, stop reason,
                                                  tokens, time
  <out>/run_info.json                             settings, file hashes, package versions

Files that already exist are never requested again, so a run can be stopped and resumed
without paying twice. Keys come from the environment variables ANTHROPIC_API_KEY,
OPENAI_API_KEY and GEMINI_API_KEY.

Usage (the notebook Code/run_hosted_api.ipynb wraps these steps for Google Colab):
  python Code/run_hosted_api.py --out Outputs/hosted_api --step plan
  python Code/run_hosted_api.py --out Outputs/hosted_api --step pilot
  python Code/run_hosted_api.py --out Outputs/hosted_api --step run
  python Code/run_hosted_api.py --out Outputs/hosted_api --step check
"""
import argparse
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS = {  # name used in the paper -> provider and API model id
    "Claude Sonnet 5": {"provider": "anthropic", "id": "claude-sonnet-5"},
    "GPT-5.6 Thinking": {"provider": "openai", "id": "gpt-5.6-sol"},
    "Gemini 3.6 Flash": {"provider": "gemini", "id": "gemini-3.6-flash"},
}
SYSTEM = {
    "isolated": "prompt_local_pt.txt",
    "batch": "prompt_hosted_pt.txt",
    "two_output": "prompt_two_output_pt.txt",
    "fewshot": "prompt_two_output_pt.txt",       # plus three worked examples per case
}
CONDITIONS = list(SYSTEM)
REPS = 5
MAX_TOKENS = 16000
PAUSE = 1.0
FATAL = ("400", "401", "403", "404", "not_found", "permission", "invalid_api_key",
         "authentication", "model_not_found", "insufficient_quota", "billing")
CLASS = {"regular": "R", "desconhecido": "U", "a vigiar": "W", "suspeito": "S", "hostil": "H"}


# ---------- inputs ----------
def parse_cases(text):
    parts = re.split(r"(?m)^(CASO\s+\d+)\s*$", text)
    return [(int(re.search(r"\d+", parts[i]).group()), parts[i + 1].strip())
            for i in range(1, len(parts), 2)]


def inputs(conditions):
    raw = (ROOT / "Scenarios" / "cases_pt.txt").read_text(encoding="utf-8")
    cases = parse_cases(raw)
    systems, skipped = {}, []
    for c in conditions:
        f = ROOT / "Prompts" / SYSTEM[c]
        if f.exists():
            systems[c] = f.read_text(encoding="utf-8").strip()
        else:
            skipped.append(c)
    return raw, cases, systems, skipped


def tasks(cond, system, reps, cases, raw):
    """(path stem, system prompt, user message, examples) for every call of one condition."""
    out = []
    if cond == "fewshot":
        from run_followups import fewshot_system, panel_info
        panel, acts = panel_info()
        cases_pt = dict(cases)
    for rep in range(1, reps + 1):
        if cond == "batch":
            out.append((f"rep{rep}_batch", system, raw, None))
        elif cond == "fewshot":
            for n, body in cases:
                s, ex = fewshot_system(system, n, rep, cases_pt, panel, acts)
                out.append((f"rep{rep}_case{n:02d}", s, body, ex))
        else:
            out += [(f"rep{rep}_case{n:02d}", system, body, None) for n, body in cases]
    return out


def slug(s):
    return re.sub(r"[^A-Za-z0-9.-]+", "_", s)


# ---------- API calls ----------
_clients = {}


def client(provider):
    if provider not in _clients:
        if provider == "anthropic":
            import anthropic
            _clients[provider] = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=0)
        elif provider == "openai":
            import openai
            _clients[provider] = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=0, timeout=900)
        else:
            from google import genai
            _clients[provider] = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _clients[provider]


def _anthropic(mid, system, user, max_tokens):
    r = client("anthropic").messages.create(model=mid, max_tokens=max_tokens, system=system,
                                            messages=[{"role": "user", "content": user}])
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    return text, {"model_api": r.model, "stop": r.stop_reason,
                  "tokens_in": r.usage.input_tokens, "tokens_out": r.usage.output_tokens}


def _openai(mid, system, user, max_tokens):
    r = client("openai").responses.create(model=mid, instructions=system, input=user,
                                          max_output_tokens=max_tokens, store=False)
    stop = r.status
    if getattr(r, "incomplete_details", None):
        stop += f" ({r.incomplete_details.reason})"
    return r.output_text or "", {"model_api": r.model, "stop": stop,
                                 "tokens_in": r.usage.input_tokens, "tokens_out": r.usage.output_tokens}


def _gemini(mid, system, user, max_tokens):
    from google.genai import types
    r = client("gemini").models.generate_content(
        model=mid, contents=user,
        config=types.GenerateContentConfig(system_instruction=system, max_output_tokens=max_tokens))
    u = r.usage_metadata
    stop = str(r.candidates[0].finish_reason) if r.candidates else "no candidate"
    out_tok = (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
    return r.text or "", {"model_api": getattr(r, "model_version", None) or mid, "stop": stop,
                          "tokens_in": u.prompt_token_count, "tokens_out": out_tok}


CALL = {"anthropic": _anthropic, "openai": _openai, "gemini": _gemini}


def call(cfg, system, user, max_tokens=MAX_TOKENS, name=""):
    for attempt in range(5):
        try:
            return CALL[cfg["provider"]](cfg["id"], system, user, max_tokens)
        except Exception as e:
            msg = str(e).lower()
            if attempt == 4 or any(k in msg for k in FATAL):
                raise
            wait = 15 * 2 ** attempt
            print(f"[{name}] temporary error ({type(e).__name__}), retrying in {wait}s", flush=True)
            time.sleep(wait)


def truncated(stop):
    s = str(stop).lower()
    return any(k in s for k in ("max_tokens", "max_output", "incomplete", "length"))


# ---------- parsing (same rules as the local runs) ----------
def label_conf(block):
    t = block.replace("*", "")
    m = re.search(r"Classifica[çc][ãa]o\s*:\s*\[?\s*([A-Za-zÀ-ú ]+)", t, re.I)
    lab = None
    if m:
        word = m.group(1).strip().lower()
        lab = next((v for k, v in CLASS.items() if word.startswith(k)), None)
    c = re.search(r"Confian[çc]a\s*:\s*(\d+)", t, re.I)
    return lab, (int(c.group(1)) if c else None)


def split_batch(text):
    t = text.replace("*", "").replace("#", "")
    parts = re.split(r"(?mi)^\s*Caso\s+(\d+)\s*[:.\-]?\s*$", t)
    if len(parts) < 3:
        parts = re.split(r"(?i)\bCaso\s+(\d{1,2})\b", t)
    out = {}
    for i in range(1, len(parts) - 1, 2):
        out.setdefault(int(parts[i]), parts[i + 1])
    return out


PNAMES = [("R", r"Regular"), ("U", r"Desconhecido"), ("W", r"A\s+vigiar"),
          ("S", r"Suspeito"), ("H", r"Hostil")]
ACTIONS = [("A", r"acompanhamento|acompanhar"), ("T", r"registrar|TADREL"), ("D", r"DIVOC"),
           ("V", r"averigua"), ("O", r"outra\s*:")]


def probs(block):
    m = re.search(r"Probabilidades\s*:\s*(.*)", block.replace("*", ""), re.I)
    out = {}
    for k, pat in PNAMES:
        v = re.search(pat + r"\s*[:=]?\s*\[?\s*(\d+(?:[.,]\d+)?)", m.group(1), re.I) if m else None
        out[k] = float(v.group(1).replace(",", ".")) if v else None
    return out


def actions(block):
    m = re.search(r"Condutas?\s+recomendadas?\s*:\s*(.*)", block.replace("*", ""), re.I)
    return "".join(k for k, pat in ACTIONS if m and re.search(pat, m.group(1), re.I))


def parse_folder(out):
    """One row per model, condition, rep and case, read from the saved answers."""
    out = Path(out)
    rows = []
    for mdir in sorted(p for p in out.iterdir() if p.is_dir()):
        name = next((n for n in MODELS if slug(n) == mdir.name), mdir.name)
        for cdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            cond = cdir.name
            for f in sorted(cdir.glob("rep*.txt")):
                rep = int(re.search(r"rep(\d+)", f.stem).group(1))
                text = f.read_text(encoding="utf-8")
                meta = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
                if cond == "batch":
                    blocks = split_batch(text)
                    items = [(n, blocks.get(n, "")) for n in range(1, 21)]
                else:
                    items = [(int(re.search(r"case(\d+)", f.stem).group(1)), text)]
                for n, block in items:
                    lab, conf = label_conf(block)
                    row = {"case": n, "model": name, "condition": cond, "rep": rep,
                           "label": lab or "", "confidence": "" if conf is None else conf,
                           "model_api": meta.get("model_api", ""), "stop": meta.get("stop", "")}
                    if cond in ("two_output", "fewshot"):
                        p = probs(block)
                        row.update({f"p_{k}": "" if v is None else v for k, v in p.items()})
                        row["actions"] = actions(block)
                    rows.append(row)
    return rows


# ---------- steps ----------
def save_info(out, models, conditions, reps, systems):
    info = {"date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "models": models, "conditions": conditions, "reps": reps, "max_tokens": MAX_TOKENS,
            "sampling": "provider defaults, no seed",
            "sha256": {f"Prompts/{SYSTEM[c]}": hashlib.sha256(s.encode()).hexdigest()
                       for c, s in systems.items()},
            "packages": {}}
    info["sha256"]["Scenarios/cases_pt.txt"] = hashlib.sha256(
        (ROOT / "Scenarios" / "cases_pt.txt").read_bytes()).hexdigest()
    for pkg in ("anthropic", "openai", "google-genai"):
        try:
            from importlib.metadata import version
            info["packages"][pkg] = version(pkg)
        except Exception:
            info["packages"][pkg] = None
    try:
        import subprocess
        info["repo_commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                             capture_output=True, text=True).stdout.strip()
    except Exception:
        info["repo_commit"] = None
    f = Path(out) / "run_info.json"
    old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    info["sessions"] = old.get("sessions", []) + [info["date_utc"]]
    f.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def plan(out, models=MODELS, conditions=CONDITIONS, reps=REPS):
    raw, cases, systems, skipped = inputs(conditions)
    print(f"Cases: {len(cases)}  |  repetitions: {reps}")
    for c in skipped:
        print(f"Skipped condition '{c}': Prompts/{SYSTEM[c]} does not exist yet")
    total = 0
    for name in models:
        for cond, system in systems.items():
            ts = tasks(cond, system, reps, cases, raw)
            done = sum((Path(out) / slug(name) / cond / f"{t[0]}.txt").exists() for t in ts)
            total += len(ts) - done
            print(f"  {name:18s} {cond:11s} {len(ts):4d} calls, {done:4d} already saved")
    print(f"Calls still to make: {total}")
    return total


def connection_test(models=MODELS):
    ok = True
    for name, cfg in models.items():
        try:
            text, meta = call(cfg, "Responda apenas: OK", "Teste", max_tokens=2000, name=name)
            print(f"OK   {name}: {text.strip()[:30]!r}  model returned by the API: {meta['model_api']}")
        except Exception as e:
            ok = False
            print(f"FAIL {name}: {type(e).__name__}: {str(e)[:300]}")
    return ok


def _run_model(out, name, cfg, systems, cases, raw, reps, only_first):
    for cond, system in systems.items():
        d = Path(out) / slug(name) / cond
        d.mkdir(parents=True, exist_ok=True)
        ts = tasks(cond, system, reps, cases, raw)
        if only_first:
            ts = ts[:1]
        for stem, sys_msg, user, examples in ts:
            f = d / f"{stem}.txt"
            if f.exists():
                continue
            t0 = time.time()
            try:
                text, meta = call(cfg, sys_msg, user, name=name)
            except Exception as e:
                print(f"[{name}] STOPPED at {cond} {stem}: {type(e).__name__}: {str(e)[:300]}", flush=True)
                return
            if examples:
                meta["fewshot_examples"] = examples
            meta.update({"seconds": round(time.time() - t0, 1),
                         "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            f.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            f.write_text(text, encoding="utf-8")     # written last: marks the call as done
            note = "  TRUNCATED, raise MAX_TOKENS" if truncated(meta["stop"]) else ""
            print(f"[{name}] {cond} {stem}: {meta['tokens_in']} in, {meta['tokens_out']} out{note}", flush=True)
            time.sleep(PAUSE)
    print(f"[{name}] done", flush=True)


def run(out, models=MODELS, conditions=CONDITIONS, reps=REPS, only_first=False):
    """Makes the missing calls. only_first=True makes one call per model and condition (pilot)."""
    raw, cases, systems, skipped = inputs(conditions)
    Path(out).mkdir(parents=True, exist_ok=True)
    save_info(out, models, list(systems), reps, systems)
    with ThreadPoolExecutor(max_workers=len(models)) as ex:
        for f in [ex.submit(_run_model, out, n, c, systems, cases, raw, reps, only_first)
                  for n, c in models.items()]:
            f.result()


def check(out, models=MODELS, conditions=CONDITIONS, reps=REPS):
    """Counts saved answers, labels read, truncations and probability sums. Returns True if clean."""
    raw, cases, systems, _ = inputs(conditions)
    rows = parse_folder(out) if Path(out).exists() else []
    clean = True
    for name in models:
        for cond in systems:
            r = [x for x in rows if x["model"] == name and x["condition"] == cond]
            expected = reps * len(cases)
            lab = sum(1 for x in r if x["label"])
            trunc = len({(x["rep"], x["case"] if cond != "batch" else 0) for x in r if truncated(x["stop"])})
            line = f"  {name:18s} {cond:11s} answers {len(r):4d}/{expected}, class read {lab:4d}"
            if cond in ("two_output", "fewshot"):
                sums = [sum(float(x[f"p_{k}"]) for k in "RUWSH") for x in r
                        if all(x.get(f"p_{k}") != "" for k in "RUWSH")]
                bad = sum(1 for s in sums if abs(s - 100) > 2)
                line += f", probabilities read {len(sums):4d} (sum off by >2: {bad})"
            if trunc:
                line += f", TRUNCATED {trunc}"
            ids = sorted({x["model_api"] for x in r if x["model_api"]})
            line += f"  [{', '.join(ids)}]"
            print(line)
            clean &= len(r) == expected and lab == expected and not trunc
    print("All answers present and readable." if clean else "Something is missing or unreadable, see above.")
    return clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "Outputs" / "hosted_api"))
    ap.add_argument("--step", choices=["plan", "test", "pilot", "run", "check"], required=True)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
    a = ap.parse_args()
    if a.step == "plan":
        plan(a.out, conditions=a.conditions, reps=a.reps)
    elif a.step == "test":
        connection_test()
    elif a.step in ("pilot", "run"):
        run(a.out, conditions=a.conditions, reps=a.reps, only_first=a.step == "pilot")
        check(a.out, conditions=a.conditions, reps=a.reps)
    else:
        check(a.out, conditions=a.conditions, reps=a.reps)


if __name__ == "__main__":
    main()
