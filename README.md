# LLMs for air-surveillance interpretation

Data and code for the paper *Large Language Models for Air-Surveillance Interpretation: An Evaluation Against an Expert Panel* (G. Dietzsch, J. P. A. Dantas, E. H. Shiguemori), submitted to IGARSS 2027.

Seven large language models (three hosted, four run locally with Ollama) and five Brazilian Air Force air-surveillance controllers classified the same 20 surveillance scenarios into five classes: Regular, Unknown, Watch, Suspicious, and Hostile. This repository holds the scenarios, the prompts, every label, and the code that reproduces all numbers, tables, and figures in the paper.

## Contents

| Path | What it is |
|---|---|
| `Scenarios/cases_pt.txt` | The 20 scenarios in Portuguese, each followed by the experts' answer form, exactly as given to experts and models (the form text was part of the model input too) |
| `Scenarios/cases_en.txt` | English translation, for readers |
| `Prompts/prompt_local_pt.txt` | System prompt sent to the local models, one case per call |
| `Prompts/prompt_hosted_pt.txt` | Prompt given to the hosted models, all 20 cases in one chat |
| `Prompts/prompt_hosted_en.txt` | English translation of the hosted prompt |
| `Prompts/prompt_local_en.txt` | English version of the local prompt, for the English follow-up run |
| `Prompts/prompt_two_output_pt.txt` | Follow-up prompt that asks for the class and the actions separately, with a probability for every class |
| `Data/expert_labels.csv` | 100 expert judgments (5 experts x 20 cases), anonymized as E1 to E5 |
| `Data/model_labels.csv` | 140 model judgments (7 models x 20 cases) |
| `Outputs/hosted/` | Full answers of the three hosted models |
| `Data/rerun_labels.csv` | 800 labels from the December 2026 reruns of the local models (4 models x 2 modes x 5 runs x 20 cases) |
| `Outputs/rerun/` | Raw rerun answers, run settings (`run_info.json`), and the output of `Code/analysis_rerun.py` |
| `Code/analysis.py` | Computes every statistic and writes the figures and the per-case table |
| `Code/classificar_casos.py` | Script used to query the local models through the Ollama API |
| `Code/rerun_batch_vs_isolated.py` | Reruns the local models one case per call and with all cases in one call |
| `Code/analysis_rerun.py` | Summarizes the reruns |
| `Code/run_two_output.py`, `Code/analysis_two_output.py` | Run and summarize the two-output prompt on the local models |
| `Code/run_followups.py`, `Code/analysis_followups.py` | Run the English and worked-example variants and compare all prompt conditions |
| `Code/run_hosted_api.py`, `Code/run_hosted_api.ipynb`, `Code/analysis_hosted_api.py` | Run the hosted models through their APIs in the same design (Colab notebook included) and summarize them |
| `Data/hosted_api_labels.csv`, `Outputs/hosted_api/` | Labels, probabilities, actions, and raw answers of the hosted models through their APIs (3 models x 4 conditions x 5 runs x 20 cases), with run settings and the summary |
| `Data/followup_labels.csv`, `Outputs/followups/` | Labels and raw answers from the English and worked-example runs (4 models x 2 variants x 5 runs x 20 cases) |
| `Data/two_output_labels.csv`, `Outputs/two_output/` | Labels, probabilities, actions, and raw answers from the two-output prompt (4 models x 5 runs x 20 cases) |
| `analysis_output.txt` | Output of `Code/analysis.py` |
| `Figures/`, `Tables/` | Outputs of `Code/analysis.py` |

## Data format

`expert_labels.csv` has the columns `case, expert, label, confidence, actions`. `model_labels.csv` has `case, model, label, confidence`. `rerun_labels.csv` has `case, model, condition, rep, label, confidence`, with an empty label when the answer marked no class. `two_output_labels.csv` has `case, model, rep, label, p_R, p_U, p_W, p_S, p_H, actions`, with the probabilities as stated (0 to 100) and the actions coded as in `expert_labels.csv`.

- `label` is one class letter, ordered by severity: `R` Regular, `U` Unknown, `W` Watch, `S` Suspicious, `H` Hostile.
- `confidence` is the stated confidence, from 0 to 100.
- `actions` lists the recommended actions, one letter each: `A` monitor, `T` record (TADREL), `D` forward to the air-defense operations division (DIVOC), `V` recommend an investigation, `O` other.

## How the models were queried

All models were queried on 27 July 2026, with one answer per model and case.

- **Hosted models** (GPT-5.6 Thinking, Gemini 2.5 Flash, Claude Sonnet 5): web chat interfaces at default settings. The prompt and a file with all 20 cases were sent in a single chat, with an instruction to judge each case on its own.
- **Local models** (Ollama tags `mistral:7b`, `llama3.1:8b`, `gemma2:9b`, `qwen2.5:14b`): `Code/classificar_casos.py`, one separate call per case with the system prompt and the case text, temperature 0.2, other options at Ollama defaults.

The two prompts differ only in their last paragraph. The full answers of the hosted models are in `Outputs/hosted/`.

## Reruns of the local models

Because the hosted and local models were queried differently, the four local models were rerun in December 2026 with the same weights and settings (temperature 0.2, seeds 1 to 5, context window 16,384 tokens, 8,192 for Gemma2 9B). Each run was made in two modes:

- **isolated**: one call per case with `Prompts/prompt_local_pt.txt`, as in July;
- **batch**: one call with all 20 cases and `Prompts/prompt_hosted_pt.txt`, as the hosted models received them.

```bash
python Code/rerun_batch_vs_isolated.py --reps 5
python Code/analysis_rerun.py
```

In batch mode, Gemma2 9B copied the answer form without marking any class in all five runs, so those labels are empty. Llama 3.1 8B declined to answer case 15 once in isolated mode. Results are in `Outputs/rerun/analysis_rerun_output.txt`.

## Reproducing the results

```bash
pip install -r requirements.txt
python Code/analysis.py
```

The script runs in about two minutes and prints every number reported in the paper. The bootstrap uses a fixed seed, so the output matches `analysis_output.txt`.

To query the local models as in July, install [Ollama](https://ollama.com), pull the four models, and run:

```bash
python Code/classificar_casos.py --file Scenarios/cases_pt.txt \
    --models mistral:7b llama3.1:8b gemma2:9b qwen2.5:14b --output-dir Outputs/local
```

## Two-output prompt

To test whether the escalation comes from mixing up the class of a track with the response it needs, the local models were also run with `Prompts/prompt_two_output_pt.txt`. It tells the model that a track can stay Unknown and still be forwarded to DIVOC or investigated, accepts several actions, and asks for a probability for every class. The control is the isolated condition of the reruns (same cases, settings, and seeds).

```bash
python Code/run_two_output.py --reps 5
python Code/analysis_two_output.py
```

Results are in `Outputs/two_output/analysis_two_output_output.txt`.

## Further prompt variants

Two more variants keep the same design (one case per call, seeds 1 to 5):

- **english**: the original prompt and the cases in English, each case followed by the English answer form. Control: the original Portuguese prompt.
- **fewshot**: the two-output prompt plus three worked examples, each another case with the panel's class and the actions chosen by at least three experts. Each set has one panel-Unknown case, one panel-Regular case, and one more severe case, and never includes the case being judged. The examples come from the same 20 cases, which favors this variant. Control: the two-output prompt.

```bash
python Code/run_followups.py --reps 5
python Code/analysis_followups.py
```

`followup_labels.csv` has `case, model, condition, rep, label, confidence, p_R, p_U, p_W, p_S, p_H, actions`. Results for all four prompt conditions are in `Outputs/followups/analysis_followups_output.txt`.

## Hosted models through their APIs

`Code/run_hosted_api.py` repeats the hosted runs through the providers' APIs, five times per condition, with the same system prompts and messages as the local runs: `isolated`, `batch`, `two_output`, and `fewshot`. The `fewshot` condition gives each case and repetition the same three worked examples as the local runs (`fewshot_system()` in `Code/run_followups.py`). Sampling stays at each provider's defaults, as in the July web chats, and the APIs take no seed. Gemini 2.5 Flash is no longer served, so Gemini 3.6 Flash (`gemini-3.6-flash`) replaces it. Answers that are already saved are never requested again. Keys are read from the environment variables `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `GEMINI_API_KEY`.

The easiest way to run it is the notebook `Code/run_hosted_api.ipynb` in Google Colab, with the keys stored as Colab secrets. From a terminal:

```bash
python Code/run_hosted_api.py --step plan     # free: lists the calls to make
python Code/run_hosted_api.py --step test     # one short call per model
python Code/run_hosted_api.py --step pilot    # one call per model and condition
python Code/run_hosted_api.py --step run      # all missing calls
python Code/analysis_hosted_api.py            # writes Data/hosted_api_labels.csv and the summary
```

The runs reported in the paper were made on 17 December 2026 from commit `0058730` and are in `Outputs/hosted_api/` (1,200 answers, none truncated or unreadable). `run_info.json` records the model ids, prompt hashes, package versions and sessions. Claude and GPT ran in one results folder. Gemini ran in a second folder after an earlier attempt stopped when the account ran out of credit, and that attempt is not used. `hosted_api_labels.csv` has `case, model, condition, rep, label, confidence, p_R, p_U, p_W, p_S, p_H, actions, model_api, stop`. The summary is in `Outputs/hosted_api/analysis_hosted_api_output.txt`.

## License

Code under the MIT License (`LICENSE`). Scenarios, prompts, and labels under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Citation

The citation will be added once the paper is published.
