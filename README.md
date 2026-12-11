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
| `Data/expert_labels.csv` | 100 expert judgments (5 experts x 20 cases), anonymized as E1 to E5 |
| `Data/model_labels.csv` | 140 model judgments (7 models x 20 cases) |
| `Outputs/hosted/` | Full answers of GPT-5.6 Thinking and Claude Sonnet 5 |
| `Code/analysis.py` | Computes every statistic and writes the figures and the per-case table |
| `Code/classificar_casos.py` | Script used to query the local models through the Ollama API |
| `analysis_output.txt` | Output of `Code/analysis.py` |
| `Figures/`, `Tables/` | Outputs of `Code/analysis.py` |

## Data format

`expert_labels.csv` has the columns `case, expert, label, confidence, actions`. `model_labels.csv` has `case, model, label, confidence`.

- `label` is one class letter, ordered by severity: `R` Regular, `U` Unknown, `W` Watch, `S` Suspicious, `H` Hostile.
- `confidence` is the stated confidence, from 0 to 100.
- `actions` lists the recommended actions, one letter each: `A` monitor, `T` record (TADREL), `D` forward to the air-defense operations division (DIVOC), `V` recommend an investigation, `O` other.

## How the models were queried

All models were queried on 27 July 2026, with one answer per model and case.

- **Hosted models** (GPT-5.6 Thinking, Gemini 2.5 Flash, Claude Sonnet 5): web chat interfaces at default settings. The prompt and a file with all 20 cases were sent in a single chat, with an instruction to judge each case on its own.
- **Local models** (Ollama tags `mistral:7b`, `llama3.1:8b`, `gemma2:9b`, `qwen2.5:14b`): `Code/classificar_casos.py`, one separate call per case with the system prompt and the case text, temperature 0.2, other options at Ollama defaults.

The two prompts differ only in their last paragraph. The full answers of GPT-5.6 Thinking and Claude Sonnet 5 are in `Outputs/hosted/`. The answers of the other models will be added later.

## Reproducing the results

```bash
pip install -r requirements.txt
python Code/analysis.py
```

The script runs in about two minutes and prints every number reported in the paper. The bootstrap uses a fixed seed, so the output matches `analysis_output.txt`.

To query local models again, install [Ollama](https://ollama.com), pull the four models, and run:

```bash
python Code/classificar_casos.py --file Scenarios/cases_pt.txt \
    --models mistral:7b llama3.1:8b gemma2:9b qwen2.5:14b --output-dir Outputs/local
```

## License

Code under the MIT License (`LICENSE`). Scenarios, prompts, and labels under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Citation

The citation will be added once the paper is published.
