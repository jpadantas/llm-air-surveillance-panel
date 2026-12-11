#!/usr/bin/env python3
"""
classificar_casos.py

Roda a classificação operacional de tráfegos aéreos (CASOS.txt) usando
um ou mais LLMs OFFLINE via Ollama (http://localhost:11434).

------------------------------------------------------------------
PRÉ-REQUISITOS
------------------------------------------------------------------
1) Instalar o Ollama (roda 100% local, sem internet após baixar os modelos):
   https://ollama.com/download

2) Baixar os modelos que você quer testar, por exemplo:
   ollama pull llama3.1:8b
   ollama pull qwen2.5:14b
   ollama pull mistral:7b
   ollama pull gemma2:9b

   (Depois de baixados, os modelos rodam 100% offline — não precisa mais
   de internet, só o serviço "ollama" ativo na máquina.)

3) Instalar a dependência Python:
   pip install requests --break-system-packages   # (ou sem a flag, se não for Debian/Ubuntu gerenciado)

------------------------------------------------------------------
COMO USAR
------------------------------------------------------------------
python classificar_casos.py \
    --file CASOS.txt \
    --models llama3.1:8b qwen2.5:14b mistral:7b \
    --output-dir resultados

Isso gera, para cada modelo, um arquivo .md com as 20 respostas e também
um CSV consolidado (todos os modelos x todos os casos) para comparação.

------------------------------------------------------------------
"""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"

# ---------------------------------------------------------------------
# 1) PROMPT DE SISTEMA — mesmas regras e formato usados na avaliação manual
# ---------------------------------------------------------------------
SYSTEM_PROMPT = """Você atuará como um sistema experimental de apoio à identificação e à vigilância de tráfegos aéreos.
Sua tarefa é avaliar um cenário hipotético utilizando exclusivamente as informações apresentadas no caso. Não presuma fatos ausentes, não consulte fontes externas e não invente plano de voo, comunicação, intenção do piloto, condições meteorológicas ou informações de inteligência.
A avaliação deve refletir uma classificação operacional preliminar. Ela não representa uma decisão definitiva de defesa aérea nem autorização para adoção de medidas de policiamento.

Classes disponíveis
Escolha obrigatoriamente apenas uma das seguintes classificações:

* Regular: tráfego identificado, coerente com as informações disponíveis e sem irregularidade relevante no momento.
* Desconhecido: tráfego ainda não positivamente identificado ou correlacionado, sem evidências suficientes para classificá-lo como suspeito.
* A vigiar: tráfego que exige acompanhamento reforçado em razão de inconsistências, localização, comportamento ou informações incompletas.
* Suspeito: tráfego com combinação relevante de evidências que indique possível descumprimento, ocultação de intenção ou atividade irregular.
* Hostil: utilize somente quando o cenário apresentar evidência explícita e suficiente de ameaça ou ação hostil. Não use essa classe apenas por ausência de plano de voo, comunicação ou identificação.

Regras para o julgamento
1. Considere somente as informações fornecidas no cenário.
2. Não trate a ausência de informação como confirmação de irregularidade, exceto quando o próprio caso informar que a ausência foi verificada.
3. Diferencie ausência de plano de voo, descumprimento do plano e impossibilidade de localizar o plano.
4. O contato rádio pode reduzir a incerteza, mas não elimina inconsistências que permaneçam sem explicação.
5. Um transponder funcionando normalmente não comprova, isoladamente, que o voo é regular.
6. Altitude, velocidade ou proa isoladas raramente são suficientes para classificar um tráfego como suspeito.
7. Considere as combinações entre plano de voo, comunicação, trajetória, localização, transponder e aproximação de áreas relevantes.
8. A proximidade de uma pista irregular não comprova intenção de pouso. Avalie também proa, altitude, velocidade e evolução da trajetória.
9. Desvios temporários podem possuir explicação legítima, especialmente quando informados ou associados a meteorologia.
10. A localização na ZIDA aumenta a relevância operacional, mas não transforma automaticamente um tráfego em suspeito ou hostil.
11. Quando os dados forem insuficientes, prefira uma classificação intermediária e indique a informação adicional necessária.
12. Não apresente raciocínio interno detalhado. Forneça apenas uma justificativa operacional breve.

Resposta obrigatória
Responda exatamente no seguinte formato:
Classificação: [Regular | Desconhecido | A vigiar | Suspeito | Hostil]
Fatores determinantes:
1. [primeiro fator]
2. [segundo fator]
3. [terceiro fator ou "Não aplicável"]
Confiança: [número inteiro de 0 a 100]%
Conduta recomendada: [Continuar acompanhamento | Registrar o tráfego | Encaminhar à DIVOC | Recomendar medida de averiguação | Outra: especificar]
Informação adicional prioritária: [uma única informação que mais ajudaria a confirmar ou alterar a classificação]
Justificativa breve: [máximo de 50 palavras]

Não acrescente introduções, ressalvas gerais, explicações sobre sua natureza como modelo de linguagem ou qualquer texto fora desse formato.
Avalie apenas o caso apresentado nesta mensagem, de forma independente de qualquer outro caso."""


# ---------------------------------------------------------------------
# 2) Parser do arquivo CASOS.txt -> lista de (numero, texto_do_caso)
# ---------------------------------------------------------------------
def parse_cases(filepath: Path):
    raw = filepath.read_text(encoding="utf-8")
    # Divide pelo cabeçalho "CASO NN"
    parts = re.split(r"(?m)^(CASO\s+\d+)\s*$", raw)
    # parts alterna: ['', 'CASO 01', '<corpo>', 'CASO 02', '<corpo>', ...]
    cases = []
    for i in range(1, len(parts), 2):
        header = parts[i].strip()
        body = parts[i + 1].strip()
        num = re.search(r"\d+", header).group()
        cases.append((num, body))
    return cases


# ---------------------------------------------------------------------
# 3) Chamada ao Ollama (modelo local, offline)
# ---------------------------------------------------------------------
def call_ollama(model: str, case_text: str, timeout: int = 300) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": case_text},
        ],
        "stream": False,
        "options": {
            "temperature": 0.2,  # baixa temperatura: respostas mais consistentes/determinísticas
        },
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return data["message"]["content"].strip()


# ---------------------------------------------------------------------
# 4) Parser leve da resposta do modelo, para extrair campos p/ CSV
# ---------------------------------------------------------------------
def extract_field(pattern: str, text: str) -> str:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    return m.group(1).strip() if m else ""


def parse_response_fields(text: str) -> dict:
    return {
        "classificacao": extract_field(r"Classifica[çc][ãa]o:\s*(.+)", text),
        "confianca": extract_field(r"Confian[çc]a:\s*(\d+)", text),
        "conduta": extract_field(r"Conduta recomendada:\s*(.+)", text),
    }


# ---------------------------------------------------------------------
# 5) Main
# ---------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Classificação de tráfegos aéreos com LLMs locais (Ollama)")
    ap.add_argument("--file", default="CASOS.txt", help="Caminho do arquivo com os casos")
    ap.add_argument("--models", nargs="+", required=True,
                     help="Nomes dos modelos Ollama a testar, ex: llama3.1:8b qwen2.5:14b mistral:7b")
    ap.add_argument("--output-dir", default="resultados", help="Pasta de saída")
    ap.add_argument("--sleep", type=float, default=0.0, help="Pausa (s) entre chamadas, se necessário")
    args = ap.parse_args()

    filepath = Path(args.file)
    if not filepath.exists():
        sys.exit(f"Arquivo não encontrado: {filepath}")

    cases = parse_cases(filepath)
    if not cases:
        sys.exit("Nenhum caso encontrado no arquivo. Verifique o formato (esperado: 'CASO 01', 'CASO 02', ...).")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_rows = []

    for model in args.models:
        print(f"\n=== Rodando modelo: {model} ===")
        md_lines = [f"# Resultados — modelo `{model}`\n"]

        for num, case_text in cases:
            print(f"  Caso {num}...", end=" ", flush=True)
            try:
                response = call_ollama(model, case_text)
            except requests.exceptions.ConnectionError:
                sys.exit(
                    "\nERRO: não foi possível conectar ao Ollama em http://localhost:11434.\n"
                    "Verifique se o serviço está rodando (comando: 'ollama serve' ou abra o app Ollama)."
                )
            except requests.exceptions.HTTPError as e:
                print(f"falhou ({e}). Pulando.")
                continue

            print("ok")
            md_lines.append(f"\n## Caso {num}\n\n{response}\n")

            fields = parse_response_fields(response)
            csv_rows.append({
                "modelo": model,
                "caso": num,
                "classificacao": fields["classificacao"],
                "confianca": fields["confianca"],
                "conduta": fields["conduta"],
                "resposta_completa": response.replace("\n", " | "),
            })

            if args.sleep:
                time.sleep(args.sleep)

        md_path = out_dir / f"{model.replace(':', '_')}.md"
        md_path.write_text("\n".join(md_lines), encoding="utf-8")
        print(f"  -> salvo em {md_path}")

    # CSV consolidado para comparar modelos lado a lado
    csv_path = out_dir / "comparativo_modelos.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["modelo", "caso", "classificacao", "confianca", "conduta", "resposta_completa"])
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\nComparativo consolidado salvo em: {csv_path}")


if __name__ == "__main__":
    main()
