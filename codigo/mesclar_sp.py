"""Junta aos CSVs de resultados/ as linhas da família de São Paulo, no lugar das de uma execução anterior.

Entrada: resultados/parcial_sp/*.csv (python experimentos.py 30 sp; python rodada4.py 30 sp).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

SAIDA = Path(__file__).resolve().parent.parent / "resultados"
ARQUIVOS = ("zonas_por_semente", "alocacao_por_semente", "equidade_viabilidade", "smaa_plano", "solver",
            "rodada4_justos", "rodada4_seguranca", "rodada4_sensibilidade", "rodada4_smaa", "rodada4_certificacao")


def main() -> None:
    for nome in ARQUIVOS:
        atual = pd.read_csv(SAIDA / f"{nome}.csv")
        atual = atual[atual["familia"] != "sp"]
        novo = SAIDA / "parcial_sp" / f"{nome}.csv"
        if novo.exists():
            try:
                sp = pd.read_csv(novo)
            except pd.errors.EmptyDataError:
                sp = pd.DataFrame()
            if "familia" in sp.columns:
                atual = pd.concat([atual, sp], ignore_index=True)
        atual.to_csv(SAIDA / f"{nome}.csv", index=False)
        print(nome, atual.groupby("familia").size().to_dict())


if __name__ == "__main__":
    main()
